import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys

import torch

from nanoresformer.utils import model_mapping, select_device
from .class_map import ClassMap, load_class_map
from .dataset import AugmentConfig, RetrainWindowDataset, create_retrain_loader
from .head import grow_classifier, load_compatible_state
from .splits import stratified_split
from .trainer import RetrainConfig, RetrainTrainer
from .evaluation import evaluate_model, compare_evaluations
from .gate import GateConfig, gate_checkpoint
from .checkpoint import checkpoint_hash, save_checkpoint
from .rollback import rollback_checkpoint


LEGACY_CLASSES = (
    "no gene", "blaSHV", "blaOXA", "aac(3)", "aph(6)-Id",
    "aph(3'')-Ib", "OqxA", "OqxB", "tetA", "tetD", "fosA",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NanoResFormer retraining",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("data_path")
    parser.add_argument("out_dir")
    parser.add_argument("--model", choices=("low", "middle", "high"), default="middle")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--strategy", choices=("freeze", "lora", "distill", "full"), default="distill")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--lambda-distill", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--replay-frac", type=float, default=0.20)
    parser.add_argument("--ewc", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--min-per-split", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--new-target", type=float, default=0.80)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def _load_reference(reference: str, model_class, d_model: int, count: int, device):
    payload = torch.load(reference, map_location=device, weights_only=True)
    state = payload.get("weights", payload) if isinstance(payload, dict) else payload
    classifier_shape = next(
        (v for k, v in state.items() if k.endswith("classifier.weight")),
        None,
    )
    old_count = int(classifier_shape.shape[0]) if classifier_shape is not None else count
    model = model_class(
        segment_length=40000,
        d_model=d_model,
        n_heads=2,
        n_transformer_layers=1,
        num_classes=count,
    ).to(device)
    load_compatible_state(model, state)
    return model, old_count


def _discover_labels(data_path: str) -> tuple[list[str], list[str], list[str | None]]:
    p = Path(data_path)
    manifest = p if p.is_file() else next(
        (candidate for candidate in (p / "labels.csv", p / "index.parquet") if candidate.exists()),
        p / "labels.csv",
    )
    if not manifest.exists():
        raise FileNotFoundError(f"training manifest not found under {p}")
    if manifest.suffix.lower() == ".csv":
        import pandas as pd
        frame = pd.read_csv(manifest)
    else:
        import pandas as pd
        frame = pd.read_parquet(manifest)
    metadata = {"chunk_id", "read_id", "isolate_id", "file_shard", "offset", "length", "labels"}
    binary_columns = [
        c for c in frame.columns
        if c not in metadata and c not in ("window_start",)
    ]
    for required in ("read_id", "chunk_id", "isolate_id"):
        if required not in frame.columns:
            raise ValueError(f"training manifest is missing required column {required!r}")
        if frame[required].isna().any():
            raise ValueError(f"training manifest column {required!r} contains missing values")
    isolate_ids = frame["isolate_id"].astype(str).tolist()
    for name in binary_columns:
        values = frame[name].dropna().tolist()
        if frame[name].isna().any():
            raise ValueError(f"binary label column {name} contains missing values")
        if values and any(str(v) not in {"0", "1", "0.0", "1.0", "False", "True"} for v in values):
            raise ValueError(f"binary label column {name} contains a non-binary value")
    labels = [str(v) for v in binary_columns]
    return labels, [str(v) for v in binary_columns], isolate_ids


def run_retrain(args: argparse.Namespace) -> int:
    config = RetrainConfig(
        model=args.model,
        epochs=args.epochs,
        lr=args.lr,
        head_lr=args.head_lr,
        lambda_distill=args.lambda_distill,
        temperature=args.temperature,
        replay_fraction=args.replay_frac,
        ewc=args.ewc,
        warmup_epochs=args.warmup_epochs,
        minimum_per_split=getattr(args, "min_per_split", 2),
        seed=args.seed,
        strategy=args.strategy,
        force=args.force,
        dry_run=args.dry_run,
        new_sensitivity_target=getattr(args, "new_target", 0.80),
    )
    out = Path(args.out_dir)
    reference_path = Path(args.reference)
    reference_adjacent = reference_path.with_name("classes.json")
    if not reference_adjacent.exists():
        parent_map = reference_path.parent.parent / "classes.json"
        if parent_map.exists():
            reference_adjacent = parent_map
    if reference_adjacent.exists():
        old_map = load_class_map(str(reference_adjacent))
    else:
        reference_payload = torch.load(args.reference, map_location="cpu", weights_only=True)
        embedded_map = (
            reference_payload.get("class_map")
            if isinstance(reference_payload, dict) else None
        )
        old_map = (
            ClassMap(int(embedded_map["version"]), tuple(embedded_map["classes"]))
            if isinstance(embedded_map, dict)
            else ClassMap(1, LEGACY_CLASSES)
        )

    discovered, _, isolate_ids = _discover_labels(args.data_path)
    new_map = old_map.with_registered(discovered)
    old_count = len(old_map.classes)
    new_count = len(new_map.classes)
    if new_count == old_count:
        raise ValueError("training data contains no new class names to append")

    manifest = Path(args.data_path)
    if manifest.is_dir():
        manifest = next(
            (candidate for candidate in (manifest / "labels.csv", manifest / "index.parquet")
             if candidate.exists()),
            manifest / "labels.csv",
        )

    print(f"class_count_before={old_count} class_count_after={new_count}")
    print(f"grown_rows=[{old_count}..{new_count})")
    print("freeze_schedule=[feature_extractor, early transformer_layers, old classifier rows]")

    if args.dry_run:
        labels = []
        if manifest.suffix.lower() == ".csv":
            import pandas as pd
            frame = pd.read_csv(manifest)
        else:
            import pandas as pd
            frame = pd.read_parquet(manifest)
        for _, row in frame.iterrows():
            positives = [new_map.index(name) for name in discovered
                         if name in row and row[name] in (1, "1", 1.0, True, "True")]
            labels.append(positives or [new_map.index("no gene")])
        split = stratified_split(
            labels,
            isolate_ids=isolate_ids,
            train=config.train_fraction,
            val=config.val_fraction,
            test=config.test_fraction,
            seed=config.seed,
            min_per_split=config.minimum_per_split,
            expected_classes=range(new_count),
        )
        for split_name in ("train", "val", "test"):
            named_counts = {
                new_map.name(class_index): count
                for class_index, count in split.counts[split_name].items()
            }
            print(f"per_class_{split_name}={named_counts}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    device = select_device(getattr(args, "device", "auto"))
    model_class, model_name, d_model = model_mapping(args.model)
    reference_model, reference_count = _load_reference(
        args.reference, model_class, d_model, old_count, device
    )
    if reference_count != old_count:
        raise ValueError(
            f"reference has {reference_count} rows but class map has {old_count}"
        )
    model = model_class(
        segment_length=40000,
        d_model=d_model,
        n_heads=2,
        n_transformer_layers=1,
        num_classes=old_count,
    ).to(device)
    model.load_state_dict(reference_model.state_dict(), strict=False)
    if new_count > old_count:
        grow_classifier(model, old_count, new_count)

    if manifest.suffix.lower() == ".csv":
        import pandas as pd
        frame = pd.read_csv(manifest)
    else:
        import pandas as pd
        frame = pd.read_parquet(manifest)
    labels = []
    for _, row in frame.iterrows():
        label_names = [
            name for name in new_map.classes
            if name in row and row[name] in (1, "1", 1.0, True, "True")
        ]
        labels.append([new_map.index(name) for name in label_names]
                      or [new_map.index("no gene")])
    split = stratified_split(
        labels,
        isolate_ids=isolate_ids,
        train=config.train_fraction,
        val=config.val_fraction,
        test=config.test_fraction,
        seed=config.seed,
        min_per_split=config.minimum_per_split,
        expected_classes=range(new_count),
    )

    train_dataset = RetrainWindowDataset(
        str(manifest), new_map, window_length=config.window_length, seed=config.seed,
        augment=AugmentConfig(
            (config.amplitude_scale_min, config.amplitude_scale_max),
            config.additive_noise_std, config.time_shift_max,
            config.augmentation_probability,
        ), indices=split.train, training=True,
    )
    val_dataset = RetrainWindowDataset(
        str(manifest), new_map, window_length=config.window_length, seed=config.seed,
        indices=split.val, training=False,
    )
    test_dataset = RetrainWindowDataset(
        str(manifest), new_map, window_length=config.window_length, seed=config.seed,
        indices=split.test, training=False,
    )
    train_loader = create_retrain_loader(
        train_dataset, batch_size=config.batch_size, seed=config.seed
    )
    val_loader = create_retrain_loader(
        val_dataset, batch_size=config.batch_size, seed=config.seed, shuffle=False
    )
    test_loader = create_retrain_loader(
        test_dataset, batch_size=config.batch_size, seed=config.seed, shuffle=False
    )

    trainer = RetrainTrainer(config)
    trainer.prepare(model, reference_model)
    old_indices = list(range(old_count))
    training = trainer.train(model, train_loader, val_loader, old_indices)

    candidate_report = evaluate_model(
        training.model, test_loader, new_map, device=device,
        parent_checkpoint_hash=checkpoint_hash(args.reference),
        reference_checkpoint_hash=checkpoint_hash(args.reference),
    )
    reference_report = evaluate_model(
        reference_model, test_loader, old_map, device=device,
        reference_checkpoint_hash=checkpoint_hash(args.reference),
    )
    old_names = old_map.classes
    new_names = tuple(name for name in new_map.classes if name not in old_names)
    report = compare_evaluations(
        candidate_report, reference_report, old_names=old_names, new_names=new_names
    )
    report.sample_counts = {
        "train": len(split.train),
        "val": len(split.val),
        "test": len(split.test),
        "evaluated_test_windows": len(test_dataset),
        "per_class": {
            new_map.name(class_index): {
                split_name: split.counts[split_name][class_index]
                for split_name in ("train", "val", "test")
            }
            for class_index in range(new_count)
        },
    }
    gate = gate_checkpoint(
        report, reference_report, new_map,
        GateConfig(config.old_delta_sensitivity_pp,
                   config.old_delta_fpr_pp,
                   config.new_sensitivity_target),
        force=config.force,
    )
    report.gate = {
        "passed": gate.passed,
        "reasons": gate.reasons,
        "forced": gate.forced,
    }

    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = checkpoint_dir / f"{timestamp}.evaluation.json"
    report_path.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")
    config_path = checkpoint_dir / f"{timestamp}.config.json"
    config_path.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
    if not gate.passed:
        print("Checkpoint save blocked by evaluation gate:", file=sys.stderr)
        for reason in gate.reasons:
            print(f"  - {reason}", file=sys.stderr)
        return 2
    provisional = checkpoint_dir / f"{timestamp}.tmp.pt"
    save_checkpoint(str(provisional), training.model, new_map, checkpoint_hash(args.reference),
                    config, report)
    digest = checkpoint_hash(str(provisional)).split(":")[1][:12]
    final = checkpoint_dir / f"{timestamp}-{digest}.pt"
    provisional.replace(final)
    report_path.rename(final.with_suffix(".evaluation.json"))
    config_path.rename(final.with_suffix(".config.json"))
    new_map.save(str(out / "classes.json"))

    print(f"Saved checkpoint: {final}")
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(run_retrain(args))
