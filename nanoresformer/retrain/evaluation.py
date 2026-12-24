from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader


@dataclass
class EvaluationReport:
    schema_version: int
    parent_checkpoint_hash: str
    reference_checkpoint_hash: str
    class_map: dict
    sample_counts: dict
    candidate: dict
    reference: dict
    old_class_deltas: dict
    new_class_metrics: dict
    gate: dict

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    class_map,
    device=None,
    parent_checkpoint_hash: str = "",
    reference_checkpoint_hash: str = "",
) -> EvaluationReport:
    device = device or next(model.parameters()).device
    model.eval()
    num_classes = len(class_map.classes)
    tp = [0] * num_classes
    fp = [0] * num_classes
    tn = [0] * num_classes
    fn = [0] * num_classes
    evaluated = 0
    with torch.no_grad():
        for batch in loader:
            waveforms, labels = batch[0].to(device), batch[1].to(device)
            evaluated += labels.shape[0]
            logits = model(waveforms)
            if logits.shape[1] < num_classes:
                pad = logits.new_full((logits.shape[0], num_classes - logits.shape[1]), -100.0)
                logits = torch.cat((logits, pad), dim=1)
            preds = torch.sigmoid(logits) > 0.5
            for c in range(num_classes):
                true = labels[:, c].bool()
                pred = preds[:, c]
                tp[c] += int((pred & true).sum().item())
                fp[c] += int((pred & ~true).sum().item())
                tn[c] += int((~pred & ~true).sum().item())
                fn[c] += int((~pred & true).sum().item())

    per_class = {}
    for c, name in enumerate(class_map.classes):
        denominator_s = tp[c] + fn[c]
        denominator_f = fp[c] + tn[c]
        per_class[name] = {
            "sensitivity": tp[c] / denominator_s if denominator_s else 0.0,
            "fpr": fp[c] / denominator_f if denominator_f else 0.0,
            "tp": tp[c], "fp": fp[c], "tn": tn[c], "fn": fn[c],
        }
    total_tp = sum(tp)
    total_fn = sum(fn)
    total_fp = sum(fp)
    total_tn = sum(tn)
    return EvaluationReport(
        schema_version=1,
        parent_checkpoint_hash=parent_checkpoint_hash,
        reference_checkpoint_hash=reference_checkpoint_hash,
        class_map={"version": class_map.version, "classes": list(class_map.classes)},
        sample_counts={
            "evaluated": evaluated,
            "per_class_positive": {
                name: tp[index] + fn[index]
                for index, name in enumerate(class_map.classes)
            },
        },
        candidate={
            "per_class": per_class,
            "overall": {
                "sensitivity": total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0,
                "fpr": total_fp / (total_fp + total_tn) if total_fp + total_tn else 0.0,
            },
        },
        reference={"per_class": {}, "overall": {"sensitivity": 0.0, "fpr": 0.0}},
        old_class_deltas={},
        new_class_metrics={},
        gate={"passed": True, "reasons": [], "forced": False},
    )


def compare_evaluations(candidate: EvaluationReport, reference: EvaluationReport, old_names=(), new_names=()) -> EvaluationReport:
    candidate_dict = candidate.candidate["per_class"]
    reference_dict = reference.candidate["per_class"]
    candidate.old_class_deltas = {}
    candidate.new_class_metrics = {}
    for name in old_names:
        c = candidate_dict.get(name)
        r = reference_dict.get(name)
        if c is None or r is None:
            continue
        candidate.old_class_deltas[name] = {
            "sensitivity_pp": (r["sensitivity"] - c["sensitivity"]) * 100.0,
            "fpr_pp": (c["fpr"] - r["fpr"]) * 100.0,
        }
    for name in new_names:
        if name in candidate_dict:
            candidate.new_class_metrics[name] = dict(candidate_dict[name])
    candidate.reference = reference.candidate
    candidate.parent_checkpoint_hash = candidate.parent_checkpoint_hash
    return candidate
