from pathlib import Path
import json
import shutil

from .checkpoint import load_checkpoint
from .class_map import ClassMap


def rollback_checkpoint(out_dir: str, target: str) -> Path:
    out = Path(out_dir)
    checkpoint_dir = out / "checkpoints"
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint_dir}")
    candidates = []
    if "/" in target or target.endswith(".pt"):
        direct = Path(target)
        candidates = [direct] if direct.is_file() else []
    if not candidates:
        candidates = [p for p in checkpoint_dir.glob("*.pt") if p.name == target]
    if not candidates and len(target) >= 12:
        candidates = [p for p in checkpoint_dir.glob("*.pt") if target in p.name]
    if len(candidates) != 1:
        raise ValueError(f"checkpoint target is missing or ambiguous: {target}")
    selected = candidates[0].resolve()
    if checkpoint_dir.resolve() not in selected.parents:
        raise ValueError("rollback target must reside in the checkpoints directory")
    payload = load_checkpoint(str(selected), device="cpu")
    class_map_payload = payload["class_map"]
    class_map = ClassMap(
        int(class_map_payload["version"]),
        tuple(class_map_payload["classes"]),
    )
    weight_key = next(
        (key for key in payload["weights"] if key.endswith("classifier.weight")),
        None,
    )
    if weight_key is None or payload["weights"][weight_key].shape[0] != len(class_map.classes):
        raise ValueError("checkpoint classifier width does not match its class map")
    class_json = out / "classes.json"
    tmp = class_json.with_suffix(".json.tmp")
    class_map.save(str(tmp))
    tmp.replace(class_json)
    active_checkpoint = out / "active_checkpoint.pt"
    active_tmp = active_checkpoint.with_suffix(".pt.tmp")
    shutil.copy2(selected, active_tmp)
    active_tmp.replace(active_checkpoint)
    return selected
