from dataclasses import asdict, is_dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch


def checkpoint_hash(path: str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _config_dict(config):
    if hasattr(config, "as_dict"):
        return config.as_dict()
    if is_dataclass(config):
        return asdict(config)
    return dict(config)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    class_map,
    parent_hash: str,
    config,
    report,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "task_mode": "multilabel",
        "model_variant": getattr(config, "model", "unknown"),
        "weights": model.state_dict(),
        "class_map": class_map.as_dict() if hasattr(class_map, "as_dict") else dict(class_map),
        "parent_hash": parent_hash,
        "strategy_config": _config_dict(config),
        "evaluation_report": report.as_dict() if hasattr(report, "as_dict") else dict(report),
        "frozen_reference_hash": getattr(report, "reference_checkpoint_hash", ""),
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


def load_checkpoint(path: str, architecture: str = "middle", device=None):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    payload = torch.load(p, map_location=device or "cpu", weights_only=True)
    if not isinstance(payload, dict) or "weights" not in payload:
        raise ValueError(f"invalid NanoResFormer checkpoint: {p}")
    if payload.get("format_version") != 1:
        raise ValueError(f"unsupported checkpoint format: {payload.get('format_version')}")
    return payload
