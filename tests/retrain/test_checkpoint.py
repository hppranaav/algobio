import torch
from torch import nn

from nanoresformer.retrain.checkpoint import save_checkpoint, load_checkpoint
from nanoresformer.retrain.class_map import ClassMap
from nanoresformer.retrain.trainer import RetrainConfig
from nanoresformer.retrain.rollback import rollback_checkpoint


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(2, 2)


def test_checkpoint_round_trip(tmp_path):
    model = TinyModel()
    report = {
        "schema_version": 1,
        "reference_checkpoint_hash": "sha256:parent",
        "gate": {"passed": True},
    }
    path = tmp_path / "checkpoints" / "model.pt"
    save_checkpoint(str(path), model, ClassMap(1, ("no gene", "old")),
                    "sha256:parent", RetrainConfig(), report)
    restored = load_checkpoint(str(path))
    assert restored["parent_hash"] == "sha256:parent"
    assert restored["class_map"]["classes"] == ["no gene", "old"]
    assert torch.equal(restored["weights"]["classifier.weight"], model.classifier.weight)


def test_rollback_restores_checkpoint_and_classes(tmp_path):
    model = TinyModel()
    out = tmp_path / "run"
    checkpoint_dir = out / "checkpoints"
    path = checkpoint_dir / "round-one.pt"
    save_checkpoint(
        str(path), model, ClassMap(1, ("no gene", "old")), "sha256:parent",
        RetrainConfig(), {"schema_version": 1, "gate": {"passed": True}},
    )
    selected = rollback_checkpoint(str(out), "round-one.pt")
    assert selected == path.resolve()
    assert (out / "active_checkpoint.pt").exists()
    assert ClassMap.load(str(out / "classes.json")).classes == ("no gene", "old")
