import pytest

from nanoresformer.retrain.class_map import ClassMap
from nanoresformer.retrain.gate import GateConfig, gate_checkpoint


def report(classes, metrics):
    return {
        "class_map": {"version": 1, "classes": classes},
        "candidate": {"per_class": metrics},
    }


def test_gate_accepts_exact_one_percentage_point_boundary():
    old = report(["old"], {"old": {"sensitivity": 0.90, "fpr": 0.01}})
    candidate = report(
        ["old", "new"],
        {
            "old": {"sensitivity": 0.89, "fpr": 0.02},
            "new": {"sensitivity": 0.80, "fpr": 0.01},
        },
    )
    result = gate_checkpoint(
        candidate, old, ClassMap(2, ("old", "new")), GateConfig(), False
    )
    assert result.passed


def test_gate_fails_retention_and_new_class_target():
    old = report(["old"], {"old": {"sensitivity": 0.90, "fpr": 0.01}})
    candidate = report(
        ["old", "new"],
        {
            "old": {"sensitivity": 0.88, "fpr": 0.03},
            "new": {"sensitivity": 0.70, "fpr": 0.01},
        },
    )
    result = gate_checkpoint(
        candidate, old, ClassMap(2, ("old", "new")), GateConfig(), False
    )
    assert not result.passed
    assert len(result.reasons) == 3


def test_gate_force_warns_and_records_override(capsys):
    old = report(["old"], {"old": {"sensitivity": 0.90, "fpr": 0.01}})
    candidate = report(
        ["old", "new"],
        {
            "old": {"sensitivity": 0.80, "fpr": 0.10},
            "new": {"sensitivity": 0.50, "fpr": 0.01},
        },
    )
    result = gate_checkpoint(
        candidate, old, ClassMap(2, ("old", "new")), GateConfig(), True
    )
    assert result.passed and result.forced
    assert "WARNING" in capsys.readouterr().out
