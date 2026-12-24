from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateConfig:
    old_delta_sensitivity_pp: float = 1.0
    old_delta_fpr_pp: float = 1.0
    new_sensitivity_target: float = 0.80


@dataclass
class GateResult:
    passed: bool
    reasons: list[str]
    forced: bool = False


def gate_checkpoint(
    candidate,
    reference,
    class_map,
    config: GateConfig,
    force: bool = False,
) -> GateResult:
    candidate_report = candidate.as_dict() if hasattr(candidate, "as_dict") else candidate
    reference_report = reference.as_dict() if hasattr(reference, "as_dict") else reference
    expected_names = list(class_map.classes) if hasattr(class_map, "classes") else None
    if expected_names is not None and candidate_report["class_map"]["classes"] != expected_names:
        raise ValueError("candidate evaluation class map does not match the requested class map")
    candidate_per_class = candidate_report["candidate"]["per_class"]
    reference_per_class = reference_report["candidate"]["per_class"]
    reference_names = set(reference_report["class_map"]["classes"])
    candidate_names = set(candidate_report["class_map"]["classes"])
    if not reference_report["class_map"]["classes"] == candidate_report["class_map"]["classes"][:len(reference_names)]:
        raise ValueError("candidate class map does not preserve the reference class order")
    old_names = reference_names
    new_names = candidate_names - reference_names
    reasons = []
    for name in sorted(old_names):
        c = candidate_per_class.get(name)
        r = reference_per_class.get(name)
        if c is None or r is None:
            reasons.append(f"missing old class {name}")
            continue
        sens_drop_pp = (r["sensitivity"] - c["sensitivity"]) * 100.0
        fpr_rise_pp = (c["fpr"] - r["fpr"]) * 100.0
        if sens_drop_pp - config.old_delta_sensitivity_pp > 1e-9:
            reasons.append(
                f"old sensitivity drop for {name}: {sens_drop_pp:.2f} percentage points"
            )
        if fpr_rise_pp - config.old_delta_fpr_pp > 1e-9:
            reasons.append(
                f"old FPR rise for {name}: {fpr_rise_pp:.2f} percentage points"
            )
    for name in sorted(new_names):
        c = candidate_per_class.get(name)
        if c is None:
            reasons.append(f"missing new class {name}")
        elif c["sensitivity"] + 1e-12 < config.new_sensitivity_target:
            reasons.append(
                f"new sensitivity for {name}: {c['sensitivity']:.4f} "
                f"< {config.new_sensitivity_target:.4f}"
            )
    passed = not reasons
    if force and reasons:
        print("WARNING: evaluation gate failed; --force overrides checkpoint saving:")
        for reason in reasons:
            print(f"  - {reason}")
    return GateResult(passed=passed or force, reasons=reasons, forced=force and bool(reasons))
