from dataclasses import dataclass
import random
from typing import Sequence


@dataclass(frozen=True)
class SplitIndices:
    train: list[int]
    val: list[int]
    test: list[int]
    counts: dict[str, dict[int, int]]


def stratified_split(
    labels: Sequence[int],
    isolate_ids: Sequence[str] | None = None,
    train: float = 0.70,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 1337,
    min_per_split: int = 2,
    expected_classes: Sequence[int] | None = None,
) -> SplitIndices:
    if any(fraction <= 0 or fraction >= 1 for fraction in (train, val, test)):
        raise ValueError("train, val, and test fractions must each be between 0 and 1")
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError("train, val, and test fractions must sum to 1")
    if min_per_split < 1:
        raise ValueError("minimum_per_split must be positive")
    rng = random.Random(seed)
    n = len(labels)
    if n == 0:
        raise ValueError("cannot split an empty dataset")
    if isolate_ids is None:
        isolate_ids = [str(i) for i in range(n)]
    if len(isolate_ids) != n:
        raise ValueError("isolate_ids length must match labels")

    def label_set(value):
        if isinstance(value, (list, tuple, set)):
            return {int(v) for v in value}
        if hasattr(value, "tolist"):
            values = value.tolist()
            if isinstance(values, list):
                return {i for i, active in enumerate(values) if active}
        return {int(value)}

    sample_labels = [label_set(value) for value in labels]
    classes = sorted(
        (set().union(*sample_labels) if sample_labels else set())
        | set(expected_classes or ())
    )
    isolate_map: dict[str, list[int]] = {}
    for i, isolate in enumerate(isolate_ids):
        isolate_map.setdefault(isolate, []).append(i)
    split_names = ("train", "val", "test")
    fractions = (train, val, test)
    group_items = []
    for isolate, indices in isolate_map.items():
        histogram = {
            c: sum(c in sample_labels[i] for i in indices)
            for c in classes
        }
        histogram = {c: count for c, count in histogram.items() if count}
        group_items.append((isolate, indices, histogram))
    group_count = len(group_items)
    quotas = [int(group_count * fraction) for fraction in fractions]
    remainder = group_count - sum(quotas)
    remainders = sorted(
        range(3), key=lambda i: (-(group_count * fractions[i] - quotas[i]), i)
    )
    for split_index in remainders[:remainder]:
        quotas[split_index] += 1
    total_samples = {c: sum(c in row for row in sample_labels) for c in classes}
    targets = {
        split_names[s]: {c: total_samples[c] * fractions[s] for c in classes}
        for s in range(3)
    }

    def candidate_cost(candidate_groups):
        counts = {name: {c: 0 for c in classes} for name in split_names}
        sample_counts = {name: 0 for name in split_names}
        for split_name, groups_for_split in zip(split_names, candidate_groups):
            for _, indices, histogram in groups_for_split:
                sample_counts[split_name] += len(indices)
                for c, count in histogram.items():
                    counts[split_name][c] += count
        cost = 0.0
        total_targets = {"train": n * train, "val": n * val, "test": n * test}
        for split_name in split_names:
            for c in classes:
                target = targets[split_name][c]
                cost += ((counts[split_name][c] - target) ** 2) / max(target, 1.0)
            target_total = total_targets[split_name]
            cost += ((sample_counts[split_name] - target_total) ** 2) / max(target_total, 1.0)
        return cost

    best_groups = None
    best_cost = float("inf")
    for _ in range(128):
        shuffled = group_items[:]
        rng.shuffle(shuffled)
        start = 0
        candidate = []
        for quota in quotas:
            candidate.append(shuffled[start:start + quota])
            start += quota
        cost = candidate_cost(candidate)
        if cost < best_cost:
            best_groups, best_cost = candidate, cost

    assigned = {name: [] for name in split_names}
    for split_name, groups_for_split in zip(split_names, best_groups or []):
        for _, indices, _ in groups_for_split:
            assigned[split_name].extend(indices)
    splits = {name: sorted(indices) for name, indices in assigned.items()}
    counts = {name: {} for name in splits}
    failures = []
    for name, indices in splits.items():
        per_class = {c: sum(c in sample_labels[i] for i in indices) for c in classes}
        counts[name] = per_class
        for c, count in per_class.items():
            if count < min_per_split:
                failures.append(f"{name} class {c}: {count} < {min_per_split}")
    if failures:
        raise ValueError("stratified split minimum not met: " + "; ".join(failures))
    return SplitIndices(splits["train"], splits["val"], splits["test"], counts)
