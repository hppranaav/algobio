import torch
import pytest

from nanoresformer.retrain.losses import distillation_kl
from nanoresformer.retrain.splits import stratified_split
from nanoresformer.retrain.trainer import RetrainConfig, RetrainTrainer, seed_everything


def test_grouped_split_is_seeded_and_keeps_isolates_together():
    labels = [[1], [1], [2], [2], [1, 2], [1, 2],
              [1], [1], [2], [2], [1, 2], [1, 2]]
    isolates = [f"iso-{i // 2}" for i in range(len(labels))]
    split_a = stratified_split(labels, isolates, seed=10, min_per_split=1)
    split_b = stratified_split(labels, isolates, seed=10, min_per_split=1)
    assert split_a == split_b
    owners = {}
    for split_name in ("train", "val", "test"):
        for index in getattr(split_a, split_name):
            isolate = isolates[index]
            assert isolate not in owners or owners[isolate] == split_name
            owners[isolate] = split_name


def test_split_fails_when_minimum_per_class_is_not_met():
    with pytest.raises(ValueError, match="minimum not met"):
        stratified_split([1, 1, 2, 2, 2, 2], seed=2, min_per_split=2)


def test_seed_controls_torch_and_numpy():
    seed_everything(11)
    a = (torch.rand(4),)
    seed_everything(11)
    b = (torch.rand(4),)
    assert torch.equal(a[0], b[0])


def test_distillation_mask_selects_old_classes_only():
    student = torch.tensor([[2.0, 1.0, 5.0]])
    teacher = torch.tensor([[2.0, 1.0]])
    mask = torch.tensor([True, True, False])
    loss = distillation_kl(student, teacher, mask, temperature=2.0)
    assert loss.item() < 1e-6


def test_optimizer_tracks_grown_head_parameters_with_separate_rates():
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Linear(5, 4))
    model.classifier = torch.nn.Linear(4, 6)
    trainer = RetrainTrainer(RetrainConfig(lr=1e-4, head_lr=1e-3))
    optimizer = trainer.build_optimizer(model)
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in optimized for p in model.parameters())
    assert [group["lr"] for group in optimizer.param_groups] == [1e-4, 1e-3]
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert model.classifier.weight in optimizer.state
