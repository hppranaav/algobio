from collections.abc import Mapping, Sequence
import torch
from torch import nn


def distillation_kl(
    student: torch.Tensor,
    teacher: torch.Tensor,
    old_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    old_indices = torch.nonzero(old_mask, as_tuple=False).flatten()
    if student.shape[0] != teacher.shape[0] or teacher.shape[1] < old_indices.numel():
        raise ValueError("teacher logits must contain every old class")
    s = student.float()[:, old_indices] / temperature
    t = teacher.float()[:, :old_indices.numel()] / temperature
    if s.shape[1] == 0:
        return student.new_zeros(())
    return torch.nn.functional.kl_div(
        torch.log_softmax(s, dim=1),
        torch.softmax(t, dim=1),
        reduction="batchmean",
    )


def ewc_penalty(
    model: nn.Module,
    fisher: Mapping[str, torch.Tensor],
    anchor: Mapping[str, torch.Tensor],
    ewc_lambda: float,
) -> torch.Tensor:
    penalty = model.classifier.weight.new_zeros(())
    state = model.state_dict()
    for name, value in state.items():
        if name in fisher and name in anchor:
            penalty = penalty + (fisher[name] * (value - anchor[name]).pow(2)).sum()
    return ewc_lambda * 0.5 * penalty


class RetrainLoss(nn.Module):
    def __init__(
        self,
        old_class_indices: Sequence[int],
        lambda_distill: float = 0.5,
        temperature: float = 2.0,
        ewc: bool = False,
        ewc_lambda: float = 400.0,
    ):
        super().__init__()
        self.old_class_indices = tuple(old_class_indices)
        self.lambda_distill = lambda_distill
        self.temperature = temperature
        self.ewc = ewc
        self.ewc_lambda = ewc_lambda

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        reference_logits: torch.Tensor | None = None,
        model: nn.Module | None = None,
        fisher: Mapping[str, torch.Tensor] | None = None,
        anchor: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if labels.ndim == 2:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels.to(dtype=logits.dtype)
            )
        else:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        if reference_logits is not None and self.old_class_indices:
            old_mask = logits.new_zeros(logits.shape[1], dtype=torch.bool)
            old_mask[list(self.old_class_indices)] = True
            kd = distillation_kl(logits, reference_logits, old_mask, self.temperature)
            loss = loss + self.lambda_distill * (self.temperature ** 2) * kd
        if self.ewc and model is not None and fisher is not None and anchor is not None:
            loss = loss + ewc_penalty(model, fisher, anchor, self.ewc_lambda)
        return loss
