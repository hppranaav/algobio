import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.linear = linear
        self.rank = rank
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(linear.weight.new_zeros((rank, linear.in_features)))
        self.B = nn.Parameter(linear.weight.new_zeros((linear.out_features, rank)))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        nn.init.zeros_(self.B)

    def forward(self, x):
        base = self.linear(x)
        return base + (self.dropout(x) @ self.A.t() @ self.B.t()) * self.scaling


def inject_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_names: tuple[str, ...] = ("ff",),
) -> nn.Module:
    for name, module in list(model.named_modules()):
        if any(target in name for target in target_names) and isinstance(module, nn.Linear):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model
            if parent_name:
                for part in parent_name.split("."):
                    parent = getattr(parent, part)
            setattr(parent, child_name, LoRALinear(module, rank, alpha, dropout))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            with torch.no_grad():
                module.linear.weight.add_(module.B @ module.A * module.scaling)
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model
            if parent_name:
                for part in parent_name.split("."):
                    parent = getattr(parent, part)
            setattr(parent, child_name, module.linear)
    return model
