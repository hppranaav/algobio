import torch
from torch import nn


class GrowableHead:
    def __init__(self, old_count: int, new_count: int):
        self.old_count = old_count
        self.new_count = new_count

    def grow(self, model: nn.Module) -> nn.Module:
        classifier = getattr(model, "classifier", None)
        if not isinstance(classifier, nn.Linear):
            raise ValueError("model must expose a final nn.Linear named 'classifier'")
        if classifier.out_features != self.old_count:
            raise ValueError(
                f"classifier has {classifier.out_features} rows, expected old_count={self.old_count}"
            )
        if self.new_count < self.old_count:
            raise ValueError("new_count must be at least old_count")
        new_head = nn.Linear(
            classifier.in_features,
            self.new_count,
            bias=classifier.bias is not None,
            device=classifier.weight.device,
            dtype=classifier.weight.dtype,
        )
        with torch.no_grad():
            new_head.weight[:self.old_count].copy_(classifier.weight)
            if classifier.bias is not None:
                new_head.bias[:self.old_count].copy_(classifier.bias)
            new_head.weight[self.old_count:].zero_()
            if classifier.bias is not None:
                new_head.bias[self.old_count:].zero_()
        model.classifier = new_head
        self.head = new_head
        return model

    def grow_model(self, model: nn.Module) -> nn.Module:
        return self.grow(model)

    def freeze_old_rows(self, head: nn.Linear | None = None) -> None:
        head = head or getattr(self, "head", None)
        if not isinstance(head, nn.Linear):
            raise ValueError("provide a classifier nn.Linear to freeze old rows")
        rows = self.old_count
        head.weight.register_hook(
            lambda grad: torch.cat((grad.new_zeros((rows, grad.shape[1])), grad[rows:]))
        )
        if head.bias is not None:
            head.bias.register_hook(
                lambda grad: torch.cat((grad.new_zeros(rows), grad[rows:]))
            )


def grow_classifier(model: nn.Module, old_count: int, new_count: int) -> nn.Module:
    return GrowableHead(old_count, new_count).grow(model)


def load_compatible_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    classifier = getattr(model, "classifier", None)
    if not isinstance(classifier, nn.Linear):
        raise ValueError("model must expose a final nn.Linear named 'classifier'")
    weight_key = next((key for key in state if key.endswith("classifier.weight")), None)
    bias_key = next((key for key in state if key.endswith("classifier.bias")), None)
    if weight_key is None:
        raise ValueError("checkpoint is missing classifier.weight")
    if (classifier.bias is None) != (bias_key is None):
        raise ValueError("checkpoint classifier bias configuration does not match model")
    saved_weight = state[weight_key]
    if saved_weight.shape[1] != classifier.in_features:
        raise ValueError("checkpoint classifier input width does not match model")

    compatible = dict(state)
    saved_rows = saved_weight.shape[0]
    model_rows = classifier.out_features
    if saved_rows != model_rows:
        with torch.no_grad():
            count = min(saved_rows, model_rows)
            classifier.weight[:count].copy_(saved_weight[:count].to(classifier.weight))
            if saved_rows < model_rows:
                classifier.weight[saved_rows:].zero_()
            if bias_key is not None and classifier.bias is not None:
                classifier.bias[:count].copy_(state[bias_key][:count].to(classifier.bias))
                if saved_rows < model_rows:
                    classifier.bias[saved_rows:].zero_()
        compatible.pop(weight_key)
        if bias_key is not None:
            compatible.pop(bias_key)
    result = model.load_state_dict(compatible, strict=False)
    unexpected = [key for key in result.unexpected_keys if "classifier" not in key]
    missing = [key for key in result.missing_keys if "classifier" not in key]
    if missing or unexpected:
        raise ValueError(f"checkpoint backbone mismatch; missing={missing}, unexpected={unexpected}")
