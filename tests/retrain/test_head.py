import torch
from torch import nn

from nanoresformer.retrain.head import grow_classifier, load_compatible_state


class TinyModel(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.backbone = nn.Linear(3, 4)
        self.classifier = nn.Linear(4, count)

    def forward(self, x):
        return self.classifier(self.backbone(x))


def test_growth_preserves_old_rows_and_zeroes_new_rows():
    torch.manual_seed(4)
    original = TinyModel(2).eval()
    x = torch.randn(5, 3)
    old_output = original(x)
    old_weights = original.classifier.weight.detach().clone()
    old_bias = original.classifier.bias.detach().clone()
    grow_classifier(original, 2, 4)
    assert torch.equal(original.classifier.weight[:2], old_weights)
    assert torch.equal(original.classifier.bias[:2], old_bias)
    assert torch.count_nonzero(original.classifier.weight[2:]) == 0
    assert torch.count_nonzero(original.classifier.bias[2:]) == 0
    assert torch.equal(original(x)[:, :2], old_output)


def test_grown_checkpoint_loads_into_original_width():
    grown = TinyModel(4)
    original = TinyModel(2)
    load_compatible_state(original, grown.state_dict())
    assert torch.equal(original.classifier.weight, grown.classifier.weight[:2])
    assert torch.equal(original.classifier.bias, grown.classifier.bias[:2])


def test_old_checkpoint_loads_into_grown_width_with_zero_fill():
    old = TinyModel(2)
    grown = TinyModel(4)
    load_compatible_state(grown, old.state_dict())
    assert torch.equal(grown.classifier.weight[:2], old.classifier.weight)
    assert torch.count_nonzero(grown.classifier.weight[2:]) == 0
