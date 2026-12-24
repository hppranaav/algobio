from dataclasses import asdict, dataclass
import random

import numpy as np
import torch
from torch import nn

from .losses import RetrainLoss
from .lora import inject_lora, merge_lora
from .replay import ReplayBuffer, ReplayItem, mix_replay


@dataclass(frozen=True)
class RetrainConfig:
    model: str = "middle"
    window_length: int = 40000
    epochs: int = 20
    lr: float = 1e-4
    head_lr: float = 1e-3
    lambda_distill: float = 0.5
    temperature: float = 2.0
    replay_fraction: float = 0.20
    replay_capacity: int = 1000
    ewc: bool = False
    ewc_lambda: float = 400.0
    warmup_epochs: int = 2
    seed: int = 1337
    batch_size: int = 32
    num_workers: int = 0
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    minimum_per_split: int = 2
    strategy: str = "distill"
    amplitude_scale_min: float = 0.90
    amplitude_scale_max: float = 1.10
    additive_noise_std: float = 0.02
    time_shift_max: int = 400
    augmentation_probability: float = 0.50
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    new_sensitivity_target: float = 0.80
    old_delta_sensitivity_pp: float = 1.0
    old_delta_fpr_pp: float = 1.0
    force: bool = False
    dry_run: bool = False

    def __post_init__(self):
        if self.epochs < 1 or self.warmup_epochs < 0:
            raise ValueError("epochs must be positive and warmup_epochs non-negative")
        if self.lr <= 0 or self.head_lr <= 0 or self.temperature <= 0:
            raise ValueError("learning rates and distillation temperature must be positive")
        if not 0 <= self.replay_fraction < 1:
            raise ValueError("replay_fraction must be between 0 and 1 (exclusive at 1)")
        if self.replay_capacity < 1:
            raise ValueError("replay_capacity must be positive")
        if not 0 <= self.new_sensitivity_target <= 1:
            raise ValueError("new_sensitivity_target must be between 0 and 1")
        if self.amplitude_scale_min <= 0 or self.amplitude_scale_max < self.amplitude_scale_min:
            raise ValueError("amplitude scaling range must be positive and ordered")
        if self.additive_noise_std < 0 or self.time_shift_max < 0:
            raise ValueError("augmentation noise and time shift must be non-negative")
        if not 0 <= self.augmentation_probability <= 1:
            raise ValueError("augmentation_probability must be between 0 and 1")
        if abs(self.train_fraction + self.val_fraction + self.test_fraction - 1.0) > 1e-6:
            raise ValueError("split fractions must sum to 1")

    def as_dict(self):
        return asdict(self)


@dataclass
class TrainingResult:
    model: nn.Module
    best_validation_loss: float
    epochs_completed: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class RetrainTrainer:
    def __init__(self, config: RetrainConfig):
        if config.strategy not in {"freeze", "lora", "distill", "full"}:
            raise ValueError("strategy must be freeze, lora, distill, or full")
        self.config = config
        seed_everything(config.seed)
        self.reference = None
        self.replay = ReplayBuffer(config.replay_capacity, config.seed)
        self.fisher = None
        self.anchor = None

    def prepare(self, model: nn.Module, reference: nn.Module) -> None:
        self.reference = reference.eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)
        stem = getattr(model.feature_extractor, "encoder", None)
        if stem is not None:
            for parameter in stem.parameters():
                parameter.requires_grad_(False)
        layers = getattr(model, "transformer_layers", None)
        if layers is not None:
            early_count = max(0, (len(layers) + 1) // 2)
            for layer in list(layers)[:early_count]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(False)
        if self.config.strategy == "lora":
            inject_lora(
                model,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
                dropout=self.config.lora_dropout,
                target_names=("ff",),
            )
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for name, parameter in model.named_parameters():
                if ".A" in name or ".B" in name or name.startswith("classifier"):
                    parameter.requires_grad_(True)

    def freeze_old_classifier_rows(self, model: nn.Module, old_count: int):
        weight = model.classifier.weight
        bias = model.classifier.bias
        hooks = []
        if weight.requires_grad:
            hooks.append(weight.register_hook(
                lambda grad: torch.cat([
                    grad.new_zeros((old_count, grad.shape[1]),
                                   dtype=grad.dtype, device=grad.device),
                    grad[old_count:],
                ])
            ))
        if bias is not None and bias.requires_grad:
            hooks.append(bias.register_hook(
                lambda grad: torch.cat([
                    grad.new_zeros((old_count,), dtype=grad.dtype, device=grad.device),
                    grad[old_count:],
                ])
            ))
        return hooks

    def estimate_fisher(self, loader, device) -> None:
        if self.reference is None:
            raise ValueError("EWC requires a frozen reference model")
        previous_require_grad = {}
        parameters = {
            name: parameter for name, parameter in self.reference.named_parameters()
            if not name.startswith("classifier")
        }
        for name, parameter in parameters.items():
            previous_require_grad[name] = parameter.requires_grad
            parameter.requires_grad_(True)
        anchor = {name: parameter.detach().clone() for name, parameter in parameters.items()}
        fisher = {name: torch.zeros_like(parameter) for name, parameter in parameters.items()}
        try:
            for batch in loader:
                waveforms = batch[0].to(device)
                labels = batch[1].to(device)
                old_width = self.reference.classifier.out_features
                if labels.ndim == 2:
                    old_targets = labels[:, :old_width]
                    keep = old_targets.any(dim=1)
                    if not keep.any():
                        continue
                    waveforms = waveforms[keep]
                    pseudo_labels = old_targets[keep].argmax(dim=1)
                else:
                    keep = labels < old_width
                    if not keep.any():
                        continue
                    waveforms = waveforms[keep]
                    pseudo_labels = labels[keep]
                logits = self.reference(waveforms)
                loss = torch.nn.functional.cross_entropy(logits, pseudo_labels)
                gradients = torch.autograd.grad(loss, tuple(parameters.values()))
                for (name, _), gradient in zip(parameters.items(), gradients):
                    fisher[name].add_(gradient.detach().pow(2))
        finally:
            for name, parameter in parameters.items():
                parameter.requires_grad_(previous_require_grad[name])
        denominator = max(len(loader), 1)
        self.fisher = {name: value / denominator for name, value in fisher.items()}
        self.anchor = anchor

    def build_optimizer(self, model: nn.Module):
        backbone = [p for name, p in model.named_parameters() if not name.startswith("classifier")]
        head = list(model.classifier.parameters())
        groups = []
        if backbone:
            groups.append({"params": backbone, "lr": self.config.lr})
        if head:
            groups.append({"params": head, "lr": self.config.head_lr})
        return torch.optim.Adam(groups)

    def _seed_replay(self, train_loader, old_class_indices) -> None:
        dataset = getattr(train_loader, "dataset", None)
        if dataset is None or not old_class_indices or self.config.replay_fraction <= 0:
            return
        augmenter = getattr(dataset, "augmenter", None)
        if hasattr(dataset, "augmenter"):
            dataset.augmenter = None
        try:
            for index in range(len(dataset)):
                waveform, target, read_id, _ = dataset[index]
                if target.ndim == 1 and target[old_class_indices].any():
                    self.replay.add(
                        ReplayItem(waveform.detach().cpu(), target.detach().cpu(), str(read_id))
                    )
                if len(self.replay.items) >= self.config.replay_capacity:
                    break
        finally:
            if hasattr(dataset, "augmenter"):
                dataset.augmenter = augmenter

    def train(self, model: nn.Module, train_loader, val_loader, old_class_indices=()) -> TrainingResult:
        seed_everything(self.config.seed)
        device = next(model.parameters()).device
        model.train()
        # Include currently frozen parameters so the warmup unfreeze schedule
        # does not leave them absent from the optimizer.
        optimizer = self.build_optimizer(model)
        if self.config.ewc:
            if self.config.strategy == "lora":
                raise ValueError("EWC is not supported with LoRA adapters")
            self.estimate_fisher(train_loader, self.reference_device)
        if self.config.warmup_epochs == 0 and self.config.strategy != "lora":
            for parameter in model.parameters():
                parameter.requires_grad_(True)
        criterion = RetrainLoss(
            old_class_indices,
            lambda_distill=self.config.lambda_distill,
            temperature=self.config.temperature,
            ewc=self.config.ewc,
            ewc_lambda=self.config.ewc_lambda,
        )
        row_freeze_hooks = (
            self.freeze_old_classifier_rows(model, max(old_class_indices) + 1)
            if old_class_indices and self.config.warmup_epochs > 0 else []
        )
        self._seed_replay(train_loader, old_class_indices)
        best_loss = float("inf")
        completed = 0
        for epoch in range(self.config.epochs):
            model.train()
            for batch in train_loader:
                waveforms, labels = batch[0].to(device), batch[1].to(device)
                waveforms, labels = mix_replay(
                    waveforms, labels, self.replay, self.config.replay_fraction
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(waveforms)
                reference_logits = None
                if self.config.strategy in {"distill"} and self.reference is not None:
                    with torch.no_grad():
                        reference_logits = self.reference(
                            waveforms.to(self.reference_device)
                        ).to(device)
                loss = criterion(
                    logits, labels, reference_logits, model=model,
                    fisher=self.fisher, anchor=self.anchor,
                )
                loss.backward()
                optimizer.step()
                original_labels = batch[1]
                if original_labels.ndim == 2 and old_class_indices:
                    old_mask = original_labels[:, old_class_indices].any(dim=1).cpu()
                    if old_mask.any():
                        self.replay.add_batch(
                            batch[0][old_mask].cpu(),
                            original_labels[old_mask].cpu(),
                            [batch[2][i] for i, keep in enumerate(old_mask.tolist()) if keep]
                            if len(batch) > 2 else (),
                        )
            model.eval()
            validation_loss = 0.0
            count = 0
            with torch.no_grad():
                for batch in val_loader:
                    waveforms, labels = batch[0].to(device), batch[1].to(device)
                    logits = model(waveforms)
                    if labels.ndim == 2:
                        batch_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            logits, labels.to(dtype=logits.dtype)
                        )
                    else:
                        batch_loss = torch.nn.functional.cross_entropy(logits, labels)
                    validation_loss += float(batch_loss)
                    count += 1
            if count:
                validation_loss /= count
            if validation_loss < best_loss:
                best_loss = validation_loss
            completed = epoch + 1
            if epoch + 1 == self.config.warmup_epochs:
                for hook in row_freeze_hooks:
                    hook.remove()
            if epoch + 1 == self.config.warmup_epochs and self.config.strategy != "lora":
                for parameter in model.parameters():
                    parameter.requires_grad_(True)
        if self.config.strategy == "lora":
            merge_lora(model)
        return TrainingResult(model, best_loss, completed)

    @property
    def reference_device(self):
        if self.reference is None:
            return torch.device("cpu")
        return next(self.reference.parameters()).device
