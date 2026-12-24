import random
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReplayItem:
    waveform: torch.Tensor
    label: torch.Tensor | int
    read_id: str = ""


class ReplayBuffer:
    def __init__(self, capacity: int = 1000, seed: int = 1337):
        self.capacity = capacity
        self.items: list[ReplayItem] = []
        self.rng = random.Random(seed)

    def add(self, item: ReplayItem) -> None:
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            index = self.rng.randrange(self.capacity)
            self.items[index] = item

    def add_batch(self, waveforms: torch.Tensor, labels: torch.Tensor, read_ids=()) -> None:
        read_ids = tuple(read_ids) if read_ids else ("",) * len(labels)
        for i in range(len(labels)):
            label = labels[i].detach().cpu().clone() if labels.ndim == 2 else int(labels[i])
            self.add(ReplayItem(waveforms[i].detach().cpu(), label, str(read_ids[i])))

    def sample(self, count: int) -> list[ReplayItem]:
        if not self.items:
            return []
        return [self.rng.choice(self.items) for _ in range(max(0, count))]


def mix_replay(batch_waveforms, batch_labels, replay: ReplayBuffer, replay_fraction: float):
    if not 0 <= replay_fraction < 1:
        raise ValueError("replay_fraction must be between 0 and 1 (exclusive at 1)")
    if replay_fraction == 0 or not replay.items:
        return batch_waveforms, batch_labels
    replay_count = min(
        len(replay.items),
        max(1, math.ceil(len(batch_labels) * replay_fraction / (1.0 - replay_fraction))),
    )
    items = replay.sample(replay_count)
    replay_x = torch.stack([item.waveform for item in items]).to(batch_waveforms.device)
    if batch_labels.ndim == 2:
        replay_y = torch.stack([
            item.label if isinstance(item.label, torch.Tensor)
            else torch.nn.functional.one_hot(
                torch.tensor(item.label), num_classes=batch_labels.shape[1]
            ).to(torch.float32)
            for item in items
        ]).to(batch_labels.device, dtype=batch_labels.dtype)
    else:
        replay_y = torch.tensor([item.label for item in items], dtype=torch.long, device=batch_labels.device)
    return (
        torch.cat([batch_waveforms, replay_x]),
        torch.cat([batch_labels, replay_y]),
    )
