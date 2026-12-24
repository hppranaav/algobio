from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from nanoresformer.preprocess.normalize import normalize_signal
from nanoresformer.retrain.class_map import ClassMap


@dataclass(frozen=True)
class AugmentConfig:
    amplitude_scale_range: tuple[float, float] = (0.90, 1.10)
    additive_noise_std: float = 0.02
    time_shift_max: int = 400
    probability: float = 0.50


class NanoporeAugmentation:
    def __init__(self, config: AugmentConfig, seed: int = 1337):
        self.config = config
        self.rng = np.random.default_rng(seed)

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        if self.rng.random() > self.config.probability:
            return signal
        low, high = self.config.amplitude_scale_range
        signal = signal * np.float32(self.rng.uniform(low, high))
        signal = signal + self.rng.normal(
            0.0, self.config.additive_noise_std, size=signal.shape
        ).astype(np.float32)
        shift = int(self.rng.integers(-self.config.time_shift_max,
                                      self.config.time_shift_max + 1))
        if shift:
            signal = np.roll(signal, shift)
            if shift > 0:
                signal[:shift] = 0
            else:
                signal[shift:] = 0
        return signal.astype(np.float32)


class RetrainWindowDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        class_map: ClassMap,
        window_length: int = 40000,
        seed: int = 1337,
        augment: AugmentConfig | None = None,
        indices: Iterable[int] | None = None,
        training: bool = False,
    ):
        self.manifest_path = manifest_path
        self.class_map = class_map
        self.window_length = window_length
        self.training = training
        self._shards = {}
        self.augmenter = NanoporeAugmentation(
            augment or AugmentConfig(), seed
        ) if augment is not None or training else None

        p = Path(manifest_path)
        if not p.exists():
            raise FileNotFoundError(f"training data not found: {p}")
        if p.suffix.lower() == ".csv":
            import pandas as pd
            self.rows = pd.read_csv(p).to_dict("records")
        elif p.suffix.lower() in (".parquet", ".pq"):
            import pandas as pd
            self.rows = pd.read_parquet(p).to_dict("records")
        else:
            raise ValueError("manifest must be .csv or .parquet")
        if self.rows and not all(k in self.rows[0] for k in ("file_shard", "offset", "length")):
            sidecar = p.parent / "index.parquet"
            if not sidecar.exists():
                raise ValueError(
                    "CSV/manifest rows need file_shard, offset, and length, or a "
                    "companion index.parquet keyed by read_id"
                )
            import pandas as pd
            index_rows = pd.read_parquet(sidecar).to_dict("records")
            by_read = {str(r["read_id"]): r for r in index_rows}
            for row in self.rows:
                record = by_read.get(str(row.get("read_id")))
                if record is None:
                    raise ValueError(f"no signal index row for read_id={row.get('read_id')}")
                row.update({key: record[key] for key in ("file_shard", "offset", "length")})
                if "window_start" not in row and "window_start" in record:
                    row["window_start"] = record["window_start"]
                shard_path = Path(row["file_shard"])
                if not shard_path.is_absolute():
                    row["file_shard"] = str((sidecar.parent / shard_path).resolve())
        else:
            for row in self.rows:
                shard_path = Path(row["file_shard"])
                if not shard_path.is_absolute():
                    row["file_shard"] = str((p.parent / shard_path).resolve())
        if indices is not None:
            all_rows = self.rows
            self.rows = [all_rows[i] for i in indices]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        read_id = str(row.get("read_id", idx))
        if "file_shard" in row:
            shard_path = row["file_shard"]
            if shard_path not in self._shards:
                self._shards[shard_path] = np.load(shard_path, mmap_mode="r")
            shard = self._shards[shard_path]
            offset = int(row["offset"])
            length = int(row["length"])
            if shard.ndim == 2:
                signal = np.asarray(shard[offset, :length], dtype=np.float32)
            else:
                signal = np.asarray(shard[offset:offset + length], dtype=np.float32)
        else:
            raise ValueError("manifest row requires file_shard, offset, and length")

        signal = normalize_signal(signal)
        if len(signal) < self.window_length:
            raise ValueError(
                f"signal for read {read_id} has {len(signal)} samples; "
                f"requires at least {self.window_length}"
            )
        window_start = int(row.get("window_start", 0))
        if window_start < 0 or window_start + self.window_length > len(signal):
            if len(signal) == self.window_length and window_start == 0:
                pass
            else:
                raise ValueError(
                    f"window_start={window_start} does not select a {self.window_length}-sample "
                    f"window from read {read_id} (length={len(signal)})"
                )
        center = window_start + self.window_length // 2
        signal = np.asarray(signal[window_start:window_start + self.window_length], dtype=np.float32)
        if self.augmenter is not None:
            signal = self.augmenter(signal)

        labels = []
        for name in self.class_map.classes:
            if name in row and row[name] in (1, "1", 1.0, True, "True"):
                labels.append(name)
        if not labels:
            raw = row.get("labels")
            if isinstance(raw, str):
                labels = [name.strip() for name in raw.split(";") if name.strip()]
            elif isinstance(raw, list):
                labels = raw
        target = torch.zeros(len(self.class_map.classes), dtype=torch.float32)
        if labels:
            for name in labels:
                target[self.class_map.index(name)] = 1.0
        else:
            target[self.class_map.index("no gene")] = 1.0
        return (
            torch.from_numpy(signal),
            target,
            read_id,
            center,
        )


def create_retrain_loader(
    dataset: Dataset,
    *,
    batch_size: int = 32,
    seed: int = 1337,
    shuffle: bool = True,
    num_workers: int = 0,
    replay=None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % (2 ** 32)
        np.random.seed(worker_seed)
        import random
        random.seed(worker_seed)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and getattr(worker_info.dataset, "augmenter", None) is not None:
            worker_info.dataset.augmenter.rng = np.random.default_rng(worker_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=seed_worker,
        pin_memory=torch.cuda.is_available(),
    )
