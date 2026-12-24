import numpy as np
import pandas as pd
import torch

from nanoresformer.retrain.class_map import ClassMap
from nanoresformer.retrain.dataset import AugmentConfig, NanoporeAugmentation, RetrainWindowDataset


def test_csv_multi_hot_labels_align_to_window(tmp_path):
    shard = tmp_path / "signals.npy"
    np.save(shard, np.asarray([[1, 2, 3, 4, 5]], dtype=np.float32))
    manifest = tmp_path / "labels.csv"
    pd.DataFrame([{
        "chunk_id": "chunk-1",
        "read_id": "read-1",
        "isolate_id": "isolate-1",
        "file_shard": str(shard),
        "offset": 0,
        "length": 5,
        "window_start": 1,
        "blaA": 1,
        "blaB": 1,
    }]).to_csv(manifest, index=False)
    dataset = RetrainWindowDataset(
        str(manifest), ClassMap(1, ("no gene", "blaA", "blaB")),
        window_length=4, seed=5,
    )
    signal, target, read_id, center = dataset[0]
    assert signal.shape == (4,)
    assert torch.equal(target, torch.tensor([0.0, 1.0, 1.0]))
    assert read_id == "read-1"
    assert center == 3


def test_seeded_signal_augmentation_is_repeatable():
    signal = np.linspace(-1, 1, 32, dtype=np.float32)
    config = AugmentConfig(probability=1.0)
    a = NanoporeAugmentation(config, seed=31)(signal.copy())
    b = NanoporeAugmentation(config, seed=31)(signal.copy())
    assert np.array_equal(a, b)
