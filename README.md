# NanoResFormer

**Basecalling-free resistance gene identification using a hybrid transformer in raw nanopore signals**

NanoResFormer is a deep learning model that directly analyzes raw nanopore sequencing signals to detect antibiotic resistance genes without requiring basecalling. This approach significantly speeds up analysis while maintaining high accuracy.

## Key Features

- **POD5-native pipeline**: Direct processing of POD5 files with no CSV conversion needed
- **Fast inference**: Optimized preprocessing and batched GPU inference
- **Memory-efficient**: Memory-mapped signal access for large datasets
- **Flexible models**: Three model variants (LOW, MIDDLE, HIGH) for different speed/accuracy tradeoffs
- **Integrated workflow**: Single command for extraction + inference

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA-compatible GPU (optional but recommended for inference)

### Install from source

```bash
git clone https://github.com/BioSys-BUT/NanoResFormer.git
cd NanoResFormer
pip install -e .
```

### Required dependencies

```bash
pip install torch numpy pandas pyarrow matplotlib psutil pod5
```

For GPU acceleration with FlashAttention (optional):
```bash
pip install flash-attn --no-build-isolation
```

## Usage

### Quick Start: Run inference on a POD5 file

The simplest workflow runs extraction and inference in one step:

```bash
# Fast inference (no images)
python -m nanoresformer.cli predict --pod5 run.pod5 output_dir/

# Inference with image visualization
python -m nanoresformer.cli predict_with_images --pod5 run.pod5 output_dir/
```

### Two-step workflow (for reusing extracted signals)

If you want to extract signals once and run multiple analyses:

```bash
# Step 1: Extract signals from POD5 to sharded format
python -m nanoresformer.cli extract run.pod5 --out extracted_signals/

# Step 2: Run inference on extracted signals
python -m nanoresformer.cli predict --index extracted_signals/index.parquet output_dir/
```

### Command-line options

#### `predict` command

Run inference on POD5 file or existing shard index:

```bash
python -m nanoresformer.cli predict [OPTIONS] OUTPUT_DIR

Required input (choose one):
  --pod5 PATH           Path to input POD5 file (auto-extracts to temp)
  --index PATH          Path to existing Parquet index file

Options:
  --csv_name NAME       Base name for output CSV (default: auto-generated)
  --OV PERCENT          Window overlap percentage 10-99 (default: 80)
  --Model VARIANT       Model: low, middle, high (default: middle)
  --device_pref DEVICE  Device: auto, cpu, cuda (default: auto)
  --shard-size N        Reads per shard when extracting (default: 1000)
  --no-preload          Disable sample preloading during extraction
```

#### `extract` command

Extract signals from POD5 to reusable sharded format:

```bash
python -m nanoresformer.cli extract POD5_PATH --out OUTPUT_DIR [OPTIONS]

Options:
  --shard-size N        Number of reads per shard (default: 1000)
  --no-preload          Disable sample preloading
```

#### `predict_with_images` command

Same as `predict` but also generates visualization PNGs:

```bash
python -m nanoresformer.cli predict_with_images [OPTIONS] OUTPUT_DIR
```

### Retraining on new resistance classes

Retraining keeps the existing inference workflow intact and writes a new checkpoint lineage to its own output directory. Use a labeled CSV (or Parquet manifest) and a frozen reference checkpoint. The supplied chunk-label CSV header is supported:

```csv
chunk_id,read_id,isolate_id,aac(6')-Ib,aac(6')-Ib-cr,aph(3'),bla_CTX-M,bla_NDM,bla_OXA-23,bla_OXA-48,bla_SHV,bla_TEM,qnrB,rmtA-G,sul1
```

Each resistance marker column is a binary indicator (`0`/`1`); rows may contain multiple positive marker labels. `read_id` must join to the shard metadata (`index.parquet`) or the CSV must include `file_shard`, `offset`, and `length`. Each row must identify a fixed 40,000-sample signal chunk; for full-read signals, provide `window_start` in the manifest or signal index. Keep all chunks from the same `isolate_id` together during data preparation; the retrainer uses isolate-aware stratification to avoid train/validation/test leakage. The label-column names are appended to the ordered class map in `classes.json`; prior entries are never reordered or removed.

Preview class growth, the freeze schedule, and class counts without writing model artifacts:

```bash
python -m nanoresformer.cli retrain data/labeled.csv runs/middle-v2 \
  --reference models/model_MIDDLE.pth --model middle --strategy distill --dry-run
```

Run retraining after the dry-run passes:

```bash
python -m nanoresformer.cli retrain data/labeled.csv runs/middle-v2 \
  --reference models/model_MIDDLE.pth --model middle --strategy distill \
  --epochs 20 --lr 0.0001 --head-lr 0.001 --lambda-distill 0.5 \
  --temperature 2 --replay-frac 0.2 --warmup-epochs 2 --seed 1337
```

The recommended strategy grows the classifier with zero-initialized new rows, freezes old classifier rows during warmup, and combines old-class distillation with replay samples available in the labeled training set. `--strategy lora` uses in-repository low-rank adapters instead of full backbone fine-tuning. Checkpoints are written only after the evaluation gate passes; `--force` explicitly overrides a failed gate and records the failure in the report.

Read `runs/middle-v2/checkpoints/<checkpoint>.evaluation.json` for per-class sensitivity/FPR, old-class deltas, new-class metrics, evaluated sample counts, parent checkpoint SHA-256, and gate status. A failed gate leaves its evaluation/config snapshots for inspection but does not publish a `.pt` checkpoint.

Rollback to any saved checkpoint without deleting later runs:

```bash
python -m nanoresformer.cli rollback runs/middle-v2 <checkpoint-name-or-hash-prefix>
```

The rollback command restores `active_checkpoint.pt` and that checkpoint's class map. Inference can use the checkpoint explicitly; class labels are read from its embedded class map or adjacent `classes.json`:

```bash
python -m nanoresformer.cli predict --index extracted_signals/index.parquet output/ \
  --checkpoint runs/middle-v2/checkpoints/<checkpoint>.pt
```

For a later retraining round, use the most recent checkpoint as `--reference` and the same output directory. The class map appends the next new marker columns while preserving existing indices.

| Parameter | Default | Rationale |
|---|---:|---|
| `--epochs` | 20 | bounded initial fine-tuning run |
| `--lr` | `1e-4` | conservative backbone update |
| `--head-lr` | `1e-3` | 10× backbone rate for new classifier rows |
| `--lambda-distill` | 0.5 | moderate old-class retention |
| `--temperature` | 2 | softens teacher probabilities |
| `--replay-frac` | 0.20 | mixes old examples without displacing most new data |
| `--warmup-epochs` | 2 | stabilizes new rows before backbone unfreezing |
| `--min-per-split` | 2 | minimum examples per class in each split; lower only when justified |
| `--seed` | 1337 | repeatable split, augmentation, and training order |
| `--strategy` | `distill` | combines old-class distillation and replay; `lora` is the lower-memory alternative |

### Model variants

| Model | Speed | Accuracy | Use case |
|-------|-------|----------|----------|
| `low` | Fastest | Good | Quick screening, large datasets |
| `middle` | Balanced | Best | Default, recommended for most use cases |
| `high` | Slower | Best for difficult genes | When maximum sensitivity is critical |

### Output format

Results are saved as CSV with columns:
- `num`: Sequential read number
- `ID`: Read identifier from POD5
- `found_genes`: Semicolon-separated list of detected genes (or "None")

Example:
```csv
num,ID,found_genes
00000001,read_abc123,blaSHV;aac(3)
00000002,read_def456,None
00000003,read_ghi789,tetA
```

When using `predict_with_images`, PNG visualizations are saved to `images_<csv_name>/` showing:
- Raw signal trace
- Per-window class probabilities for all 11 classes
- Predicted gene labels

## Architecture

NanoResFormer uses a hybrid CNN-Transformer architecture:

1. **1D CNN Encoder**: Downsamples raw signal while extracting features
2. **Positional Encoding**: Sinusoidal encoding for sequence position
3. **Transformer Block**: Self-attention for long-range context
4. **Global Pooling + Classifier**: 11-class softmax (10 genes + no gene)

The sliding window approach (default 80% overlap) enables gene localization within reads.

## Performance

Expected throughput on typical hardware:
- **GPU (RTX 4090)**: ~300k reads/hour with MIDDLE model at 80% overlap
- **CPU only**: ~50k reads/hour

Throughput scales with:
- Lower overlap (50-60% for screening)
- Smaller model variant (LOW)
- Larger batch sizes (more GPU memory)

## Citation

If you use NanoResFormer in your research, please cite:

Jakubicek et al., "Basecalling-free resistance gene identification using a hybrid transformer in raw nanopore signals", Frontiers in Microbiology (2026).

## License

MIT License - see LICENSE file for details.

## Development

### Project structure

```
nanoresformer/
├── cli.py                      # Main CLI entry point
├── NanoResFormer_predict.py    # Inference engine
├── utils.py                    # Utility functions
├── config/
│   └── default.py              # Default configuration
├── ingest/
│   ├── pod5_extractor.py       # POD5 → sharded NumPy extraction
│   └── shard_index.py          # Index management for shards
├── preprocess/
│   ├── normalize.py            # Signal normalization
│   ├── windowing.py            # Sliding window generation
│   └── dataset.py              # PyTorch Dataset/DataLoader
└── models/
    ├── transformer_model_LOW.py
    ├── transformer_model_MIDDLE.py
    └── transformer_model_HIGH.py
```

### Running tests

```bash
python -m pytest tests/
```

## Troubleshooting

### "Model file not found" error

Ensure model weights (.pth files) are present in the `models/` directory. Download from the release page if needed.

### CUDA out of memory

Reduce batch size or use a smaller model variant:
```bash
python -m nanoresformer.cli predict --pod5 run.pod5 output/ --Model low
```

### Slow performance

- Ensure you're using GPU (`--device_pref cuda`)
- Reduce overlap for screening runs (`--OV 50`)
- Use `--shard-size 2000` for better batching
