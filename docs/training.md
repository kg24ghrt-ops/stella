# Stella M1 Training

## Important: training is manual

Actual model training is performed **manually by you** inside Hugging Face's
CPU Docker/container environment. This repository prepares a complete,
reproducible training implementation; it does **not** train, download a corpus,
or select a dataset on your behalf.

A successful synthetic smoke test in CI is NOT real-world model training.

## What is provided

- `StellaTrainingArguments` (`src/stella/training/arguments.py`) — all
  hyperparameters, independent of dataset selection.
- `Trainer` (`src/stella/training/trainer.py`) — CPU training loop with:
  - AdamW optimizer, linear warmup LR scheduler
  - Gradient accumulation and gradient clipping
  - Checkpoint saving and recovery (interrupt-safe, atomic rename)
  - Train/validation separation, logging, loss reporting
  - Reproducible random seeds
  - Synthetic-data smoke-training mode for CI
- `scripts/train.py` — manual entry point (invoked explicitly by you).
- `scripts/train_tokenizer.py` — tokenizer training from local text files.

## Dataset selection (your decision)

Dataset selection is deliberately postponed. Do not:
- Download large datasets here.
- Hardcode a corpus.
- Assume a particular training mixture.

When ready, supply a local text file (one document per line) or a CSV with a
`text` column, and pass `--train-path`. For sentence-pair or classification
objectives, supply a CSV with `text_a`, `text_b`, and optional `label`.

## Manual Hugging Face container procedure

1. Build/start the Hugging Face CPU Docker image (PyTorch + transformers).
2. Clone this repo into the container.
3. Install dependencies: `pip install -e ".[dev]"`.
4. (Optional) Train a tokenizer from your local corpus:
   `python scripts/train_tokenizer.py --files corpus.txt --output-dir ./tokenizer`.
5. Run training explicitly:
   ```bash
   python scripts/train.py \
     --objective mlm \
     --train-path /path/to/corpus.txt \
     --max-steps 100000 \
     --batch-size 8 \
     --output-dir ./outputs \
     --seed 42
   ```
6. Training resumes from `--resume-from-checkpoint` if interrupted.

## Synthetic CI smoke test vs real training

|                      | CI smoke test          | Real training          |
|----------------------|------------------------|------------------------|
| Data                 | Synthetic (random IDs) | Your local corpus      |
| Purpose              | Validate the pipeline  | Produce a model        |
| Steps                | Small (tens)           | Large (your choice)    |
| Triggered by         | GitHub Actions         | You, manually            |
| Model quality claim  | None                   | Your responsibility    |

## Reproducibility

- `set_seed(seed)` sets Python, NumPy, and PyTorch CPU seeds.
- Checkpoints store `training_args.json` and `trainer_state.pt` (optimizer,
  scheduler, global step, history).
- `save_total_limit` controls how many checkpoints are retained.
