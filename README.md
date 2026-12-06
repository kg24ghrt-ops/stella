# Stella M1

**Stella M1 — Compact CPU-oriented Recurrent Hybrid Language Understanding Model.**

Stella M1 is the first generation of the Stella AI project: a small, fast,
CPU-friendly bidirectional Transformer encoder for English language
understanding. It is designed to be the foundation for future Stella
generations and eventual integration into a larger Mixture-of-Experts (MoE)
ecosystem.

**Stella M1 is not a conversational text-generation model.** It produces
contextual semantic representations, sentence embeddings, similarity scores,
and classification outputs.

---

## What it is

- A 6-layer bidirectional Transformer encoder (hidden 192, 6 heads, head dim
  32, FFN 384, GeGLU, RoPE, Pre-LayerNorm).
- Hybrid local/full-global attention (window 128; global at logical layers 3
  and 6).
- **Recurrent depth:** Layers 2–5 reuse the same weights across 3 computational
  passes (configurable). Conceptually:
  `Input -> Layer 1 -> [Layer 2..5] x 3 -> Layer 6 -> Output`.
- Randomly initialized weights (no pretrained checkpoint).
- ~5.42M trainable parameters (8,192-vocab default); exact count reported by the
  benchmark and CI.
- Hugging Face `PreTrainedModel`-compatible (`save_pretrained` /
  `from_pretrained`).
- CPU-only; no CUDA dependencies.

## Learning objectives

- **Masked Language Modeling (MLM)** — primary pretraining objective with
  dynamic masking, configurable probability, special-token/padding handling.
- **Contrastive learning** — sentence projection head with configurable pooling
  and temperature, positive/negative pairs.
- **Sentence relationship learning** — modular sentence-pair interface (no
  hardcoded labeling).
- **Classification** — reusable classification heads; encoder reusable
  independently of task heads.

## Hardware constraints

- CPU: 2 vCPUs. RAM: 16–18 GB. GPU: none.
- Framework: PyTorch + Hugging Face Transformers.
- Training environment: Hugging Face CPU Docker/container.
- Efficient CPU execution, modest memory, reproducible training.

## Repository contents

```
AGENTS.md          # read before modifying (mandatory for AI agents)
README.md
LICENSE
pyproject.toml
.github/workflows/ # CI/CD: quality, architecture, training-smoke, integration, benchmark
configs/           # model/training reference YAMLs
src/stella/        # model, tokenizer, data, training, inference, utils
scripts/           # train.py, evaluate.py, benchmark.py, train_tokenizer.py
tests/             # architecture, training, inference, integration
docs/              # architecture.md, training.md, cpu-optimization.md, ...
```

## Installation

```bash
git clone https://github.com/kg24ghrt-ops/stella.git
cd stella
pip install -e ".[dev]"
```

## Configuration

All hyperparameters live in `src/stella/config.py` (`StellaConfig`) and
`src/stella/training/arguments.py` (`StellaTrainingArguments`). Change values
there — no source-code edits required. Reference YAMLs are in `configs/`.

## Training (manual)

Actual model training is performed **manually by you** inside Hugging Face's
CPU Docker container. This repository prepares the implementation; it does not
train or download any corpus.

1. Select and supply a local training corpus (dataset selection is your
   decision — it is deliberately postponed in this implementation).
2. Run `scripts/train.py` explicitly with `--train-path` (or `--synthetic` for a
   CI smoke test only).
3. See `docs/training.md` for the full HF container procedure.

Do not treat a successful synthetic smoke test as real-world training.

## Testing & CI/CD

All validation runs in GitHub Actions. Do not run the test suite or training
locally as a requirement.

```bash
pytest -q          # optional local run
ruff check src scripts tests
```

Workflows: `quality.yml`, `architecture-tests.yml`, `training-smoke.yml`,
`integration.yml`, `benchmark.yml`.

## Documentation

- `docs/architecture.md` — model diagram and parameter accounting.
- `docs/training.md` — manual HF container training procedure; distinguishes
  synthetic CI testing from real training.
- `docs/cpu-optimization.md` — CPU benchmarking guidance.
- `docs/evaluation.md` — evaluation approach.
- `docs/future-generations.md` — extensibility and MoE integration notes.

## AGENTS.md

`AGENTS.md` contains the project architecture, conventions, testing
requirements, resource constraints, and instructions for future AI coding
agents. Read it before modifying the project.

---

**Status:** Implementation complete, ready for dataset selection and manual
training on Hugging Face. No model has been trained yet.
