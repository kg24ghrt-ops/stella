# Stella M1 — AGENTS.md

**Future AI coding agents must read this file before modifying the project.**

Stella M1 is a compact, CPU-oriented, bidirectional Transformer encoder for
English language understanding. It is the first generation of the Stella AI
project and is designed to become the foundation for future Stella generations
and eventual integration into a Mixture-of-Experts ecosystem.

It is NOT a conversational text-generation model.

---

## 1. Project purpose

- General English language understanding.
- Contextual semantic representations.
- Sentence-level semantic similarity.
- Sentence relationship understanding.
- Classification and structured language interpretation.
- Reusable representations for future reasoning and coding specialists.

Target hardware: 2 vCPUs, 16–18 GB RAM, no GPU, PyTorch, Hugging Face
Transformers, CPU Docker/container training environment.

---

## 2. Architecture (do not silently change)

### 2.1 Model
- Bidirectional Transformer encoder (ModernBERT-inspired).
- 6 logical layers, hidden 192, 6 attention heads, head dim 32, FFN 384.
- FFN activation: GeGLU. Position encoding: RoPE (parameter-free).
- Normalization: Pre-LayerNorm.
- Vocabulary: configurable, initial target 8,192. Max context: 1,024 tokens.
- Attention: hybrid local + full bidirectional global. No causal masking.
- Weight tying: NOT used; MLM head has its own independent decoder weight.
- Weights are initialized randomly (no pretrained checkpoint).

### 2.2 Attention architecture
- Local attention: selected layers, bidirectional window 128 tokens.
- Global attention: logical layers 3 and 6 (full bidirectional).
- Implemented via `F.scaled_dot_product_attention` (native SDPA); no attention
  internals reimplemented.
- `is_causal=False` — bidirectional context is preserved.

### 2.3 Recurrent depth (defining feature)
Conceptually:

```
Input -> Layer 1 -> [Layer 2 -> Layer 3 -> Layer 4 -> Layer 5] x N -> Layer 6 -> Output
```

- Layers 2–5 share the SAME weights across all N passes (default N=3).
- Do NOT create three separate copies of these layers.
- Each layer retains its own parameters; the same module instances are invoked
  once per pass, keeping the computation graph connected.
- Residual connections and normalization preserved at every pass.
- RoPE applied at every attention execution.
- Gradients propagate through all recurrent passes (no detachment).
- Configurable recurrent-pass count; one-pass config provided for comparison.

### 2.4 Parameter count (actual, not estimated)
Run `python scripts/benchmark.py` or `python -c "from stella.utils import count_parameters; ..."`.
With the default 8,192-vocab config (no weight tying) the model has **5,418,560**
trainable parameters (~5.42M). The exact count is printed by the benchmark and
architecture tests; CI asserts it falls between 1M and 20M.

---

## 3. Hybrid learning objectives

- **MLM** (primary pretraining): dynamic masking, configurable probability,
  special-token handling, padding exclusion, loss masking.
- **Contrastive**: sentence projection head, configurable pooling/temperature,
  positive/negative pairs, batch-aware, modular (enable/disable/replace).
- **Sentence relationship**: modular sentence-pair interface; no hardcoded
  dataset or labeling scheme.
- **Classification**: reusable classification heads; encoder reusable
  independently of task heads.

---

## 4. Project structure

```
stella/
├── AGENTS.md
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── .github/workflows/   <- CI/CD workflows (do not remove)
├── configs/             <- model/training reference YAMLs
├── src/stella/
│   ├── __init__.py
│   ├── config.py        <- StellaConfig (all hyperparams)
│   ├── tokenizer/       <- tokenizer train/load interface
│   ├── model/           <- encoder, attention, recurrent, embeddings, heads
│   ├── objectives/      <- (reserved) modular objective losses
│   ├── data/            <- generic dataset interfaces (validation)
│   ├── training/        <- arguments, Trainer (AdamW, scheduler, checkpoints)
│   ├── inference/       <- stateless inference API
│   └── utils/           <- parameter counting, device helpers
├ scripts/               <- train.py, evaluate.py, benchmark.py, train_tokenizer.py
├ tests/                 <- architecture, training, inference, integration
└ docs/                  <- README, architecture.md, training.md, ...
```

Do not add databases, services, background processes, or unnecessary frameworks.

---

## 5. Development conventions

- **No CUDA-only dependencies.** All code must run on CPU. Do not assume a GPU.
- **No global mutable model state.** Components are independently testable.
- **Configurable hyperparameters** via `StellaConfig` / `StellaTrainingArguments`
  without source-code modifications.
- **CPU efficiency first:** native SDPA, dynamic padding, sequence bucketing,
  avoid Python loops in hot tensor paths. No optimization without measurement.
- **Reproducibility:** set seeds (`stella.training.set_seed`).
- **Interrupt-safe checkpoints:** `Trainer.save_checkpoint` writes to a temp
  dir then atomically renames; `save_total_limit` rotates old checkpoints.
- **No local test execution.** CI (GitHub Actions) runs the test suite.
- **No full training, no dataset downloads, no dataset selection.** Dataset
  choice is postponed and must be made manually by the user.

---

## 6. Testing

Tests live under `tests/` (architecture, training, inference, integration) and
run via GitHub Actions. PyTest is the framework.

Key verifications:
- Parameter sharing across recurrent passes; no parameter duplication.
- Correct execution count, tensor dimensions, gradient propagation.
- Stable forward/backward; finite losses/grads.
- Consistent behavior across pass counts (1 vs 3).
- MLM output shape/loss; contrastive head; sentence embeddings.
- Attention masking (local + global), RoPE determinism, padding exclusion.
- Synthetic-data smoke training: loss, backward, optimizer updates,
  checkpoint save/reload, training recovery.
- Tokenizer load, model serialize/deserialize, inference API, CPU-only.

Run locally (optional): `pytest -q` (requires torch/transformers installed).

---

## 7. CI/CD (GitHub Actions)

Workflows (`.github/workflows/`):
- `quality.yml` — Python syntax, formatting (ruff), linting, type check,
  dependency validation.
- `architecture-tests.yml` — model init, param count, shapes, masking, RoPE,
  recurrent sharing, gradients, MLM, contrastive, sentence embeddings.
- `training-smoke.yml` — synthetic data, tiny model, few steps, checkpoint
  save/reload, recovery.
- `integration.yml` — tokenizer load, serialize/deserialize, inference API,
  config compatibility, CPU-only, end-to-end synthetic.
- `benchmark.yml` — optional lightweight CPU performance regression (timing
  thresholds do NOT block commits).

Rules:
- Pinned dependency versions; cache dependencies; no GPU runners.
- All mandatory workflows must complete successfully.
- Do not report success before checking actual workflow results.
- On failure: inspect logs, fix, push, rerun.

---

## 8. Training (manual)

Actual training is performed manually by the user inside Hugging Face's CPU
Docker container. This repo prepares the implementation; it does not train.

- Do not start full training, download corpora, or select datasets here.
- `scripts/train.py` is the manual entry point (invoked explicitly).
- `--synthetic` runs a CI smoke test; real training requires `--train-path`.
- See `docs/training.md` for the manual HF container procedure.

---

## 9. Resource constraints

- CI jobs must be small and CPU-friendly (tiny models, few steps).
- Do not consume significant resources in CI.
- Benchmark results are tracked for comparison, not gating.

---

## 10. Future extensibility

- M1 exposes clean interfaces for future Stella reasoning/coding specialists.
- Do NOT implement the MoE router in M1.
- The encoder is independently reusable; task heads are modular and swappable.

---

## 11. Commands

| Task | Command |
|------|---------|
| Install deps | `pip install -e ".[dev]"` |
| Run tests | `pytest -q` |
| Lint | `ruff check src scripts tests` |
| Format | `ruff format --check src scripts tests` |
| Type check | `mypy src` |
| Benchmark (CPU) | `python scripts/benchmark.py` |
| Smoke train (synthetic) | `python scripts/train.py --synthetic` |

---

**Last updated:** initial implementation. Keep this file in sync with any
architectural change.
