# Stella M1 Architecture

## Overview

Stella M1 is a compact, CPU-oriented, bidirectional Transformer encoder.
It is ModernBERT-inspired but implemented independently with randomly
initialized weights. It is not a pretrained copy of any existing model.

## Model diagram

```
Input token IDs
      |
      v
+---------------------------+
| Token Embeddings (8192 x 192)  |  <- independent from MLM head
| LayerNorm + Dropout             |
+---------------------------+
      |
      v
+---------------------------+
| Layer 1 (independent)     |  <- Pre-LN Attention + GeGLU FFN
|   - Full/global or local  |
+---------------------------+
      |
      v
+---------------------------+
| RECURRENT BLOCK x N       |  <- N = num_recurrent_passes (default 3)
|                           |  <- SAME weights reused every pass
|   Layer 2 (local attn)    |      (each layer keeps own params)
|   Layer 3 (global attn)   |
|   Layer 4 (local attn)    |
|   Layer 5 (local attn)    |
+---------------------------+
      |
      v
+---------------------------+
| Layer 6 (independent, global)  |  <- Pre-LN Attention + GeGLU FFN
+---------------------------+
      |
      v
Contextual token embeddings (batch, seq, 192)
      |
      +---> CLS token -> sentence representation (192)
      |           |
      |           v
      |     Contrastive projection head (L2-normalized)
      |     Classification head
      |
      +---> MLM head (independent decoder -> vocab logits)
```

## Attention layout

| Logical layer | Attention type      | Window    | Notes                      |
|---------------|---------------------|-----------|----------------------------|
| 1             | Global              | full      | Independent processing     |
| 2             | Local               | 128       | Recurrent block (shared)   |
| 3             | Global              | full      | Recurrent block (shared)   |
| 4             | Local               | 128       | Recurrent block (shared)   |
| 5             | Local               | 128       | Recurrent block (shared)   |
| 6             | Global              | full      | Independent final layer    |

- Local attention: token i attends to j when |i - j| <= window (bidirectional).
- `is_causal=False`; bidirectional context preserved at every layer.
- RoPE applied to query and key at every attention execution.

## Recurrent depth

Conceptually:

```
Input -> Layer 1 -> [Layer 2 -> Layer 3 -> Layer 4 -> Layer 5] x 3 -> Layer 6 -> Output
```

- Layers 2–5 share identical weights across all 3 passes (one `nn.ModuleList`
  invoked 3 times), not three separate copies.
- Residual connections and Pre-LayerNorm preserved every pass.
- Gradients flow through all passes (no detachment).
- Pass count configurable; a one-pass config is provided for comparison.

## Parameter accounting (8,192-vocab default, no weight tying)

All numbers are exact, computed at runtime by `stella.utils.count_parameters`
and asserted in `tests/architecture/test_model.py`.

Component breakdown (hidden=192, heads=6, head_dim=32 → all_head_size=192,
intermediate=384, vocab=8192):

- Token embedding: 8192 × 192 = 1,572,864
- Embedding LayerNorm: 192 × 2 = 384
- Per Transformer layer:
  - QKV proj: 192 × 576 + 576 = 111,168
  - Out proj: 192 × 192 + 192 = 37,056
  - GeGLU up: 192 × 768 + 768 = 148,224
  - GeGLU down: 384 × 192 + 192 = 73,920
  - 2 × LayerNorm: 2 × (192 + 192) = 768
  - Layer total: 371,136
- Layer 1 (independent): 371,136
- Layers 2–5 (recurrent block, counted ONCE — shared across passes): 4 × 371,136 = 1,484,544
- Layer 6 (independent): 371,136
- MLM head:
  - dense: 192 × 192 + 192 = 37,056
  - LayerNorm: 384
  - decoder: 192 × 8192 + 8192 = 1,581,056
  - Head total: 1,618,496

**StellaForMaskedLM total: 1,573,248 + 2,226,816 + 1,618,496 = 5,418,560**
(trainable parameters, ~5.42M)

Run `python scripts/benchmark.py` for the exact count of your configured model.
The value printed there and in CI is authoritative; do not rely on estimates.

## Configurability

All hyperparameters live in `StellaConfig` (`src/stella/config.py`) and can be
changed without editing source code:

- `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`,
  `head_dim`, `intermediate_size`, `max_position_embeddings`,
  `local_attention_window`, `global_attention_layers`,
  `num_recurrent_passes`, `layer_norm_eps`, `initializer_range`,
  `projection_dim`, `contrastive_temperature`, `classifier_dropout`.
