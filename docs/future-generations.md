# Stella M1 — Future Generations

## Role of M1

Stella M1 is the foundation encoder for future Stella generations. It exposes
clean, modular interfaces so future reasoning and coding specialists can be
built on top without reimplementing the core encoder.

## What is NOT in M1

- **MoE router:** Do not implement the Mixture-of-Experts router in M1. M1
  must expose interfaces that allow future MoE integration (e.g., replacing
  the FFN with a MoE layer), but the router itself belongs to a later
  generation.
- **Text generation / autoregressive decoding:** M1 is an encoder-only,
  bidirectional model. No causal masking, no KV-cache, no generation loop.
- **Pretrained weights:** M1 is randomly initialized. Future generations may
  initialize from M1 checkpoints.

## Extensibility points

- `StellaEncoder` — reusable encoder; swap in expert FFNs later.
- `StellaMLMHead` / `StellaContrastiveHead` / `StellaClassificationHead` —
  swappable task heads.
- `StellaForSentencePairClassification` — modular pair-learning interface.
- Config-driven hyperparameters via `StellaConfig`.

## Integration path

Future work: add an MoE FFN block controlled by config, keep the same
`StellaLayer` residual/Pre-LN structure, and route tokens through experts
while preserving the recurrent-block weight-sharing contract.
