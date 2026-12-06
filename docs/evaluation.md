# Stella M1 Evaluation

## Scope

Stella M1 produces contextual token embeddings, sentence embeddings, MLM
predictions, similarity scores, and classification logits. Evaluation covers:

- Semantic similarity between sentence pairs (cosine similarity of sentence
  embeddings).
- Masked language modeling (perplexity / token prediction accuracy on held-out
  masked tokens).
- Classification accuracy on downstream language-understanding tasks.
- Sentence-pair relationship understanding (modular interface; labeling
  scheme caller-defined).

## No training claims

Do not claim Stella is trained before actual training happens. Evaluation
results are only meaningful after you perform manual training on a selected
corpus.

## Synthetic evaluation (CI)

CI uses synthetic data only to verify that:
- Embeddings are finite and shaped correctly.
- Similarity of identical sentences ≈ 1.0.
- MLM loss is finite and decreases over smoke-training steps.
- Classification forward/backward works.

## Real evaluation (your responsibility)

After manual training, evaluate on your chosen benchmark(s) and report results
separately. This repo does not ship evaluation datasets.
