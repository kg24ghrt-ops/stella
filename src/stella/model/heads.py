"""Task heads for Stella M1: MLM, contrastive projection, classification."""

import torch.nn as nn


class StellaMLMHead(nn.Module):
    """Masked language modeling head.

    Projects contextual token embeddings to vocabulary logits. The decoder is a
    separate linear projection (its own weight and bias) so that
    ``save_pretrained`` / ``from_pretrained`` serialization works cleanly with
    tied-weight-free checkpoints. Weight tying with the token embedding can be
    re-added externally if desired without changing this head's interface.
    """

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.GELU()
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=True)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        logits = self.decoder(hidden_states)
        return logits


class StellaContrastiveHead(nn.Module):
    """Sentence-level projection head for contrastive learning.

    Pools token embeddings into a sentence representation, projects it, and
    L2-normalizes for cosine-similarity contrastive loss.
    """

    def __init__(self, config):
        super().__init__()
        self.projection_dim = config.projection_dim
        self.dense = nn.Linear(config.hidden_size, config.projection_dim)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(config.projection_dim, eps=config.layer_norm_eps)

    def forward(self, sentence_embedding):
        projected = self.dense(sentence_embedding)
        projected = self.activation(projected)
        projected = self.norm(projected)
        return nn.functional.normalize(projected, p=2, dim=-1)


class StellaClassificationHead(nn.Module):
    """Reusable classification head for downstream language-understanding tasks."""

    def __init__(self, config, num_labels):
        super().__init__()
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.GELU()
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_size, num_labels)

    def forward(self, sentence_embedding):
        x = self.dropout(sentence_embedding)
        x = self.dense(x)
        x = self.activation(x)
        x = self.LayerNorm(x)
        return self.classifier(x)
