"""Output dataclasses for Stella M1 models."""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class StellaEncoderOutput:
    last_hidden_state: torch.FloatTensor  # (batch, seq, hidden)
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


@dataclass
class StellaMaskedLMOutput:
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None  # (batch, seq, vocab)
    hidden_states: Optional[tuple] = None


@dataclass
class StellaContrastiveOutput:
    loss: Optional[torch.FloatTensor] = None
    sentence_embeddings: torch.FloatTensor = None  # (batch, proj_dim)
    logits: Optional[torch.FloatTensor] = None


@dataclass
class StellaClassificationOutput:
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None  # (batch, num_labels)
    hidden_states: Optional[tuple] = None
    sentence_embedding: Optional[torch.FloatTensor] = None
