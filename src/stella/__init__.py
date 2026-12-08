"""Stella — English language understanding models.

Includes Stella M1 (bidirectional encoder) and the Stella Mobile English
Assistant causal decoder (StellaCausalLM).
"""

from .config import StellaConfig
from .model import (
    StellaCausalLM,
    StellaCausalLMConfig,
    StellaForContrastive,
    StellaForMaskedLM,
    StellaForSentencePairClassification,
    StellaForSequenceClassification,
    StellaModel,
)

__version__ = "0.1.0"

__all__ = [
    "StellaConfig",
    "StellaCausalLM",
    "StellaCausalLMConfig",
    "StellaForContrastive",
    "StellaForMaskedLM",
    "StellaForSequenceClassification",
    "StellaForSentencePairClassification",
    "StellaModel",
]
