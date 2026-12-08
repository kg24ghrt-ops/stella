"""Stella M1 model package."""

from transformers import AutoConfig, AutoModelForCausalLM

from .causal_config import StellaCausalLMConfig
from .causal_model import StellaCausalLM
from .model import (
    StellaForContrastive,
    StellaForMaskedLM,
    StellaForSentencePairClassification,
    StellaForSequenceClassification,
    StellaModel,
)

# Register the causal decoder with Hugging Face Auto classes so that
# AutoModelForCausalLM.from_pretrained / AutoConfig.from_pretrained resolve
# model_type="stella_causal".
AutoConfig.register("stella_causal", StellaCausalLMConfig)
AutoModelForCausalLM.register(StellaCausalLMConfig, StellaCausalLM)

__all__ = [
    "StellaModel",
    "StellaForMaskedLM",
    "StellaForContrastive",
    "StellaForSequenceClassification",
    "StellaForSentencePairClassification",
    "StellaCausalLM",
    "StellaCausalLMConfig",
]
