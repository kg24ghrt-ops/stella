"""Stella M1 inference API.

Stateless, CPU-friendly inference: token embeddings, sentence embeddings,
masked language modeling, similarity, and classification. No global mutable
model state; each API instance holds its own model and tokenizer.
"""

from __future__ import annotations

from typing import List, Optional, Union

import torch

from ..config import StellaConfig
from ..tokenizer import StellaTokenizer
from ..model.model import (
    StellaForContrastive,
    StellaForMaskedLM,
    StellaForSequenceClassification,
)


class StellaInferenceAPI:
    """High-level inference interface for Stella M1.

    All methods run on CPU. Model components are independently testable and
    the API holds no global mutable state.
    """

    def __init__(self, model, tokenizer: Optional[StellaTokenizer] = None, num_passes: int = 3):
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.num_passes = num_passes
        self.device = torch.device("cpu")

    @classmethod
    def from_pretrained(cls, model_path: str, tokenizer_path: Optional[str] = None, num_passes: int = 3):
        from ..model.model import StellaForMaskedLM

        model = StellaForMaskedLM.from_pretrained(model_path)
        tokenizer = None
        if tokenizer_path is not None:
            tokenizer = StellaTokenizer.load(tokenizer_path)
        return cls(model=model, tokenizer=tokenizer, num_passes=num_passes)

    def tokenize(self, text: str) -> List[int]:
        if self.tokenizer is None:
            raise ValueError("No tokenizer attached to this API instance.")
        return self.tokenizer.encode(text)

    def token_embeddings(self, input_ids: Union[List[int], torch.Tensor]) -> torch.Tensor:
        """Contextual token embeddings from the encoder."""
        input_ids = self._as_tensor(input_ids)
        with torch.no_grad():
            outputs = self.model.stella(
                input_ids=input_ids,
                num_passes=self.num_passes,
            )
        return outputs.last_hidden_state

    def sentence_embedding(self, input_ids: Union[List[int], torch.Tensor]) -> torch.Tensor:
        """CLS-token sentence representation (projection-head normalized if available)."""
        input_ids = self._as_tensor(input_ids)
        with torch.no_grad():
            outputs = self.model.stella(input_ids=input_ids, num_passes=self.num_passes)
        return outputs.pooler_output

    def similarity(self, input_ids_a, input_ids_b) -> float:
        """Cosine similarity between two sentence embeddings."""
        emb_a = self.sentence_embedding(input_ids_a).squeeze(0)
        emb_b = self.sentence_embedding(input_ids_b).squeeze(0)
        emb_a = torch.nn.functional.normalize(emb_a, p=2, dim=-1)
        emb_b = torch.nn.functional.normalize(emb_b, p=2, dim=-1)
        return float(torch.dot(emb_a, emb_b))

    def masked_language_modeling(self, input_ids, mask_positions: Optional[List[int]] = None):
        """Predict tokens at masked positions (or all masked positions in input)."""
        input_ids = self._as_tensor(input_ids)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        with torch.no_grad():
            if isinstance(self.model, StellaForMaskedLM):
                outputs = self.model(input_ids=input_ids, num_passes=self.num_passes)
            else:
                raise ValueError("MLM requires a StellaForMaskedLM model.")
        logits = outputs.logits
        if mask_positions is not None:
            logits = logits[:, mask_positions, :]
        return logits

    def classify(self, input_ids) -> torch.Tensor:
        """Run classification head (requires StellaForSequenceClassification)."""
        input_ids = self._as_tensor(input_ids)
        if not isinstance(self.model, StellaForSequenceClassification):
            raise ValueError("Classification requires a StellaForSequenceClassification model.")
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, num_passes=self.num_passes)
        return outputs.logits

    def _as_tensor(self, x) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        return torch.tensor(x, dtype=torch.long, device=self.device)
