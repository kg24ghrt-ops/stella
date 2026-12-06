"""Stella M1 models built on Hugging Face PreTrainedModel for checkpoint HF compatibility."""

from typing import Optional

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPooling

from ..config import StellaConfig
from .embeddings import StellaEmbeddings
from .encoder import StellaEncoder
from .heads import (
    StellaClassificationHead,
    StellaContrastiveHead,
    StellaMLMHead,
)
from .outputs import (
    StellaClassificationOutput,
    StellaContrastiveOutput,
    StellaMaskedLMOutput,
)


class StellaModel(PreTrainedModel):
    """Base bidirectional Transformer encoder (randomly initialized)."""

    config_class = StellaConfig
    base_model_prefix = "stella"
    _keys_to_ignore_on_load_missing = [r"position_ids"]

    def __init__(self, config: StellaConfig):
        super().__init__(config)
        self.config = config
        self.embeddings = StellaEmbeddings(config)
        self.encoder = StellaEncoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        num_passes: Optional[int] = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        return_dict: bool = True,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids) if input_ids is not None else None

        if position_ids is None and input_ids is not None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand_as(input_ids)

        encoder_output = self.encoder(
            inputs_embeds,
            attention_mask=attention_mask.bool() if attention_mask is not None else None,
            position_ids=position_ids,
            num_passes=num_passes,
        )

        last_hidden_state = encoder_output

        if not return_dict:
            return (last_hidden_state,)

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=last_hidden_state[:, 0],  # CLS token as sentence repr
            hidden_states=None,
            attentions=None,
        )


class StellaForMaskedLM(PreTrainedModel):
    """Stella encoder + MLM head (primary pretraining objective)."""

    config_class = StellaConfig
    base_model_prefix = "stella"

    def __init__(self, config: StellaConfig):
        super().__init__(config)
        self.stella = StellaModel(config)
        self.lm_head = StellaMLMHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.stella.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.stella.set_input_embeddings(value)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        num_passes: Optional[int] = None,
        return_dict: bool = True,
    ):
        outputs = self.stella(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_passes=num_passes,
            return_dict=return_dict,
        )
        hidden_states = outputs.last_hidden_state if return_dict else outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Only compute loss on masked (non -100) positions; padding already -100 by collator.
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return StellaMaskedLMOutput(loss=loss, logits=logits)


class StellaForContrastive(PreTrainedModel):
    """Stella encoder + sentence projection head for contrastive learning."""

    config_class = StellaConfig
    base_model_prefix = "stella"

    def __init__(self, config: StellaConfig):
        super().__init__(config)
        self.stella = StellaModel(config)
        self.contrastive_head = StellaContrastiveHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.stella.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.stella.set_input_embeddings(value)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        input_ids_a: Optional[torch.LongTensor] = None,
        attention_mask_a: Optional[torch.Tensor] = None,
        input_ids_b: Optional[torch.LongTensor] = None,
        attention_mask_b: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,  # positive-pair indicator per row
        temperature: Optional[float] = None,
        num_passes: Optional[int] = None,
        return_dict: bool = True,
    ):
        # Sentence-pair mode: encode both sentences and compute pairwise similarity.
        if input_ids_a is not None and input_ids_b is not None:
            outputs_a = self.stella(
                input_ids=input_ids_a,
                attention_mask=attention_mask_a,
                position_ids=position_ids,
                num_passes=num_passes,
                return_dict=return_dict,
            )
            outputs_b = self.stella(
                input_ids=input_ids_b,
                attention_mask=attention_mask_b,
                position_ids=position_ids,
                num_passes=num_passes,
                return_dict=return_dict,
            )
            pooler_a = outputs_a.pooler_output if return_dict else outputs_a[0][:, 0]
            pooler_b = outputs_b.pooler_output if return_dict else outputs_b[0][:, 0]
            emb_a = self.contrastive_head(pooler_a)
            emb_b = self.contrastive_head(pooler_b)

            loss = None
            logits = None
            if labels is not None:
                temp = self.config.contrastive_temperature if temperature is None else temperature
                logits = emb_a @ emb_b.T / temp
                # labels: for each row i, the index of its positive partner in B.
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits, labels)

            if not return_dict:
                return (loss, emb_a, emb_b, logits) if loss is not None else (emb_a, emb_b)
            return StellaContrastiveOutput(
                loss=loss,
                sentence_embeddings=emb_a,
                logits=logits,
            )

        # Single-sentence mode (batch-in-batch contrastive).
        outputs = self.stella(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_passes=num_passes,
            return_dict=return_dict,
        )
        hidden_states = outputs.last_hidden_state if return_dict else outputs[0]
        pooler = outputs.pooler_output if return_dict else hidden_states[:, 0]
        sentence_embeddings = self.contrastive_head(pooler)

        loss = None
        logits = None
        if labels is not None:
            temp = self.config.contrastive_temperature if temperature is None else temperature
            logits = sentence_embeddings @ sentence_embeddings.T / temp
            # labels: for each row i, the index of its positive partner.
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)

        if not return_dict:
            return (loss, sentence_embeddings, logits) if loss is not None else (sentence_embeddings,)

        return StellaContrastiveOutput(loss=loss, sentence_embeddings=sentence_embeddings, logits=logits)


class StellaForSequenceClassification(PreTrainedModel):
    """Reusable classification head for downstream single-sentence tasks."""

    config_class = StellaConfig
    base_model_prefix = "stella"

    def __init__(self, config: StellaConfig, num_labels: int = 2):
        super().__init__(config)
        self.num_labels = num_labels
        self.stella = StellaModel(config)
        self.classifier = StellaClassificationHead(config, num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return self.stella.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.stella.set_input_embeddings(value)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        num_passes: Optional[int] = None,
        return_dict: bool = True,
    ):
        outputs = self.stella(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_passes=num_passes,
            return_dict=return_dict,
        )
        pooler = outputs.pooler_output if return_dict else hidden_states_pooler(outputs)
        logits = self.classifier(pooler)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return StellaClassificationOutput(loss=loss, logits=logits, sentence_embedding=pooler)


class StellaForSentencePairClassification(PreTrainedModel):
    """Modular interface for sentence-pair learning (no hardcoded labeling).

    Encodes each sentence separately and combines the two sentence vectors
    (u, v, |u-v|, u*v) before classification. Labeling scheme is caller-defined.
    """

    config_class = StellaConfig
    base_model_prefix = "stella"

    def __init__(self, config: StellaConfig, num_labels: int = 2):
        super().__init__(config)
        self.num_labels = num_labels
        self.stella = StellaModel(config)
        self.pair_projection = nn.Linear(4 * config.hidden_size, config.hidden_size)
        self.classifier = StellaClassificationHead(config, num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return self.stella.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.stella.set_input_embeddings(value)

    def _encode(self, input_ids, attention_mask, position_ids, num_passes, return_dict):
        outputs = self.stella(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_passes=num_passes,
            return_dict=return_dict,
        )
        return outputs.pooler_output if return_dict else hidden_states_pooler(outputs)

    def forward(
        self,
        input_ids_a: Optional[torch.LongTensor] = None,
        attention_mask_a: Optional[torch.Tensor] = None,
        input_ids_b: Optional[torch.LongTensor] = None,
        attention_mask_b: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        num_passes: Optional[int] = None,
        return_dict: bool = True,
    ):
        emb_a = self._encode(input_ids_a, attention_mask_a, None, num_passes, return_dict)
        emb_b = self._encode(input_ids_b, attention_mask_b, None, num_passes, return_dict)

        combined = torch.cat([emb_a, emb_b, torch.abs(emb_a - emb_b), emb_a * emb_b], dim=-1)
        combined = self.pair_projection(combined)
        logits = self.classifier(combined)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return StellaClassificationOutput(loss=loss, logits=logits, sentence_embedding=emb_a)


def hidden_states_pooler(outputs):
    return outputs[0][:, 0]
