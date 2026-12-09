"""Stella Mobile English Assistant causal decoder (StellaCausalLM).

A compact, English-only autoregressive language model designed for mobile
deployment and single-T4 training. Hybrid attention stack: mostly Gated
DeltaNet layers (fixed-size state, no KV-cache growth) interleaved with a
minority of compressed full-attention layers (MLA or GQA).

Uses Pre-RMSNorm, QK-Norm, partial RoPE / NoPE, SwiGLU FFN, tied embeddings,
and no linear biases.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from .attention_utils import make_causal_mask, to_bool_mask
from .causal_config import StellaCausalLMConfig
from .deltanet import GatedDeltaNet
from .gqa import GroupedQueryAttention
from .mla import MultiheadLatentAttention
from .rmsnorm import RMSNorm
from .swiglu import SwiGLU


class StellaCausalDecoderLayer(nn.Module):
    """Single decoder layer: Pre-RMSNorm -> attention -> Pre-RMSNorm -> SwiGLU."""

    def __init__(self, config: StellaCausalLMConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.norm_eps)

        self.is_full_attn = (layer_idx + 1) % config.full_attn_every == 0
        if self.is_full_attn:
            if config.attn_type == "mla":
                self.attn = MultiheadLatentAttention(config, layer_idx)
            else:
                self.attn = GroupedQueryAttention(config, layer_idx)
        else:
            self.attn = GatedDeltaNet(config, layer_idx)

        self.mlp = SwiGLU(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_key_value=None,
        use_cache: bool = False,
    ):
        # Pre-RMSNorm attention block with residual.
        attn_input = self.input_layernorm(hidden_states)
        attn_output, present = self.attn(
            attn_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = hidden_states + attn_output

        # Pre-RMSNorm FFN block with residual.
        ffn_input = self.post_attention_layernorm(hidden_states)
        ffn_output = self.mlp(ffn_input)
        hidden_states = hidden_states + ffn_output

        return hidden_states, present


class StellaCausalLM(PreTrainedModel):
    """Stella Mobile English Assistant causal language model."""

    config_class = StellaCausalLMConfig
    base_model_prefix = "model"
    _keys_to_ignore_on_load_missing = [r"lm_head.weight"]

    def __init__(self, config: StellaCausalLMConfig):
        super().__init__(config)
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList(
            [StellaCausalDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)

        # LM head tied to the embedding table.
        if config.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _tie_weights(self):
        # Tied: logits computed as hidden @ embed_tokens.weight^T in forward.
        # lm_head stays None when tying, so there is nothing to copy.
        pass

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if getattr(module, "_is_output_proj", False):
                # Scale residual/output projections for stable deep training.
                module.weight.data.normal_(mean=0.0, std=std / math.sqrt(2 * self.config.num_hidden_layers))
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, RMSNorm):
            module.weight.data.fill_(1.0)

    def _build_causal_mask(self, q_len, kv_len, attention_mask, device, prefix_len=0):
        return make_causal_mask(
            q_len=q_len,
            kv_len=kv_len,
            attention_mask=attention_mask,
            device=device,
            prefix_len=prefix_len,
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.FloatTensor = None,
        labels: torch.LongTensor = None,
        past_key_values=None,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        batch, seq_len = inputs_embeds.shape[:2]

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0).expand(batch, -1)

        hidden_states = inputs_embeds

        attention_mask = to_bool_mask(attention_mask)

        # Gradient checkpointing + use_cache is incompatible (checkpointing
        # re-runs the forward; return no cache while training with it).
        if self.gradient_checkpointing and self.training:
            use_cache = False

        presents = ()
        for layer_idx, layer in enumerate(self.layers):
            layer_past = past_key_values[layer_idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                hidden_states, present = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    layer_past,
                    use_cache,
                    use_reentrant=False,
                )
            else:
                hidden_states, present = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=layer_past,
                    use_cache=use_cache,
                )
            presents = presents + (present,)

        hidden_states = self.norm(hidden_states)

        # Logits via tied embedding (or separate head).
        if self.config.tie_embeddings:
            logits = F.linear(hidden_states, self.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Next-token prediction: shift labels left by one.
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.padding_idx)
            loss = loss_fct(shift_logits.view(-1, self.vocab_size), shift_labels.view(-1))

        if not return_dict:
            outputs = (logits,)
            if use_cache:
                outputs = outputs + (presents,)
            return (loss,) + outputs if loss is not None else outputs

        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": presents if use_cache else None,
        }
