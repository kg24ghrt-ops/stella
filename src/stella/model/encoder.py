"""Stella M1 Transformer encoder with recurrent depth."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import StellaAttention


class GeGLU(nn.Module):
    """Gated GELU linear unit.

    Projects hidden -> 2 * intermediate, splits into gate/value, applies GELU
    to the gate, multiplies by value, then projects back to hidden.
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.w1 = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=True)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, hidden_states):
        x = self.w1(hidden_states)
        gate, value = x.chunk(2, dim=-1)
        return self.w2(F.gelu(gate) * value)


class StellaLayer(nn.Module):
    """A single Pre-LayerNorm Transformer layer: attention -> FFN."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention = StellaAttention(config, layer_idx)
        self.ffn = GeGLU(config)
        self.ln_attn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ln_ffn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.classifier_dropout)

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        # Pre-LN attention block with residual.
        attn_input = self.ln_attn(hidden_states)
        attn_output = self.attention(attn_input, attention_mask=attention_mask, position_ids=position_ids)
        hidden_states = hidden_states + self.dropout(attn_output)

        # Pre-LN FFN block with residual.
        ffn_input = self.ln_ffn(hidden_states)
        ffn_output = self.ffn(ffn_input)
        hidden_states = hidden_states + self.dropout(ffn_output)
        return hidden_states


class StellaRecurrentBlock(nn.Module):
    """Recurrent block: Layers 2-5 whose weights are shared across passes.

    Conceptually: [Layer 2 -> Layer 3 -> Layer 4 -> Layer 5] x num_passes.
    Each layer keeps its own parameters; the same module instances are invoked
    once per pass so the computation graph stays connected through all passes.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        # One module instance per logical layer (2..5); shared across passes.
        self.layers = nn.ModuleList(
            [StellaLayer(config, layer_idx) for layer_idx in range(1, config.num_hidden_layers - 1)]
        )
        self.num_layers = len(self.layers)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, num_passes=None):
        """Run the block `num_passes` times, reusing the same layer weights."""
        passes = self.config.num_recurrent_passes if num_passes is None else num_passes
        for _ in range(passes):
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
        return hidden_states

    def extra_repr(self):
        return f"num_layers={self.num_layers}, passes={self.config.num_recurrent_passes}"


class StellaEncoder(nn.Module):
    """Bidirectional Transformer encoder.

    Input -> Layer 1 -> [Layers 2-5] x N -> Layer 6 -> Output.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer1 = StellaLayer(config, layer_idx=0)
        self.recurrent_block = StellaRecurrentBlock(config)
        self.layer6 = StellaLayer(config, layer_idx=config.num_hidden_layers - 1)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, num_passes=None):
        hidden_states = self.layer1(hidden_states, attention_mask=attention_mask, position_ids=position_ids)
        hidden_states = self.recurrent_block(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_passes=num_passes,
        )
        hidden_states = self.layer6(hidden_states, attention_mask=attention_mask, position_ids=position_ids)
        return hidden_states
