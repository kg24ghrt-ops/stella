"""Hybrid local / global attention using PyTorch native scaled dot-product attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import RotaryEmbedding


class StellaAttention(nn.Module):
    """Multi-head self-attention with optional local (windowed) masking.

    Uses F.scaled_dot_product_attention (native SDPA) so no attention internals
    are reimplemented. Local attention restricts each token to a bidirectional
    window around its position; global attention attends to the full sequence.
    RoPE is applied at every attention execution.
    """

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx  # 0-indexed logical layer
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.all_head_size = self.num_heads * self.head_dim
        self.local_window = config.local_attention_window

        self.qkv_proj = nn.Linear(config.hidden_size, 3 * self.all_head_size, bias=True)
        self.out_proj = nn.Linear(self.all_head_size, config.hidden_size, bias=True)
        self.dropout = nn.Dropout(config.classifier_dropout)

        self.is_global = (layer_idx + 1) in config.global_attention_layers

        # RoPE applied to query and key at every attention execution.
        self.rotary = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
        )

    def _make_local_mask(self, seq_len, device):
        """Bidirectional local attention mask: True = allowed.

        Token i attends to j when |i - j| <= local_window.
        """
        idx = torch.arange(seq_len, device=device)
        dist = idx.unsqueeze(0) - idx.unsqueeze(1)
        return dist.abs() <= self.local_window  # (seq_len, seq_len)

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        """Args:
        hidden_states: (batch, seq_len, hidden_size)
        attention_mask: (batch, seq_len) bool, True = valid token (padding excluded)
        position_ids: (batch, seq_len) absolute positions for RoPE
        Returns:
            attn_output: (batch, seq_len, hidden_size)
        """
        batch, seq_len, _ = hidden_states.shape

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k, position_ids)

        attn_mask = None
        if not self.is_global:
            local_mask = self._make_local_mask(seq_len, hidden_states.device)  # (s, s)
            if attention_mask is not None:
                pad_mask = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)  # (b, s, s)
                local_mask = local_mask.unsqueeze(0) & pad_mask  # (b, s, s)
            attn_mask = local_mask.unsqueeze(1)  # (b, 1, s, s) -> broadcast over heads
        elif attention_mask is not None:
            pad_mask = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)  # (b, s, s)
            attn_mask = pad_mask.unsqueeze(1)  # (b, 1, s, s) -> broadcast over heads

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.all_head_size)
        return self.out_proj(output)
