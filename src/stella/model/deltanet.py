"""Gated DeltaNet layer.

A linear recurrent attention layer with fixed-size state (does not grow with
sequence length), making it ideal for mobile long-context chats. Implements the
delta rule via a fully parallel associative scan (no Python loop over time).

Recurrence (per head):
    S_t = beta_t * S_{t-1} + k_t ⊗ v_t          (state matrix, head_dim x head_dim)
    z_t = beta_t * z_{t-1} + k_t                 (normalizer vector, head_dim)
    o_t = (q_t @ S_t) / (q_t @ z_t)

Unrolled and parallelized:
    S_t = exp(cumlog_beta[t]) * cumsum(exp(-cumlog_beta) * (k⊗v))[t]
    z_t = exp(cumlog_beta[t]) * cumsum(exp(-cumlog_beta) * k)[t]
"""

import torch
import torch.nn as nn

from .rope import RotaryEmbedding


class GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_query_heads
        self.head_dim = config.head_dim
        self.all_head_size = self.num_heads * self.head_dim
        self.eps = 1e-6

        self.qkv_proj = nn.Linear(config.hidden_size, 3 * self.all_head_size, bias=False)
        # Per-head decay gate beta_t in (0, 1).
        self.beta_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        # Output gate per head.
        self.gate_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.o_proj = nn.Linear(self.all_head_size, config.hidden_size, bias=False)

        # RoPE applied to q/k (partial rotary per config).
        self.rotary = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_base,
            partial_rotary_frac=config.partial_rotary_frac,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_state: torch.Tensor = None,
    ):
        """Args:
        hidden_states: (batch, seq_len, hidden_size)
        attention_mask: (batch, seq_len) bool, True = valid token
        position_ids: (batch, seq_len) absolute positions for RoPE
        past_state: optional (batch, heads, head_dim, head_dim) recurrent state
        Returns:
            output: (batch, seq_len, hidden_size)
            state: (batch, heads, head_dim, head_dim) final recurrent state
        """
        batch, seq_len, _ = hidden_states.shape

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k, position_ids)

        # Mask out padded positions so they contribute nothing.
        if attention_mask is not None:
            mask = attention_mask.to(q.dtype).unsqueeze(1).unsqueeze(-1)  # (b, 1, s, 1)
            k = k * mask
            v = v * mask

        # Per-head decay gate in (0, 1).
        beta = torch.sigmoid(self.beta_proj(hidden_states))  # (batch, seq, heads)
        beta = beta.transpose(1, 2).unsqueeze(-1)  # (batch, heads, seq, 1)

        # Parallel delta-rule scan.
        log_beta = torch.log(beta + 1e-8)  # (batch, heads, seq, 1)
        cum_log_beta = torch.cumsum(log_beta, dim=2)

        w = torch.exp(-cum_log_beta)  # (batch, heads, seq, 1)
        exp_cum = torch.exp(cum_log_beta)  # (batch, heads, seq, 1)

        # State matrix: S_t = exp(cum[t]) * cumsum(exp(-cum) * (k ⊗ v))[t]
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)  # (b, h, s, d, d)
        w_outer = w.unsqueeze(-1) * outer  # (b, h, s, d, d)
        prefix_w_outer = torch.cumsum(w_outer, dim=2)
        state = exp_cum.unsqueeze(-1) * prefix_w_outer  # (b, h, s, d, d)

        # Output: o_t = q_t @ S_t  -> (batch, heads, seq, head_dim)
        o = torch.einsum("bhsd,bhsed->bhse", q, state)

        # Normalizer: z_t = exp(cum[t]) * cumsum(exp(-cum) * k)[t]
        w_k = w * k  # (b, h, s, d)
        prefix_w_k = torch.cumsum(w_k, dim=2)
        z = exp_cum * prefix_w_k  # (b, h, s, d)

        denom = torch.einsum("bhsd,bhsd->bhs", q, z).unsqueeze(-1) + self.eps  # (b, h, s, 1)
        o = o / denom

        # Merge heads.
        o = o.transpose(1, 2).contiguous().view(batch, seq_len, self.all_head_size)

        # Output gate per head.
        gate = torch.sigmoid(self.gate_proj(hidden_states))  # (batch, seq, heads)
        gate = gate.transpose(1, 2).unsqueeze(-1)  # (batch, heads, seq, 1)
        o = o.view(batch, seq_len, self.num_heads, self.head_dim)
        o = o * gate
        o = o.contiguous().view(batch, seq_len, self.all_head_size)

        output = self.o_proj(o)

        # Final recurrent state for streaming inference.
        final_state = state[:, :, -1, :, :] if seq_len > 0 else None

        return output, final_state
