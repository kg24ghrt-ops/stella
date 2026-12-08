"""Rotary Position Embedding (RoPE) utilities.

Supports full RoPE, partial RoPE (rotate only a fraction of dimensions), and
NoPE (no positional encoding). RoPE is parameter-free and rotates pairs of
dimensions based on absolute position. Causal masking is applied separately by
the attention layer.
"""

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple:
    """Apply RoPE to query and key tensors.

    Args:
        q: (batch, heads, seq_len, head_dim)
        k: (batch, heads, seq_len, head_dim)
        cos: (batch, 1, seq_len, head_dim) or broadcastable
        sin: (batch, 1, seq_len, head_dim) or broadcastable
    Returns:
        (q_rot, k_rot) with same shapes as inputs.
    """
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings with optional partial rotation.

    When ``partial_rotary_frac`` < 1.0, only the first
    ``head_dim * partial_rotary_frac`` dimensions are rotated; the rest are
    left untouched (NoPE-like behavior for those dims).
    """

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 4096,
        base: float = 10000.0,
        partial_rotary_frac: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.partial_rotary_frac = partial_rotary_frac

        rotary_dim = int(dim * partial_rotary_frac)
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=True)
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=True)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=True)

    def forward(self, q: torch.Tensor, k: torch.Tensor, position_ids=None):
        """Apply RoPE to q and k.

        Args:
            q: (batch, heads, seq_len, head_dim)
            k: (batch, heads, seq_len, head_dim)
            position_ids: (batch, seq_len) optional absolute positions.
        Returns:
            (q_rot, k_rot) same shapes as inputs.
        """
        batch, heads, seq_len, head_dim = q.shape
        rotary_dim = int(head_dim * self.partial_rotary_frac)

        if seq_len > self.cos_cached.shape[2]:
            self._set_cos_sin_cache(seq_len)

        if position_ids is None:
            cos = self.cos_cached[:, :, :seq_len, :]
            sin = self.sin_cached[:, :, :seq_len, :]
        else:
            cos = self.cos_cached[0, 0, position_ids, :].unsqueeze(1)
            sin = self.sin_cached[0, 0, position_ids, :].unsqueeze(1)

        # Only the first rotary_dim dims get rotated; the remainder pass
        # through unchanged (NoPE for those dims).
        if rotary_dim < head_dim:
            q_rot = q.clone()
            k_rot = k.clone()
            q_rot[..., :rotary_dim], k_rot[..., :rotary_dim] = apply_rope(
                q[..., :rotary_dim], k[..., :rotary_dim], cos[..., :rotary_dim], sin[..., :rotary_dim]
            )
        else:
            q_rot, k_rot = apply_rope(q, k, cos, sin)

        return q_rot, k_rot
