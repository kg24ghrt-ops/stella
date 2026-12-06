"""Token embeddings and Rotary Position Embeddings (RoPE)."""

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings applied to query and key tensors.

    RoPE is parameter-free; it rotates pairs of dimensions based on absolute
    position. The same rotation is applied at every attention execution, so
    recurrent passes naturally reuse consistent positional information.
    """

    def __init__(self, dim, max_position_embeddings=1024, base=10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q, k, position_ids=None):
        """Apply RoPE to q and k.

        Args:
            q: (batch, heads, seq_len, head_dim)
            k: (batch, heads, seq_len, head_dim)
            position_ids: (batch, seq_len) optional absolute positions.
        Returns:
            (q_rot, k_rot) with same shapes as inputs.
        """
        batch, heads, seq_len, head_dim = q.shape
        if seq_len > self.cos_cached.shape[2]:
            self._set_cos_sin_cache(seq_len)

        if position_ids is None:
            cos = self.cos_cached[:, :, :seq_len, :]      # (1, 1, seq_len, dim)
            sin = self.sin_cached[:, :, :seq_len, :]
        else:
            # position_ids: (batch, seq_len); gather per-position cos/sin.
            # cos_cached: (1, 1, max_seq, dim) -> (batch, seq_len, dim)
            cos = self.cos_cached[0, 0, position_ids, :].unsqueeze(1)  # (batch, 1, seq_len, dim)
            sin = self.sin_cached[0, 0, position_ids, :].unsqueeze(1)

        return self._apply_rope(q, cos, sin), self._apply_rope(k, cos, sin)

    @staticmethod
    def _apply_rope(x, cos, sin):
        # x: (batch, heads, seq, head_dim); head_dim even
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        rot = torch.cat((-x2, x1), dim=-1)
        return x * cos + rot * sin


class StellaEmbeddings(nn.Module):
    """Token embeddings (no positional embeddings; RoPE handles position)."""

    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.classifier_dropout)

    def forward(self, input_ids):
        inputs_embeds = self.token_embedding(input_ids)
        embeddings = self.LayerNorm(inputs_embeds)
        return self.dropout(embeddings)
