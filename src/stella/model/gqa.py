"""Grouped-Query Attention (GQA) fallback.

Fewer key/value heads than query heads (e.g. 8 query -> 2 KV), reducing KV-cache
size versus MHA while retaining most of the quality. Falls back to MHA when
``num_kv_heads == num_query_heads``.

Cache contract:
    ``past_key_value`` is ``None`` or a tuple ``(k_cache, v_cache)`` where each
    is ``(batch, num_kv_heads, prev_seq, head_dim)`` holding the *un-expanded*
    KV heads for previously processed positions. ``present`` (when ``use_cache``)
    is the same tuple for the current block.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_utils import make_causal_mask, to_bool_mask
from .rmsnorm import QKNorm
from .rope import RotaryEmbedding


class GroupedQueryAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_query_heads
        self.num_kv_heads = getattr(config, "num_kv_heads", 1)
        self.head_dim = config.head_dim
        self.qk_head_dim = getattr(config, "qk_head_dim", config.head_dim)
        self.v_head_dim = getattr(config, "v_head_dim", config.head_dim)
        self.eps = 1e-6

        assert self.num_heads % self.num_kv_heads == 0, "num_query_heads must be divisible by num_kv_heads"
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.qk_head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)
        self.o_proj._is_output_proj = True

        self.qk_norm = QKNorm(self.qk_head_dim, eps=config.norm_eps)
        self.rotary = RotaryEmbedding(
            self.qk_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_base,
            partial_rotary_frac=config.partial_rotary_frac,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_key_value=None,
        use_cache: bool = False,
    ):
        """Args:
        hidden_states: (batch, seq_len, hidden_size)
        attention_mask: (batch, seq_len) bool, True = valid token
        position_ids: (batch, seq_len) positions for the current block only.
            When a cache is present, the module adds the prefix offset
            internally and builds full-sequence positions for k.
        past_key_value: tuple (k_cache, v_cache) each
            (batch, num_kv_heads, prev_seq, head_dim) holding RAW projected
            keys/values (before RoPE / QK-norm) or None.
        use_cache: whether to return updated cache
        Returns:
            output: (batch, seq_len, hidden_size)
            present: (k_cache, v_cache) or None — RAW projected keys/values
                for the full history (before RoPE / QK-norm).
        """
        batch, seq_len, _ = hidden_states.shape

        prefix_len = 0
        if past_key_value is not None:
            prefix_len = past_key_value[0].shape[2]
        full_seq_len = prefix_len + seq_len

        # Build absolute positions for the full key sequence.
        if position_ids is None:
            position_ids_full = torch.arange(full_seq_len, device=hidden_states.device).unsqueeze(0).expand(batch, -1)
        elif past_key_value is not None and prefix_len > 0:
            # position_ids covers the current block only; prepend prefix
            # positions (0 .. prefix_len-1) for the cached keys.
            prefix_positions = torch.arange(prefix_len, device=position_ids.device).unsqueeze(0).expand(batch, -1)
            position_ids_full = torch.cat([prefix_positions, position_ids], dim=1)
        else:
            position_ids_full = position_ids

        # Project RAW q, k, v for the current block (before RoPE / norm).
        q = self.q_proj(hidden_states).view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.qk_head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.v_head_dim).transpose(1, 2)

        # Prepend cached RAW keys/values (before RoPE / norm).
        if past_key_value is not None and prefix_len > 0:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Save RAW keys/values for the cache (before RoPE / norm).
        k_cache_full, v_cache_full = k, v

        # Apply RoPE: q gets current-block positions, k gets full-sequence
        # positions (cached prefix positions are 0 .. prefix_len-1).
        q_pos = position_ids_full[:, prefix_len:] if past_key_value is not None else position_ids_full
        q, k = self.rotary(q, k, q_position_ids=q_pos, k_position_ids=position_ids_full)

        q = self.qk_norm.q_norm(q)
        k = self.qk_norm.k_norm(k)

        # Expand KV heads to match query heads at attention time (no copy).
        k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
        v = v.repeat_interleave(self.num_queries_per_kv, dim=1)

        full_seq = k.shape[2]
        # Build a key/value mask covering the full sequence (prefix + current).
        if past_key_value is not None and prefix_len > 0:
            prefix_mask = torch.ones(batch, prefix_len, device=hidden_states.device, dtype=torch.bool)
            if attention_mask is not None:
                kv_attention_mask = torch.cat([prefix_mask, to_bool_mask(attention_mask)], dim=1)
            else:
                kv_attention_mask = torch.ones(batch, full_seq, device=hidden_states.device, dtype=torch.bool)
        else:
            kv_attention_mask = to_bool_mask(attention_mask)

        attn_mask = make_causal_mask(
            q_len=seq_len,
            kv_len=full_seq,
            attention_mask=kv_attention_mask,
            device=q.device,
            prefix_len=prefix_len,
        )

        output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.num_heads * self.v_head_dim)
        output = self.o_proj(output)

        # Cache RAW projected KV heads for the full history.
        if use_cache:
            present = (k_cache_full, v_cache_full)
        else:
            present = None

        return output, present
