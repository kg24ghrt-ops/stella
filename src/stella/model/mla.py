"""Multi-head Latent Attention (MLA).

Compresses keys and values into a low-rank latent vector ``c_kv`` that is
cached instead of full K/V, dramatically reducing KV-cache memory for mobile
long-context inference. Queries may also be compressed via a low-rank
projection. Causal masking is applied; the latent representation naturally
respects causality since each position's ``c_kv`` depends only on itself.

Cache contract:
    ``past_key_value`` is ``None`` or a tensor of shape
    ``(batch, kv_lora_rank, prev_seq)`` holding the latent sequence for all
    previously processed positions. ``present`` (returned when ``use_cache``)
    is the latent sequence for the current input block,
    ``(batch, kv_lora_rank, seq_len)``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_utils import make_causal_mask
from .rmsnorm import QKNorm
from .rope import RotaryEmbedding


class MultiheadLatentAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_query_heads
        self.head_dim = config.head_dim
        self.qk_head_dim = getattr(config, "qk_head_dim", config.head_dim)
        self.v_head_dim = getattr(config, "v_head_dim", config.head_dim)
        self.kv_lora_rank = getattr(config, "kv_lora_rank", 64)
        self.q_lora_rank = getattr(config, "q_lora_rank", None)
        self.all_head_size = self.num_heads * self.v_head_dim
        self.q_all_head_size = self.num_heads * self.qk_head_dim
        self.eps = 1e-6

        # Query projection (optionally compressed via low-rank).
        if self.q_lora_rank is not None and self.q_lora_rank < self.hidden_size:
            self.q_down = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_up = nn.Linear(self.q_lora_rank, self.q_all_head_size, bias=False)
        else:
            self.q_down = None
            self.q_up = nn.Linear(self.hidden_size, self.q_all_head_size, bias=False)

        # Key/value share a single low-rank latent compression.
        self.kv_down = nn.Linear(self.hidden_size, self.kv_lora_rank, bias=False)
        self.k_up = nn.Linear(self.kv_lora_rank, self.q_all_head_size, bias=False)
        self.v_up = nn.Linear(self.kv_lora_rank, self.all_head_size, bias=False)

        self.qk_norm = QKNorm(self.qk_head_dim, eps=config.norm_eps)
        self.o_proj = nn.Linear(self.all_head_size, self.hidden_size, bias=False)
        self.o_proj._is_output_proj = True

        self.rotary = RotaryEmbedding(
            self.qk_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_base,
            partial_rotary_frac=config.partial_rotary_frac,
        )

    def _project_q(self, hidden_states):
        if self.q_down is not None:
            q = self.q_up(self.q_down(hidden_states))
        else:
            q = self.q_up(hidden_states)
        return q

    def _project_kv(self, c_kv):
        """Project latent sequence (batch, seq, rank) -> (k, v)."""
        k = self.k_up(c_kv)
        v = self.v_up(c_kv)
        return k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_key_value: torch.Tensor = None,
        use_cache: bool = False,
    ):
        """Args:
        hidden_states: (batch, seq_len, hidden_size)
        attention_mask: (batch, seq_len) bool, True = valid token
        position_ids: (batch, seq_len) absolute positions for RoPE
        past_key_value: cached latent (batch, kv_lora_rank, prev_seq) or None
        use_cache: whether to return the updated latent cache
        Returns:
            output: (batch, seq_len, hidden_size)
            c_kv: (batch, kv_lora_rank, seq_len) latent cache for current block
        """
        batch, seq_len, _ = hidden_states.shape

        # Offset positions by the cached prefix length.
        prefix_len = past_key_value.shape[-1] if past_key_value is not None else 0
        if position_ids is None:
            # No caller-provided positions: compute absolute positions from
            # the prefix length (avoids double counting when a cache exists).
            position_ids = (
                torch.arange(prefix_len, prefix_len + seq_len, device=hidden_states.device)
                .unsqueeze(0)
                .expand(batch, -1)
            )
        elif past_key_value is not None and prefix_len > 0:
            # Caller gave positions for the current block only; shift them by
            # the cached prefix length to get absolute positions.
            position_ids = position_ids + prefix_len

        # Query.
        q = self._project_q(hidden_states)
        q = q.view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)

        # Key/value latent compression for the current block.
        c_kv = self.kv_down(hidden_states)  # (batch, seq_len, kv_lora_rank)
        k, v = self._project_kv(c_kv)
        k = k.view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.v_head_dim).transpose(1, 2)

        # Prepend cached prefix positions (projected from their latents).
        if past_key_value is not None and prefix_len > 0:
            past_k, past_v = self._project_kv(past_key_value.transpose(1, 2).contiguous())
            past_k = past_k.view(batch, prefix_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
            past_v = past_v.view(batch, prefix_len, self.num_heads, self.v_head_dim).transpose(1, 2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        q, k = self.rotary(q, k, position_ids)

        # QK-Norm on the query/key (per-head qk_head_dim).
        q = self.qk_norm.q_norm(q)
        k = self.qk_norm.k_norm(k)

        full_seq = k.shape[2]
        kv_attention_mask = None
        if past_key_value is not None and prefix_len > 0:
            # Extend the current attention mask to cover the cached prefix
            # (all cached positions are valid).
            prefix_mask = torch.ones(batch, prefix_len, device=hidden_states.device, dtype=torch.bool)
            if attention_mask is not None:
                kv_attention_mask = torch.cat([prefix_mask, attention_mask.bool()], dim=1)
            else:
                kv_attention_mask = prefix_mask
        elif attention_mask is not None:
            kv_attention_mask = attention_mask.bool()

        attn_mask = make_causal_mask(
            q_len=seq_len,
            kv_len=full_seq,
            attention_mask=kv_attention_mask,
            device=q.device,
            prefix_len=prefix_len,
        )

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.all_head_size)
        output = self.o_proj(output)

        # Cache the latent sequence for the full history (prefix + current).
        c_kv_current = c_kv.transpose(1, 2).contiguous()  # (batch, rank, seq_len)
        if use_cache:
            if past_key_value is not None and past_key_value.shape[-1] > 0:
                present = torch.cat([past_key_value, c_kv_current], dim=-1)
            else:
                present = c_kv_current
        else:
            present = None

        return output, present
