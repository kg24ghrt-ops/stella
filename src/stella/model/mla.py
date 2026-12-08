"""Multi-head Latent Attention (MLA).

Compresses keys and values into a low-rank latent vector ``c_kv`` that is
cached instead of full K/V, dramatically reducing KV-cache memory for mobile
long-context inference. Queries may also be compressed via a low-rank
projection. Causal masking is applied; the latent representation naturally
respects causality since each position's ``c_kv`` depends only on itself.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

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
        k = self.k_up(c_kv)
        v = self.v_up(c_kv)
        return k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_c_kv: torch.Tensor = None,
        use_cache: bool = False,
    ):
        """Args:
        hidden_states: (batch, seq_len, hidden_size)
        attention_mask: (batch, seq_len) bool, True = valid token
        position_ids: (batch, seq_len) absolute positions for RoPE
        past_c_kv: cached latent (batch, kv_lora_rank, prev_seq) for streaming
        use_cache: whether to return the updated latent cache
        Returns:
            output: (batch, seq_len, hidden_size)
            c_kv: (batch, kv_lora_rank, seq_len) latent cache (last position)
        """
        batch, seq_len, _ = hidden_states.shape

        # Query.
        q = self._project_q(hidden_states)
        q = q.view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)

        # Key/value latent compression.
        c_kv = self.kv_down(hidden_states)  # (batch, seq_len, kv_lora_rank)
        k, v = self._project_kv(c_kv)
        k = k.view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.v_head_dim).transpose(1, 2)

        # Optional prefix cache: prepend cached latent positions.
        if past_c_kv is not None:
            # past_c_kv: (batch, kv_lora_rank, prev_seq) -> project to k/v
            past_k, past_v = self._project_kv(past_c_kv.transpose(1, 2).contiguous())
            past_k = past_k.view(batch, -1, self.num_heads, self.qk_head_dim).transpose(1, 2)
            past_v = past_v.view(batch, -1, self.num_heads, self.v_head_dim).transpose(1, 2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
            if position_ids is not None:
                # Shift position ids for the cached prefix.
                prefix_len = past_c_kv.shape[-1]
                full_pos = torch.cat(
                    [
                        torch.arange(prefix_len, device=position_ids.device).unsqueeze(0).expand(batch, -1),
                        position_ids + prefix_len,
                    ],
                    dim=1,
                )
                position_ids = full_pos

        q, k = self.rotary(q, k, position_ids)

        # QK-Norm on the query/key (per-head qk_head_dim).
        q = self.qk_norm.q_norm(q)
        k = self.qk_norm.k_norm(k)

        # Causal attention mask: token i attends only to j <= i.
        full_seq = k.shape[2]
        causal_mask = torch.tril(torch.ones(full_seq, full_seq, device=q.device)).bool()
        if attention_mask is not None:
            # Extend attention mask to cover cached prefix (all valid).
            if past_c_kv is not None:
                prefix_len = past_c_kv.shape[-1]
                prefix_mask = torch.ones(batch, prefix_len, device=q.device, dtype=attention_mask.dtype)
                attention_mask = torch.cat([prefix_mask.bool(), attention_mask], dim=1)
            pad_mask = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)  # (b, s, s)
            causal_mask = causal_mask.unsqueeze(0) & pad_mask  # (b, s, s)
        attn_mask = causal_mask.unsqueeze(1)  # (b, 1, s, s)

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

        # Cache the latent for the final position (for streaming inference).
        final_c_kv = c_kv[:, -1, :].unsqueeze(-1) if use_cache else None  # (batch, kv_lora_rank, 1)

        return output, final_c_kv
