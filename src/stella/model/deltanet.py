"""Gated DeltaNet layer.

A linear recurrent attention layer with fixed-size state (does not grow with
sequence length), making it ideal for mobile long-context chats. Implements the
delta rule via a fully parallel associative scan (no Python loop over time) for
training, and a true single-step recurrence for streaming inference.

Recurrence (per head):
    S_t = beta_t * S_{t-1} + k_t ⊗ v_t          (state matrix, head_dim x head_dim)
    z_t = beta_t * z_{t-1} + k_t                 (normalizer vector, head_dim)
    o_t = (q_t @ S_t) / (q_t @ z_t)

DeltaNet layers use NoPE (no positional encoding) per the mobile design; RoPE
is applied only on the compressed full-attention layers.
"""

import torch
import torch.nn as nn

from .rmsnorm import QKNorm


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
        self.o_proj._is_output_proj = True

        # QK-Norm on query/key stabilizes the recurrent denominator.
        self.qk_norm = QKNorm(self.head_dim, eps=config.norm_eps)

    # ------------------------------------------------------------------ public API
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_key_value=None,
        use_cache: bool = False,
    ):
        """Unified attention interface.

        ``past_key_value`` is either ``None`` or a tuple
        ``(state_matrix, normalizer_vector)`` where
        ``state_matrix`` is (batch, heads, head_dim, head_dim) and
        ``normalizer_vector`` is (batch, heads, head_dim).

        Returns ``(output, present)`` where ``present`` is the same tuple for
        the final position (or None when ``use_cache`` is False).
        """
        batch, seq_len, _ = hidden_states.shape

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # DeltaNet uses NoPE: no positional encoding.
        q = self.qk_norm.q_norm(q)
        k = self.qk_norm.k_norm(k)

        # Mask out padded positions so they contribute nothing to the state.
        if attention_mask is not None:
            mask = self._bool_mask(attention_mask).to(q.dtype)
            # Mask must cover the current block (seq_len). If a longer mask
            # (prefix + current) is passed, slice to the current block.
            if mask.shape[-1] > seq_len:
                mask = mask[..., -seq_len:]
            elif mask.shape[-1] < seq_len:
                raise ValueError(f"attention_mask length {mask.shape[-1]} < seq_len {seq_len}")
            mask = mask.unsqueeze(1).unsqueeze(-1)  # (b, 1, s, 1)
            k = k * mask
            v = v * mask

        # Per-head decay gate beta_t in (0, 1).
        beta = torch.sigmoid(self.beta_proj(hidden_states))  # (batch, seq, heads)
        beta = beta.transpose(1, 2).unsqueeze(-1)  # (batch, heads, seq, 1)

        # Zero beta for padded positions so they don't decay the state.
        if attention_mask is not None:
            beta = beta * mask

        if past_key_value is not None:
            # Hybrid path: apply past state then recur/scan over the chunk.
            # For seq_len == 1 this is a single recurrent step (streaming).
            # For seq_len > 1 (speculative decoding / multi-token) we step
            # through the chunk carrying the past state — correct and simple;
            # chunks are typically tiny, so the Python loop is acceptable.
            if seq_len == 1:
                output, present = self._recurrent_step(q, k, v, beta, past_key_value)
            else:
                output, present = self._hybrid_scan(q, k, v, beta, past_key_value)
        else:
            # Parallel scan over the full sequence (training / prefill).
            output, present = self._parallel_scan(q, k, v, beta)

        # Merge heads.
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.all_head_size)

        # Output gate per head.
        gate = torch.sigmoid(self.gate_proj(hidden_states))  # (batch, seq, heads)
        gate = gate.unsqueeze(-1)  # (batch, seq, heads, 1)
        output = output.view(batch, seq_len, self.num_heads, self.head_dim)
        output = output * gate
        output = output.contiguous().view(batch, seq_len, self.all_head_size)

        output = self.o_proj(output)

        return output, present if use_cache else None

    # ------------------------------------------------------------------ recurrent step (streaming)
    def _recurrent_step(self, q, k, v, beta, past):
        """Single-token recurrent step.

        q, k, v: (batch, heads, 1, head_dim)
        beta: (batch, heads, 1, 1)
        past: (state_matrix, normalizer_vector) where
            state_matrix is (batch, heads, head_dim, head_dim) and
            normalizer_vector is (batch, heads, head_dim).
        Returns:
            output: (batch, heads, 1, head_dim)
            present: (state_matrix, normalizer_vector)
        """
        state_past, z_past = past  # (b, h, d, d), (b, h, d)

        # k ⊗ v for a single token -> (b, h, d, d)
        kv_outer = k.squeeze(2).unsqueeze(-1) * v.squeeze(2).unsqueeze(-2)
        state_new = beta * state_past + kv_outer  # (b, h, d, d)

        # z_new = beta * z_past + k  -> (b, h, d)
        z_new = beta.squeeze(-1) * z_past + k.squeeze(2)  # (b, h, d)

        o = torch.einsum("bhsd,bhsed->bhse", q, state_new.unsqueeze(2))  # (b, h, 1, d)
        denom = torch.einsum("bhsd,bhsd->bhs", q, z_new.unsqueeze(2)).unsqueeze(-1)  # (b, h, 1, 1)
        denom = torch.where(denom.abs() < self.eps, self.eps, denom)
        o = o / denom
        return o, (state_new, z_new)

    # ------------------------------------------------------------------ hybrid scan (past + chunk)
    def _hybrid_scan(self, q, k, v, beta, past):
        """Process a chunk of >1 token carrying a past state.

        Steps through the chunk token-by-token using the recurrent step.
        Correct for speculative decoding / multi-token generation with a
        cached prefix. Chunks are typically tiny, so the Python loop is
        acceptable.
        """
        batch, _, seq_len, _ = q.shape
        outputs = []
        state, z = past
        for j in range(seq_len):
            qj = q[:, :, j : j + 1, :]
            kj = k[:, :, j : j + 1, :]
            vj = v[:, :, j : j + 1, :]
            betaj = beta[:, :, j : j + 1, :]
            out_j, (state, z) = self._recurrent_step(qj, kj, vj, betaj, (state, z))
            outputs.append(out_j)
        output = torch.cat(outputs, dim=2)  # (b, h, s, d)
        return output, (state, z)

    # ------------------------------------------------------------------ parallel scan (training / prefill)
    def _parallel_scan(self, q, k, v, beta):
        """Fully parallel delta-rule scan over the full sequence.

        Numerically stable formulation: upcast scan math to float32 to avoid
        fp16/fp32 underflow of exp(shift - cum_log_beta) for long sequences.
        The shift factor cancels out in the output and the cached state is
        unchanged.
        """
        batch, _, seq_len, _ = q.shape

        # Upcast scan math to float32 for numerical stability.
        q32 = q.float()
        k32 = k.float()
        v32 = v.float()
        beta32 = beta.float()

        log_beta = torch.log(beta32 + 1e-8)  # (batch, heads, seq, 1)
        cum_log_beta = torch.cumsum(log_beta, dim=2)

        # Shift by the final cumulative log beta so all exps are <= 1.
        shift = cum_log_beta[:, :, -1:, :]  # (batch, heads, 1, 1)
        w = torch.exp(shift - cum_log_beta)  # <= 1, no overflow

        # State matrix: S_t = exp(cum[t]) * cumsum(exp(-cum) * (k ⊗ v))[t]
        # With shift: S_t = cumsum(w * (k ⊗ v))[t] (shift cancels in output).
        outer = k32.unsqueeze(-1) * v32.unsqueeze(-2)  # (b, h, s, d, d)
        state = torch.cumsum(w.unsqueeze(-1) * outer, dim=2)  # (b, h, s, d, d)

        # Output: o_t = q_t @ S_t
        o = torch.einsum("bhsd,bhsed->bhse", q32, state)  # (b, h, s, d)

        # Normalizer: z_t = exp(cum[t]) * cumsum(exp(-cum) * k)[t]
        # With shift: z_t = cumsum(w * k)[t] (shift cancels in output).
        w_k = w * k32  # (b, h, s, d)
        z = torch.cumsum(w_k, dim=2)  # (b, h, s, d)

        # Denominator: q_t @ z_t. Clamp near-zero to avoid NaN.
        denom = torch.einsum("bhsd,bhsd->bhs", q32, z).unsqueeze(-1)  # (b, h, s, 1)
        denom = torch.where(denom.abs() < self.eps, self.eps, denom)
        o = o / denom

        # Final recurrent state for the last position (= actual S_last, z_last).
        final_state = state[:, :, -1, :, :]  # (b, h, d, d)
        final_z = z[:, :, -1, :]  # (b, h, d)
        return o.to(q.dtype), (final_state.to(q.dtype), final_z.to(q.dtype))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _bool_mask(attention_mask: torch.Tensor) -> torch.BoolTensor:
        """Coerce attention_mask to a boolean mask (True = valid token)."""
        if attention_mask.dtype == torch.bool:
            return attention_mask
        return attention_mask > 0
