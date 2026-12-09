"""Shared attention-mask utilities.

Builds causal masks that correctly combine:
  * causal ordering (query position i attends only to key positions j <= i),
  * padding (masked-out key positions never contribute),
  * a cached prefix (prefill positions that are always valid).

All masks return a boolean tensor of shape ``(batch, 1, q_len, kv_len)`` where
``True`` means "allowed to attend".
"""

import torch


def make_causal_mask(
    q_len: int,
    kv_len: int,
    attention_mask: torch.Tensor = None,
    device=None,
    prefix_len: int = 0,
) -> torch.BoolTensor:
    """Causal + padding mask.

    Args:
        q_len: number of query positions (current block).
        kv_len: total number of key/value positions (prefix + current block).
        attention_mask: (batch, kv_len) bool, True = valid token, covering the
            full kv sequence (prefix + current). If None, all positions valid.
        device: torch device.
        prefix_len: number of cached prefix key/value positions.
    Returns:
        (batch, 1, q_len, kv_len) bool mask, True = allowed.
    """
    if device is None:
        device = torch.device("cpu")

    # Ensure attention_mask is on the right device before combining.
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # Causal: query i (offset by prefix_len) attends to key j <= prefix_len + i.
    q_idx = torch.arange(prefix_len, prefix_len + q_len, device=device).unsqueeze(1)  # (q, 1)
    k_idx = torch.arange(kv_len, device=device).unsqueeze(0)  # (1, kv)
    causal = k_idx <= q_idx  # (q, kv)

    batch = attention_mask.shape[0] if attention_mask is not None else 1
    if attention_mask is not None:
        # attention_mask: (batch, kv_len) bool; valid kv positions.
        kv_valid = attention_mask.bool().unsqueeze(1).unsqueeze(1)  # (b, 1, 1, kv)
        # Broadcast causal over batch and heads.
        mask = causal.unsqueeze(0).unsqueeze(0) & kv_valid  # (b, 1, q, kv)
    else:
        mask = causal.unsqueeze(0).unsqueeze(0).expand(batch, 1, q_len, kv_len)

    return mask


def to_bool_mask(attention_mask: torch.Tensor) -> torch.BoolTensor:
    """Coerce an attention mask to boolean (batch, seq_len), True = valid."""
    if attention_mask is None:
        return None
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask > 0
