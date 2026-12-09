"""RMSNorm and QK-Norm building blocks.

RMSNorm is a layer normalization variant that omits the recentering and bias
terms used by LayerNorm, making it cheaper and a better fit for low-memory
mobile training. QK-Norm normalizes query and key projections before attention
scoring to improve training stability without material cost.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Normalizes by the root-mean-square of activations and applies a learned
    gain. No recentering, no bias.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight.to(input_dtype) * hidden_states.to(input_dtype)


class QKNorm(nn.Module):
    """Query-Key normalization.

    Applies separate RMSNorm to queries and keys before attention score
    computation. Stabilizes training with negligible overhead.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.q_norm = RMSNorm(dim, eps=eps)
        self.k_norm = RMSNorm(dim, eps=eps)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        return self.q_norm(q), self.k_norm(k)
