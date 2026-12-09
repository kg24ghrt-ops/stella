"""SwiGLU feed-forward network.

Projects hidden -> 2 * intermediate, splits into gate/value, applies SiLU
(swish) to the gate, multiplies by value, then projects back to hidden. No
biases, per the mobile design goals.
"""

import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.ffn_intermediate
        self.w1 = nn.Linear(config.hidden_size, 2 * config.ffn_intermediate, bias=False)
        self.w2 = nn.Linear(config.ffn_intermediate, config.hidden_size, bias=False)
        self.w2._is_output_proj = True

    def forward(self, hidden_states):
        x = self.w1(hidden_states)
        gate, value = x.chunk(2, dim=-1)
        return self.w2(F.silu(gate) * value)
