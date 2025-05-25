"""Vision -> language connector.

Two flavors:
  - linear:  a single Linear projecting from vision dim to LM dim.
  - mlp:     a 2-layer MLP. Small but noticeably better.

That's it on purpose — this is a reference implementation. The fancier
options (Q-Former, Perceiver resampler, MLP + hyper-attention) can drop in
as their own modules.
"""
import torch.nn as nn


class LinearConnector(nn.Module):
    def __init__(self, vision_dim, lm_dim):
        super().__init__()
        self.proj = nn.Linear(vision_dim, lm_dim)

    def forward(self, x):
        return self.proj(x)


class MLPConnector(nn.Module):
    def __init__(self, vision_dim, lm_dim, hidden=None):
        super().__init__()
        hidden = hidden or lm_dim
        self.proj = nn.Sequential(
            nn.Linear(vision_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, lm_dim),
        )

    def forward(self, x):
        return self.proj(x)
