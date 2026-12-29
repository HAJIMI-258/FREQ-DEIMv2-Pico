"""Visibility-gated query compensation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["OcclusionAwareQueryHead"]


class OcclusionAwareQueryHead(nn.Module):
    """Scale classification and localization residuals by predicted occlusion."""

    def __init__(
        self,
        hidden_dim: int,
        bottleneck_dim: int = 28,
        visibility_prior: float = 0.9,
        gain_init: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or bottleneck_dim <= 0:
            raise ValueError("hidden_dim and bottleneck_dim must be positive")
        if not 0.0 < visibility_prior < 1.0:
            raise ValueError("visibility_prior must be strictly between zero and one")
        if not math.isfinite(gain_init):
            raise ValueError("gain_init must be finite")

        self.hidden_dim = int(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.SiLU(inplace=False),
        )
        self.visibility = nn.Linear(bottleneck_dim, 1)
        self.compensation = nn.Linear(bottleneck_dim, hidden_dim * 2)
        self.cls_gain = nn.Parameter(torch.tensor(float(gain_init)))
        self.box_gain = nn.Parameter(torch.tensor(float(gain_init)))

        # Start from a constant mostly-visible prior.  The CutMix visibility
        # loss, rather than random initialization, must create the first
        # query-dependent visibility signal.
        nn.init.zeros_(self.visibility.weight)
        nn.init.constant_(
            self.visibility.bias,
            math.log(visibility_prior / (1.0 - visibility_prior)),
        )
        nn.init.xavier_uniform_(self.compensation.weight)
        nn.init.zeros_(self.compensation.bias)

    def forward(self, queries: torch.Tensor):
        if queries.ndim != 3 or queries.shape[-1] != self.hidden_dim:
            raise ValueError(
                "queries must have shape [batch, queries, hidden_dim], got "
                f"{tuple(queries.shape)}"
            )
        hidden = self.shared(self.norm(queries))
        visibility_logits = self.visibility(hidden).squeeze(-1)
        cls_delta, box_delta = self.compensation(hidden).chunk(2, dim=-1)

        # Detaching only the gate prevents the detection objective from
        # collapsing visibility toward zero merely to enlarge compensation.
        # The visibility predictor itself is learned from known CutMix ratios.
        missing = (1.0 - visibility_logits.sigmoid()).detach().unsqueeze(-1)
        cls_queries = queries + torch.tanh(self.cls_gain) * missing * cls_delta
        box_queries = queries + torch.tanh(self.box_gain) * missing * box_delta
        return cls_queries, box_queries, visibility_logits
