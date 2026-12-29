"""Haar detail fusion for the P4 and P5 detection levels."""

from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .hybrid_encoder import ConvNormLayer_fuse, RepNCSPELAN4
from .lite_encoder import GAP_Fusion
from .c3k2_texture import _C3k2TextureBlock
from .utils import get_activation

__all__ = ["FrequencyAdaptiveLiteEncoder"]


class HaarDownsample(nn.Module):
    """Fixed orthonormal 2-D Haar decomposition with stride two.

    The returned order is ``LL, LH, HL, HH``.  Filters are buffers rather than
    parameters, so the frequency definition cannot silently drift during
    fine-tuning.  Odd feature sizes are padded on the right/bottom only.
    """

    def __init__(self) -> None:
        super().__init__()
        kernels = torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],
                [[-1.0, 1.0], [-1.0, 1.0]],
                [[-1.0, -1.0], [1.0, 1.0]],
                [[1.0, -1.0], [-1.0, 1.0]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("kernels", kernels[:, None] * 0.5, persistent=True)

    def forward(self, x: torch.Tensor):
        if x.ndim != 4:
            raise ValueError(f"HaarDownsample expects BCHW, got {tuple(x.shape)}")
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
        channels = x.shape[1]
        weight = self.kernels.to(dtype=x.dtype).repeat(channels, 1, 1, 1)
        bands = F.conv2d(x, weight, stride=2, groups=channels)
        bands = bands.reshape(x.shape[0], channels, 4, bands.shape[-2], bands.shape[-1])
        return bands.unbind(dim=2)


class _MultiKernelLowFrequencyRefine(nn.Module):
    """Cheap local/wide refinement for diffuse low-frequency symptoms."""

    def __init__(self, channels: int, act: str = "silu") -> None:
        super().__init__()
        self.local = ConvNormLayer_fuse(
            channels, channels, 3, 1, g=channels, act=act
        )
        self.wide = ConvNormLayer_fuse(
            channels, channels, 5, 1, g=channels, act=act
        )
        self.fuse = ConvNormLayer_fuse(channels * 2, channels, 1, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat((self.local(x), self.wide(x)), dim=1))


class _FrequencyGate(nn.Module):
    """Per-image, per-channel convex weighting of low and high bands."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.reduce = nn.Conv2d(channels * 2, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels * 2, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, low: torch.Tensor, high: torch.Tensor):
        pooled = torch.cat(
            (F.adaptive_avg_pool2d(low, 1), F.adaptive_avg_pool2d(high, 1)),
            dim=1,
        )
        logits = self.expand(F.silu(self.reduce(pooled)))
        weights = logits.reshape(logits.shape[0], 2, low.shape[1], 1, 1).softmax(dim=1)
        # Multiplication by two keeps each branch's initial scale unchanged
        # because the zero-initialized gate starts at exactly 0.5 / 0.5.
        return 2.0 * weights[:, 0] * low, 2.0 * weights[:, 1] * high


class AdaptiveCrossScaleFusion(nn.Module):
    """Fuse local and context features with a channel-wise residual gate."""

    def __init__(self, channels: int, reduction: int = 4, gain_init: float = 0.1) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.reduce = nn.Conv2d(channels * 2, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)
        self.gain = nn.Parameter(torch.full((channels,), float(gain_init)))
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, local: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if local.shape != context.shape:
            raise ValueError(
                "cross-scale fusion inputs must have identical shapes, got "
                f"{tuple(local.shape)} and {tuple(context.shape)}"
            )
        pooled = torch.cat(
            (F.adaptive_avg_pool2d(local, 1), F.adaptive_avg_pool2d(context, 1)),
            dim=1,
        )
        gate = torch.sigmoid(self.expand(F.silu(self.reduce(pooled))))
        correction = (2.0 * gate - 1.0) * (local - context)
        gain = torch.tanh(self.gain).view(1, -1, 1, 1)
        return local + context + gain * correction


@register()
class FrequencyAdaptiveLiteEncoder(nn.Module):
    """Two-level DEIM encoder with frequency and adaptive-fusion residuals."""

    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=(256, 512),
        feat_strides=(8, 16),
        hidden_dim=112,
        expansion=0.34,
        depth_mult=0.5,
        act="silu",
        eval_spatial_size=None,
        csp_type="csp2",
        high_texture_blocks=1,
        high_texture_kernel_size=3,
        low_gain_init=1.0e-3,
        high_gain_init=1.0e-3,
        fusion_gain_init=0.1,
    ) -> None:
        super().__init__()
        if len(in_channels) != 2 or len(feat_strides) != 2:
            raise ValueError("FrequencyAdaptiveLiteEncoder expects [P3, P4]")
        if feat_strides[1] != feat_strides[0] * 2:
            raise ValueError("P3 and P4 strides must differ by exactly two")
        if high_texture_blocks < 0:
            raise ValueError("high_texture_blocks cannot be negative")

        self.in_channels = list(in_channels)
        self.feat_strides = list(feat_strides)
        self.hidden_dim = int(hidden_dim)
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim, hidden_dim]
        self.out_strides = [feat_strides[1], feat_strides[1] * 2]

        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    OrderedDict(
                        [
                            (
                                "conv",
                                nn.Conv2d(in_channels[1], hidden_dim, 1, bias=False),
                            ),
                            ("norm", nn.BatchNorm2d(hidden_dim)),
                        ]
                    )
                )
            ]
        )
        down_sample = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            get_activation(act),
        )
        self.down_sample1 = copy.deepcopy(down_sample)
        self.down_sample2 = copy.deepcopy(down_sample)
        self.bi_fusion = GAP_Fusion(hidden_dim, hidden_dim, act=act)

        c1 = c2 = hidden_dim
        c3 = hidden_dim * 2
        c4 = round(expansion * hidden_dim // 2)
        num_blocks = round(3 * depth_mult)
        fuse_block = RepNCSPELAN4(
            c1=c1,
            c2=c2,
            c3=c3,
            c4=c4,
            n=num_blocks,
            act=act,
            csp_type=csp_type,
        )
        self.fpn_block = copy.deepcopy(fuse_block)
        self.pan_block = copy.deepcopy(fuse_block)

        # Frequency-preserving P3 -> P4 detail path.  LH/HL are converted to
        # an orientation-stable magnitude, which is invariant to swapping the
        # horizontal and vertical axes; HH retains diagonal edge energy.
        self.haar = HaarDownsample()
        self.low_proj = ConvNormLayer_fuse(
            in_channels[0], hidden_dim, 1, 1, act=act
        )
        self.high_proj = ConvNormLayer_fuse(
            in_channels[0] * 2, hidden_dim, 1, 1, act=act
        )
        self.low_refine = _MultiKernelLowFrequencyRefine(hidden_dim, act=act)
        self.high_refine = (
            _C3k2TextureBlock(
                hidden_dim,
                hidden_dim,
                num_blocks=high_texture_blocks,
                kernel_size=high_texture_kernel_size,
                expansion=0.5,
                act=act,
            )
            if high_texture_blocks > 0
            else nn.Identity()
        )
        self.frequency_gate = _FrequencyGate(hidden_dim)
        self.low_gain = nn.Parameter(
            torch.full((hidden_dim,), float(low_gain_init))
        )
        self.high_gain = nn.Parameter(
            torch.full((hidden_dim,), float(high_gain_init))
        )

        self.fpn_adaptive_fusion = AdaptiveCrossScaleFusion(
            hidden_dim, gain_init=fusion_gain_init
        )
        self.pan_adaptive_fusion = AdaptiveCrossScaleFusion(
            hidden_dim, gain_init=fusion_gain_init
        )

    def forward(self, feats):
        if len(feats) != 2:
            raise ValueError(f"expected [P3, P4], received {len(feats)} maps")
        p3, p4 = feats
        if p3.shape[-2] != p4.shape[-2] * 2 or p3.shape[-1] != p4.shape[-1] * 2:
            raise ValueError(
                "P3 spatial dimensions must be exactly twice the P4 dimensions"
            )

        semantic = self.input_proj[0](p4)
        ll, lh, hl, hh = self.haar(p3)
        orientation_energy = torch.sqrt(lh.square() + hl.square() + 1.0e-6)
        diagonal_energy = hh.abs()

        low = self.low_refine(self.low_proj(ll))
        high = self.high_refine(
            self.high_proj(torch.cat((orientation_energy, diagonal_energy), dim=1))
        )
        low, high = self.frequency_gate(low, high)
        low_gain = torch.tanh(self.low_gain).view(1, -1, 1, 1)
        high_gain = torch.tanh(self.high_gain).view(1, -1, 1, 1)
        p4_fused = semantic + low_gain * low + high_gain * high

        p5 = self.bi_fusion(self.down_sample1(p4_fused))
        p5_up = F.interpolate(p5, size=p4_fused.shape[-2:], mode="nearest")
        p4_out = self.fpn_block(
            self.fpn_adaptive_fusion(p4_fused, p5_up)
        )
        p4_down = self.down_sample2(p4_out)
        p5_out = self.pan_block(self.pan_adaptive_fusion(p5, p4_down))
        return [p4_out, p5_out]
