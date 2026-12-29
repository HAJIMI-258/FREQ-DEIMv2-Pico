"""C3k2 branch used by the high-frequency encoder."""

import torch
import torch.nn as nn

from .hybrid_encoder import ConvNormLayer_fuse


class _KernelBottleneck(nn.Module):
    """Two-convolution residual bottleneck with a configurable odd kernel."""

    def __init__(self, channels, kernel_size=3, act="silu"):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.cv1 = ConvNormLayer_fuse(
            channels, channels, kernel_size, 1, act=act
        )
        self.cv2 = ConvNormLayer_fuse(
            channels, channels, kernel_size, 1, act=act
        )

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class _C3k(nn.Module):
    """CSP refinement branch used inside :class:`_C3k2TextureBlock`."""

    def __init__(self, channels, num_blocks=2, kernel_size=3, act="silu"):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.cv1 = ConvNormLayer_fuse(channels, hidden, 1, 1, act=act)
        self.cv2 = ConvNormLayer_fuse(channels, hidden, 1, 1, act=act)
        self.blocks = nn.Sequential(
            *[
                _KernelBottleneck(hidden, kernel_size=kernel_size, act=act)
                for _ in range(num_blocks)
            ]
        )
        self.cv3 = ConvNormLayer_fuse(hidden * 2, channels, 1, 1, act=act)

    def forward(self, x):
        return self.cv3(torch.cat((self.blocks(self.cv1(x)), self.cv2(x)), 1))


class _C3k2TextureBlock(nn.Module):
    """Split, progressively transform, concatenate, and fuse texture features."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks=1,
        kernel_size=3,
        expansion=0.5,
        act="silu",
    ):
        super().__init__()
        hidden = max(int(out_channels * expansion), 1)
        self.hidden = hidden
        self.cv1 = ConvNormLayer_fuse(in_channels, hidden * 2, 1, 1, act=act)
        self.blocks = nn.ModuleList(
            [
                _C3k(hidden, num_blocks=2, kernel_size=kernel_size, act=act)
                for _ in range(num_blocks)
            ]
        )
        self.cv2 = ConvNormLayer_fuse(
            hidden * (2 + num_blocks), out_channels, 1, 1, act=act
        )

    def forward(self, x):
        y = list(self.cv1(x).split((self.hidden, self.hidden), 1))
        y.extend(block(y[-1]) for block in self.blocks)
        return self.cv2(torch.cat(y, 1))
