# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from torch import Tensor, nn


def _make_activation(activ_type: str) -> nn.Module:
    """Build a PReLU/ReLU activation for the residual blocks."""
    if activ_type == 'prelu':
        return nn.PReLU()
    if activ_type == 'relu':
        return nn.ReLU()
    raise ValueError(f'Unsupported activation function: {activ_type}')


class Conv2dBlock(nn.Module):
    """Conv2d + optional BatchNorm2d + optional activation."""

    def __init__(
        self,
        in_chan: int,
        out_chan: int,
        kernel_size: int | tuple,
        padding: int | tuple = 0,
        stride: int | tuple = 1,
        group: int = 1,
        norm: str = 'none',
        activ: str = 'none',
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size, stride=stride, padding=padding, groups=group, bias=False)

        self.norm: nn.BatchNorm2d | None
        if norm == 'bn':
            self.norm = nn.BatchNorm2d(out_chan)
        elif norm == 'none':
            self.norm = None
        else:
            raise ValueError(f'Unsupported normalization: {norm}')

        self.activ: nn.Module | None
        if activ == 'prelu':
            self.activ = nn.PReLU()
        elif activ == 'relu':
            self.activ = nn.ReLU()
        elif activ == 'sigmoid':
            self.activ = nn.Sigmoid()
        elif activ == 'none':
            self.activ = None
        else:
            raise ValueError(f'Unsupported activation layer: {activ}')

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.activ:
            x = self.activ(x)
        return x


class HeadBlock(nn.Module):
    """Stem block: 3x3 conv, then two parallel downsampling branches summed. [N, 3, H, W] -> [N, chan, H/2, W/2]."""

    def __init__(self, chan: int, group_size: int = 32, activ_type: str = 'prelu') -> None:
        super().__init__()
        self.conv = Conv2dBlock(3, chan, 3, padding=1, stride=1, group=1, norm='bn', activ=activ_type)
        self.bran1 = nn.Sequential(
            Conv2dBlock(chan, chan, 3, padding=1, stride=2, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(chan, chan, 1, padding=0, stride=1, group=1, norm='bn', activ=activ_type),
            Conv2dBlock(chan, chan, 3, padding=1, stride=1, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(chan, chan, 1, padding=0, stride=1, group=1, norm='bn', activ='none'),
        )
        self.bran2 = nn.Sequential(
            Conv2dBlock(chan, chan, 3, padding=1, stride=2, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(chan, chan, 1, padding=0, stride=1, group=1, norm='bn', activ='none'),
        )
        self.activ = _make_activation(activ_type)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        return self.activ(self.bran1(x) + self.bran2(x))


class DownsampleBlock(nn.Module):
    """Residual downsampling block: [N, chan, H, W] -> [N, 2*chan, H/2, W/2]."""

    def __init__(self, chan: int, group_size: int = 32, activ_type: str = 'prelu') -> None:
        super().__init__()
        assert chan % group_size == 0, f'chan {chan:d} cannot be divided by group_size {group_size:d}'

        self.bran1 = nn.Sequential(
            Conv2dBlock(chan, 2 * chan, 3, padding=1, stride=2, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(2 * chan, 2 * chan, 1, padding=0, stride=1, group=1, norm='bn', activ=activ_type),
        )
        self.bran2 = nn.Sequential(
            Conv2dBlock(chan, 4 * chan, 3, padding=1, stride=2, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(4 * chan, 2 * chan, 1, padding=0, stride=1, group=1, norm='bn', activ=activ_type),
            Conv2dBlock(
                2 * chan, 4 * chan, 3, padding=1, stride=1, group=chan // group_size, norm='none', activ='none'
            ),
            Conv2dBlock(4 * chan, 2 * chan, 1, padding=0, stride=1, group=1, norm='bn', activ='none'),
        )
        self.activ = _make_activation(activ_type)

    def forward(self, x: Tensor) -> Tensor:
        return self.activ(self.bran1(x) + self.bran2(x))


class NormalBlock(nn.Module):
    """Residual block preserving spatial size and channel count."""

    def __init__(self, chan: int, group_size: int = 32, activ_type: str = 'prelu') -> None:
        super().__init__()
        assert chan % group_size == 0, f'chan {chan:d} cannot be divided by group_size {group_size:d}'

        self.model = nn.Sequential(
            Conv2dBlock(chan, 2 * chan, 3, padding=1, stride=1, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(2 * chan, chan, 1, padding=0, stride=1, group=1, norm='bn', activ='prelu'),
            Conv2dBlock(chan, 2 * chan, 3, padding=1, stride=1, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(2 * chan, chan, 1, padding=0, stride=1, group=1, norm='bn', activ='none'),
        )
        self.activ = _make_activation(activ_type)

    def forward(self, x: Tensor) -> Tensor:
        return self.activ(self.model(x) + x)


class EmbedBlock(nn.Module):
    """8x8 conv + 1x1 conv producing a flattened embedding: [N, chan, H, W] -> [N, chan * (H-7) * (W-7)]."""

    def __init__(self, chan: int, group_size: int = 32, activ_type: str = 'prelu') -> None:
        super().__init__()
        self.model = nn.Sequential(
            Conv2dBlock(chan, chan, 8, padding=0, stride=1, group=chan // group_size, norm='none', activ='none'),
            Conv2dBlock(chan, chan, 1, padding=0, stride=1, group=1, norm='bn', activ=activ_type),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x).flatten(start_dim=1)
