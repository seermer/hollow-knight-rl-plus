"""Pixel encoders."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class ConvEncoder(nn.Module):
    """Conv stack over ``[N, C, H, W]`` images, flattened output. Defaults are the Nature-DQN torso.

    ``uint8`` inputs are scaled to ``[0, 1]``; input channels are inferred lazily.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 64),
        kernels: Sequence[int] = (8, 4, 3),
        strides: Sequence[int] = (4, 2, 1),
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        if not len(channels) == len(kernels) == len(strides):
            raise ValueError("channels, kernels and strides must have the same length")
        layers: list[nn.Module] = []
        for c, k, s in zip(channels, kernels, strides, strict=True):
            layers += [nn.LazyConv2d(c, k, s), activation()]
        self.net = nn.Sequential(*layers, nn.Flatten())

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        return self.net(x)
