"""Pixel encoders."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .layers import lazy_conv, lazy_linear


class ConvEncoder(nn.Module):
    """Conv stack over ``[N, C, H, W]`` images, flattened output. Defaults are the Nature-DQN torso.

    ``uint8`` inputs are scaled to ``[0, 1]``; input channels are inferred lazily. ``hidden`` adds a dense layer
    (with the activation) after the convolutions, for torsos shared by several heads (e.g. PPO's 512 units).
    ``init``: ``default`` (PyTorch's) or ``orthogonal`` (gain sqrt 2, zero bias).
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 64),
        kernels: Sequence[int] = (8, 4, 3),
        strides: Sequence[int] = (4, 2, 1),
        activation: type[nn.Module] = nn.ReLU,
        hidden: int | None = None,
        init: str = "default",
    ) -> None:
        super().__init__()
        if not len(channels) == len(kernels) == len(strides):
            raise ValueError("channels, kernels and strides must have the same length")
        layers: list[nn.Module] = []
        for c, k, s in zip(channels, kernels, strides, strict=True):
            layers += [lazy_conv(c, k, s, init), activation()]
        layers.append(nn.Flatten())
        if hidden is not None:
            layers += [lazy_linear(hidden, init), activation()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        return self.net(x)
