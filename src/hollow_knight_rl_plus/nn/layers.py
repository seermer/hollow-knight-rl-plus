"""Layers. Plain ``nn.Module``s over tensors; no key names."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter


class NoisyLinear(nn.Module):
    """Factorised-Gaussian noisy linear layer (Fortunato et al. 2018).

    Noise is resampled only by ``reset_noise()``; in ``eval()`` mode the layer uses the mean weights.
    """

    weight_eps: Tensor
    bias_eps: Tensor | None
    bias_mu: nn.Parameter | None
    bias_sigma: nn.Parameter | None

    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.5, bias: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features, self.sigma0 = in_features, out_features, sigma0
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_eps", torch.zeros(out_features, in_features))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_sigma = nn.Parameter(torch.empty(out_features))
            self.register_buffer("bias_eps", torch.zeros(out_features))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_sigma", None)
            self.register_buffer("bias_eps", None)
        if in_features > 0:
            self.reset_parameters()
            self.reset_noise()

    def reset_parameters(self) -> None:
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.constant_(self.weight_sigma, self.sigma0 / math.sqrt(self.in_features))
        if self.bias_mu is not None and self.bias_sigma is not None:
            nn.init.uniform_(self.bias_mu, -bound, bound)
            nn.init.constant_(self.bias_sigma, self.sigma0 / math.sqrt(self.in_features))

    @staticmethod
    def _f(x: Tensor) -> Tensor:
        return x.sign() * x.abs().sqrt()

    @torch.no_grad()
    def reset_noise(self) -> None:
        eps_in = self._f(torch.randn(self.in_features, device=self.weight_mu.device))
        eps_out = self._f(torch.randn(self.out_features, device=self.weight_mu.device))
        self.weight_eps.copy_(torch.outer(eps_out, eps_in))
        if self.bias_eps is not None:
            self.bias_eps.copy_(eps_out)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return F.linear(x, self.weight_mu, self.bias_mu)
        w = self.weight_mu + self.weight_sigma * self.weight_eps
        b = None
        if self.bias_mu is not None and self.bias_sigma is not None and self.bias_eps is not None:
            b = self.bias_mu + self.bias_sigma * self.bias_eps
        return F.linear(x, w, b)


class LazyNoisyLinear(LazyModuleMixin, NoisyLinear):
    """``NoisyLinear`` whose ``in_features`` is inferred from the first input."""

    cls_to_become = NoisyLinear  # pyright: ignore[reportAssignmentType]

    def __init__(self, out_features: int, sigma0: float = 0.5, bias: bool = True) -> None:
        super().__init__(0, out_features, sigma0, bias)  # pyright: ignore[reportAttributeAccessIssue]
        self.weight_mu = UninitializedParameter()
        self.weight_sigma = UninitializedParameter()
        self.weight_eps = UninitializedBuffer()
        if bias:
            self.bias_mu = UninitializedParameter()  # pyright: ignore[reportAttributeAccessIssue]
            self.bias_sigma = UninitializedParameter()  # pyright: ignore[reportAttributeAccessIssue]
            self.bias_eps = UninitializedBuffer()

    def initialize_parameters(self, x: Tensor) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        if not self.has_uninitialized_params():  # pyright: ignore[reportAttributeAccessIssue]
            return
        self.in_features = x.shape[-1]
        with torch.no_grad():
            for name, shape in (
                ("weight_mu", (self.out_features, self.in_features)),
                ("weight_sigma", (self.out_features, self.in_features)),
                ("weight_eps", (self.out_features, self.in_features)),
                ("bias_mu", (self.out_features,)),
                ("bias_sigma", (self.out_features,)),
                ("bias_eps", (self.out_features,)),
            ):
                t = getattr(self, name)
                if t is not None:
                    t.materialize(shape)
            self.reset_parameters()
            self.reset_noise()


def reset_noise(module: nn.Module) -> None:
    """Resample the noise of every ``NoisyLinear`` inside ``module``."""
    for m in module.modules():
        if isinstance(m, NoisyLinear) and not isinstance(m, LazyModuleMixin):
            m.reset_noise()


def linear(out_features: int, noisy: bool, sigma0: float = 0.5) -> nn.Module:
    """A lazy linear layer, noisy or plain."""
    return LazyNoisyLinear(out_features, sigma0) if noisy else nn.LazyLinear(out_features)
