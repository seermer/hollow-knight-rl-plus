"""Value heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .layers import lazy_linear, linear


class CategoricalQHead(nn.Module):
    """Distributional (C51) Q head, optionally dueling and noisy.

    Returns ``(logits [N, A, atoms], q [N, A])`` with ``q`` the expected value over the
    support. ``output_meta`` exposes the support to the pipeline through the output specs,
    so target and loss steps read it from there instead of repeating it in config.
    """

    def __init__(
        self,
        num_actions: int,
        atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        hidden: int = 512,
        dueling: bool = True,
        noisy: bool = True,
        sigma0: float = 0.5,
    ) -> None:
        super().__init__()
        if atoms < 2 or v_min >= v_max:
            raise ValueError("need atoms >= 2 and v_min < v_max")
        self.num_actions, self.atoms, self.dueling = num_actions, atoms, dueling
        self.register_buffer("support", torch.linspace(v_min, v_max, atoms))
        self.advantage = nn.Sequential(
            linear(hidden, noisy, sigma0), nn.ReLU(), linear(num_actions * atoms, noisy, sigma0)
        )
        self.value = (
            nn.Sequential(linear(hidden, noisy, sigma0), nn.ReLU(), linear(atoms, noisy, sigma0)) if dueling else None
        )
        self.output_meta = ({"support": [v_min, v_max, atoms]}, {})

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        adv = self.advantage(x).view(-1, self.num_actions, self.atoms)
        if self.value is not None:
            val = self.value(x).view(-1, 1, self.atoms)
            logits = val + adv - adv.mean(dim=1, keepdim=True)
        else:
            logits = adv
        q = (logits.softmax(-1) * self.support).sum(-1)  # pyright: ignore[reportOperatorIssue]
        return logits, q


class PolicyHead(nn.Module):
    """Logits over ``num_actions`` (a categorical policy). ``init_gain`` 0.01 with orthogonal init starts the
    policy near uniform, as PPO implementations do."""

    def __init__(self, num_actions: int, init: str = "orthogonal", init_gain: float = 0.01) -> None:
        super().__init__()
        self.net = lazy_linear(num_actions, init, init_gain)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ValueHead(nn.Module):
    """A scalar state value, shape ``[N]``."""

    def __init__(self, init: str = "orthogonal", init_gain: float = 1.0) -> None:
        super().__init__()
        self.net = lazy_linear(1, init, init_gain)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)
