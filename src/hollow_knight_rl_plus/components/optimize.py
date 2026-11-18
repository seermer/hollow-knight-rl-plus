"""Optimize rules and gradient transforms (spec 05 §4)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Protocol

import torch
from tensordict import TensorDict
from torch import nn

from ..core import keys as K
from ..core.learning import LearnerContext

OptimizerFactory = Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer]


class GradTransform(Protocol):
    """Edits gradients between ``backward`` and ``optimizer.step``; returns metrics to log."""

    def __call__(self, params: list[nn.Parameter], ctx: LearnerContext) -> Mapping[str, float]: ...


class ClipNorm:
    def __init__(self, max_norm: float = 10.0) -> None:
        self.max_norm = max_norm

    def __call__(self, params: list[nn.Parameter], ctx: LearnerContext) -> Mapping[str, float]:
        norm = torch.nn.utils.clip_grad_norm_(params, self.max_norm)
        return {"grad_norm": float(norm)}


def adam(lr: float = 6.25e-5, eps: float = 1.5e-4) -> OptimizerFactory:
    return lambda params: torch.optim.Adam(params, lr=lr, eps=eps)


class SingleOptimizer:
    """``sum(weight[name] * loss/<name>)`` → backward → grad transforms → one optimizer step.

    Every ``loss/*`` key is included with weight 1 unless ``weights`` says otherwise.
    ``params`` is a module-name glob (``Model.select``).
    """

    def __init__(
        self,
        optimizer: OptimizerFactory | None = None,
        params: str = "*",
        weights: Mapping[str, float] | None = None,
        grad_transforms: Mapping[str, GradTransform] | None = None,
    ) -> None:
        self.factory = optimizer or adam()
        self.pattern = params
        self.weights = dict(weights or {})
        self.grad_transforms = dict(grad_transforms or {})
        self.optimizer: torch.optim.Optimizer | None = None

    def bind(self, model: nn.Module) -> None:
        """Create the optimizer. Called after the pipeline is built, when lazy layers are materialised."""
        self.params = [p for p in model.select(self.pattern) if p.requires_grad]  # pyright: ignore[reportCallIssue]
        if not self.params:
            raise ValueError(f"no trainable parameters match {self.pattern!r}")
        self.optimizer = self.factory(self.params)

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        assert self.optimizer is not None, "bind() must be called first"
        losses = ctx.scalars.get(K.LOSS)
        total = sum(self.weights.get(name, 1.0) * v for name, v in losses.items())
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()  # pyright: ignore[reportAttributeAccessIssue]
        for name, transform in self.grad_transforms.items():
            for m, v in transform(self.params, ctx).items():
                ctx.scalars.set(("metric", name, m), torch.tensor(v))
        self.optimizer.step()
        ctx.scalars.set(("metric", "loss_total"), total.detach())  # pyright: ignore[reportAttributeAccessIssue]
        return batch

    def state_dict(self) -> dict:
        return {} if self.optimizer is None else self.optimizer.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        assert self.optimizer is not None, "bind() must be called first"
        self.optimizer.load_state_dict(sd)
