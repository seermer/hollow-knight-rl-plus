"""``after`` steps: hooks run after each optimisation step (spec 05 §8)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.keys import Key, as_key
from ..core.learning import LearnerContext, ModelInfo, Step, loss_mask, requirements
from ..core.specs import Composite


class UpdatePriorities(Step):
    """Sends per-position priorities to the program's data source (``DataSource.feedback``).

    Trained positions that contributed to the loss get their own priority. Trained positions that could
    not (masked: e.g. the tail of an abandoned episode, missing context) get the batch mean, so they are
    neither starved nor kept at the maximum priority forever. Padding and untrained positions are sent as
    ``info/index = -1``, which sources ignore.
    """

    def __init__(self, key: Key = "aux/td_error") -> None:
        self.key = as_key(key)
        self.requires = requirements(self.key, K.INFO_INDEX)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return Composite()

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        mask = loss_mask(batch, ctx.layout)
        trained = torch.zeros_like(mask)
        trained[..., ctx.layout.trained_slice] = True
        index = batch.get(K.INFO_INDEX)
        trained &= index >= 0
        priority = batch.get(self.key)
        mean = (priority * mask).sum() / mask.sum().clamp(min=1)  # no host sync
        priority = torch.where(mask, priority, mean)
        ctx.source.feedback(
            TensorDict(
                {K.INFO_INDEX: torch.where(trained, index, -1), K.INFO_PRIORITY: priority},
                batch_size=batch.batch_size,
            )
        )
        return batch


class TargetUpdate(Step):
    """Copies online weights into target networks every ``every`` updates (``tau = 1``: hard copy),
    or Polyak-averages them (``tau < 1``) on those updates."""

    def __init__(self, every: int = 1, tau: float = 1.0, modules: Sequence[str] | None = None) -> None:
        if every < 1 or not 0 < tau <= 1:
            raise ValueError("need every >= 1 and 0 < tau <= 1")
        self.every, self.tau = every, tau
        self.which = tuple(modules) if modules is not None else None

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return Composite()

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        done = ctx.counters.updates.get(ctx.program, 0) + 1  # this update included
        if done % self.every == 0:
            ctx.targets.sync(self.which, tau=self.tau)
        return batch


class ResetNoise(Step):
    """Resamples NoisyNet noise in online modules and their target copies."""

    def __init__(self, modules: Sequence[str] | None = None) -> None:
        self.which = tuple(modules) if modules is not None else None

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return Composite()

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        ctx.model.reset_noise(self.which)
        ctx.targets.reset_noise(self.which)
        return batch
