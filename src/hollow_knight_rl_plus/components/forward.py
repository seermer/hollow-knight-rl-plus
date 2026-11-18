"""``forward`` steps: online module evaluations, with gradient (spec 05 §1)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

import torch
from tensordict import TensorDict
from torch import Tensor

from ..core.keys import NormKey, as_key
from ..core.learning import ModelInfo, Step, StepContext
from ..core.specs import Composite


def run_on_positions(
    batch: TensorDict, ctx: StepContext, keys: Sequence[NormKey], fn, positions: Literal["trained", "all"]
) -> TensorDict:
    """Run ``fn`` on the flattened positions of ``batch`` (only ``keys``) and return its outputs at ``[B, T]``.

    With ``positions="trained"`` only the trained slice is computed; other positions are zeros.
    """
    b, t = batch.batch_size
    sl = ctx.layout.trained_slice if positions == "trained" else slice(0, t)
    sub = batch.select(*keys)[:, sl]
    n = sub.batch_size[1]
    out: TensorDict = fn(sub.reshape(-1))
    full = TensorDict({}, batch_size=[b, t], device=batch.device)
    for key, item in out.items(include_nested=True, leaves_only=True):
        value = cast(Tensor, item)
        if as_key(key) in keys:  # inputs pass through unchanged; only outputs are returned
            continue
        if positions == "all":
            full.set(key, value.reshape(b, t, *value.shape[1:]))
        else:
            z = torch.zeros(b, t, *value.shape[1:], dtype=value.dtype, device=value.device)
            z[:, sl] = value.reshape(b, n, *value.shape[1:])
            full.set(key, z)
    return full


class Forward(Step):
    """Runs online model modules on the batch and writes their outputs (e.g. ``pred/q``)."""

    def __init__(self, modules: Sequence[str], positions: Literal["trained", "all"] = "trained") -> None:
        self.modules = tuple(modules)
        self.positions: Literal["trained", "all"] = positions

    def bind(self, model: ModelInfo) -> None:
        inputs, outputs = model.io(self.modules)
        self.requires = {k: None for k in inputs}
        self.provides = tuple(outputs)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return model.describe(self.modules, available)

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        out = run_on_positions(
            batch, ctx, tuple(self.requires), lambda td: ctx.model.run(td, self.modules), self.positions
        )
        return batch.update(out)
