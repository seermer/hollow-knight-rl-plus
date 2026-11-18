"""``forward`` steps: online module evaluations, with gradient (spec 05 §1)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

import torch
from tensordict import TensorDict
from torch import Tensor

from ..core import keys as K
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


def unroll(model, batch: TensorDict, modules: Sequence[str], *, no_grad_before: int = 0, run=None) -> TensorDict:
    """Run ``modules`` over every position of ``[B, T]`` windows, carrying recurrent state along time (04 §1.1).

    Modules before the (single) recurrent module run on all positions at once, then the recurrent one step by
    step, then the rest at once. The state entering position ``t`` is the stored ``state/*`` at the window's first
    record, at an episode start (``is_init``) and after padding (``mask/observed`` false); otherwise it is the
    state the previous step produced. Positions before ``no_grad_before`` (burn-in, context) run without
    gradient. ``run(td, names)`` evaluates modules: the online model by default, or target copies.
    """
    run = run or model.run
    rec = model.recurrent(modules)
    if len(rec) != 1:
        raise ValueError(f"sequence modules {list(modules)} need exactly one recurrent module, found {rec}")
    i = list(modules).index(rec[0])
    pre, core, post = list(modules[:i]), rec[0], list(modules[i + 1 :])
    inputs, _ = model.io(modules)
    b, t = batch.batch_size
    td = batch.select(*inputs)
    if pre:
        td = run(td.reshape(-1), pre).reshape(b, t)
    block = model.blocks[core]
    core_in = [as_key(k) for k in block.in_keys]
    states = [k for k in core_in if k[0] == "state"]
    reset = batch.get(K.IS_INIT).bool().clone()
    reset[:, 0] = True
    reset[:, 1:] |= ~batch.get(K.MASK_OBSERVED).bool()[:, :-1]
    carry: dict = {}
    outs = []
    for s in range(t):
        step = td[:, s].select(*core_in).clone(recurse=False)
        for k in states:
            if k in carry:
                r = reset[:, s].reshape(b, *([1] * (carry[k].ndim - 1)))
                step.set(k, torch.where(r, step.get(k).to(carry[k].dtype), carry[k]))
        if s < no_grad_before:
            with torch.no_grad():
                out = run(step, [core])
        else:
            out = run(step, [core])
        carry = {k: out.get(("next_state", *k[1:])) for k in states}
        outs.append(out.exclude(*core_in))
    td.update(TensorDict.stack(outs, 1))
    if post:
        td = run(td.reshape(-1), post).reshape(b, t)
    return td


class SequenceForward(Step):
    """Runs online modules that include a recurrent core over whole windows (``unroll``) and writes their
    outputs at every position. ``burn_in`` records before each trained position warm the state up from the stored
    one (R2D2's stored state with burn-in, Kapturowski et al. 2019); every position before the trained part runs
    without gradient."""

    def __init__(self, modules: Sequence[str], burn_in: int = 0) -> None:
        if burn_in < 0:
            raise ValueError("burn_in must be >= 0")
        self.modules = tuple(modules)
        self.burn_in = burn_in
        self.context = burn_in

    def bind(self, model: ModelInfo) -> None:
        inputs, outputs = model.io(self.modules)
        self.requires = {**{k: None for k in inputs}, K.IS_INIT: None, K.MASK_OBSERVED: None}
        self.provides = tuple(k for k in outputs if k[0] != "next_state")

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        out = model.describe(self.modules, available)
        spec = Composite()
        for k in self.provides:
            spec = spec.set(k, out[k])
        return spec

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        out = unroll(ctx.model, batch, self.modules, no_grad_before=ctx.layout.past)
        return batch.update(out.select(*self.provides))
