"""``prepare`` steps: no-grad batch transforms (spec 05 §8)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from tensordict import TensorDict
from torch import Tensor, nn

from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str, loss_mask_key
from ..core.learning import LearnerContext, ModelInfo, Step, StepContext, loss_mask, requirements
from ..core.specs import Binary, Bounded, Categorical, Composite, Leaf, Meta, MultiCategorical, Unbounded
from ..ops.frames import stack_frames
from ..ops.returns import nstep_bootstrap


class StackFrames(Step):
    """Stack the last ``k`` frames of ``key`` in place along channels (01 §3).

    Writes ``mask/loss/<name>``: false where the stack would need frames the window lacks.
    Because a position with full context implies full context at later positions of the
    same episode, steps reading the stack at ``t + offset`` (bootstrap targets) need no
    extra mask beyond this one and the bootstrap mask.
    """

    def __init__(self, k: int = 4, key: Key = K.PIXELS, fill: Literal["repeat", "zeros"] = "repeat") -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k, self.key = k, as_key(key)
        self.fill: Literal["repeat", "zeros"] = fill
        self.requires = requirements(self.key, K.IS_INIT, K.MASK_OBSERVED)
        self.optional = requirements(K.TIME_STALE)
        self.context = k - 1

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (self.key, loss_mask_key(self.name))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        frames = available[self.key]
        if not isinstance(frames, Leaf) or len(frames.shape) < 1:
            raise ValueError(f"{K.key_str(self.key)} must be a tensor with a channel dim, got {frames!r}")
        shape = (frames.shape[0] * self.k, *frames.shape[1:])
        return (
            Composite()
            .set(self.key, Unbounded(shape, frames.dtype, meta=frames.meta))
            .set(loss_mask_key(self.name), Binary())
        )

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        stacked, has_context = stack_frames(
            batch.get(self.key),
            batch.get(K.IS_INIT),
            self.k,
            self.fill,
            observed=batch.get(K.MASK_OBSERVED),
            stale=batch.get(K.TIME_STALE, None),
        )
        batch.set(self.key, stacked)
        batch.set(loss_mask_key(self.name), has_context)
        return batch


class NStepReturn(Step):
    """Writes ``bootstrap/reward``, ``bootstrap/discount``, ``bootstrap/offset`` (01 §4.2).

    ``bootstrap/offset`` is declared ``Bounded(0, n)``, so downstream steps derive how far
    ahead they read from the spec instead of repeating ``n`` in their config.
    """

    def __init__(self, n: int = 3, gamma: float = 0.99) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n, self.gamma = n, gamma
        self.requires = requirements(
            K.REWARD, K.TERMINATED, K.TRUNCATED, K.VALID, K.MASK_VALID_ACTION, K.MASK_OBSERVED, K.IS_INIT
        )
        self.optional = requirements(K.TIME_STALE)
        self.lookahead = n

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET, loss_mask_key(self.name))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return (
            Composite()
            .set(K.BOOTSTRAP_REWARD, Unbounded())
            .set(K.BOOTSTRAP_DISCOUNT, Bounded((), 0.0, 1.0))
            .set(K.BOOTSTRAP_OFFSET, Bounded((), 0, self.n, dtype=torch.int64))
            .set(loss_mask_key(self.name), Binary())
        )

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        b = nstep_bootstrap(
            batch.get(K.REWARD).float(),
            batch.get(K.TERMINATED),
            batch.get(K.TRUNCATED),
            self.n,
            self.gamma,
            valid=batch.get(K.VALID),
            valid_action=batch.get(K.MASK_VALID_ACTION),
            observed=batch.get(K.MASK_OBSERVED),
            is_init=batch.get(K.IS_INIT),
            stale=batch.get(K.TIME_STALE, None),
        )
        batch.set(K.BOOTSTRAP_REWARD, b.reward)
        batch.set(K.BOOTSTRAP_DISCOUNT, b.discount)
        batch.set(K.BOOTSTRAP_OFFSET, b.offset)
        batch.set(loss_mask_key(self.name), b.mask)
        return batch


class ClipReward(Step):
    """Clips ``reward`` in place (e.g. to ``[-1, 1]`` for Atari). Stored rewards stay raw (01 §1.1)."""

    def __init__(self, low: float = -1.0, high: float = 1.0, key: Key = K.REWARD) -> None:
        if low > high:
            raise ValueError("low must be <= high")
        self.low, self.high, self.key = low, high, as_key(key)
        self.requires = requirements(self.key)
        self.provides = (self.key,)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        leaf = available[self.key]
        return Composite().set(self.key, leaf)

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        batch.set(self.key, batch.get(self.key).clamp(self.low, self.high))
        return batch


class RandomShift(Step):
    """DrQ augmentation: pad each image by ``pad`` (edge replicate) and crop back at a random offset,
    independently per window element. Modifies ``keys`` in place (``[*lead, C, H, W]`` images)."""

    def __init__(self, pad: int = 4, keys: tuple[Key, ...] = (K.PIXELS,)) -> None:
        if pad < 0:
            raise ValueError("pad must be >= 0")
        self.pad = pad
        self.keys = tuple(as_key(k) for k in keys)
        self.requires = requirements(*self.keys)
        self.provides = self.keys

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        out = Composite()
        for k in self.keys:
            leaf = available[k]
            if len(leaf.shape) != 3:
                raise ValueError(f"{key_str(k)} must be a [C, H, W] image, got shape {tuple(leaf.shape)}")
            out = out.set(k, leaf)
        return out

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        for k in self.keys:
            batch.set(k, random_shift(batch.get(k), self.pad, ctx.rng))
        return batch


def random_shift(x: torch.Tensor, pad: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Pad by replication, then crop back at a random offset per image (shifts drawn from ``generator``)."""
    if pad == 0:
        return x
    lead, (c, h, w) = x.shape[:-3], x.shape[-3:]
    flat = x.reshape(-1, c, h, w)
    n = flat.shape[0]
    padded = torch.nn.functional.pad(flat.float(), (pad, pad, pad, pad), mode="replicate")
    gdev = generator.device if generator is not None else x.device
    sy = torch.randint(0, 2 * pad + 1, (n,), generator=generator, device=gdev).to(x.device)
    sx = torch.randint(0, 2 * pad + 1, (n,), generator=generator, device=gdev).to(x.device)
    rows = (sy[:, None] + torch.arange(h, device=x.device))[:, :, None]  # [n, h, 1]
    cols = (sx[:, None] + torch.arange(w, device=x.device))[:, None, :]  # [n, 1, w]
    out = padded[torch.arange(n, device=x.device)[:, None, None], :, rows, cols]  # [n, h, w, c]
    return out.permute(0, 3, 1, 2).to(x.dtype).reshape(*lead, c, h, w)


class NormalizeAdvantage(Step):
    """Normalises ``key`` in place to zero mean and unit standard deviation over the positions that may contribute
    to losses. PPO runs it per minibatch (a stage after the rollout stages, 05 §4.1)."""

    def __init__(self, key: Key = "target/advantage", eps: float = 1e-8) -> None:
        self.key, self.eps = as_key(key), eps
        self.requires = requirements(self.key)
        self.provides = (self.key,)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return Composite().set(self.key, available[self.key])

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        x = batch.get(self.key)
        mask = loss_mask(batch, ctx.layout)
        n = mask.sum().clamp(min=1)
        mean = (x * mask).sum() / n
        var = ((x - mean) ** 2 * mask).sum() / (n - 1).clamp(min=1)
        batch.set(self.key, torch.where(mask, (x - mean) / (var.sqrt() + self.eps), x))
        return batch


class LifeLossTerminal(Step):
    """Marks records where ``lives`` dropped (against the previous record of the same episode) as ``terminated``,
    in place, so returns and advantages stop at a life loss while the env plays whole games. This is the learning
    side of the reference Atari setups (``EpisodicLifeEnv`` in baselines/CleanRL, ``terminal_on_life_loss`` in
    Dopamine); episode returns stay full-game scores. The record keeps its action: the next life starts there."""

    def __init__(self, lives_key: Key = "signals/lives") -> None:
        self.lives_key = as_key(lives_key)
        self.requires = requirements(self.lives_key, K.TERMINATED, K.IS_INIT, K.MASK_OBSERVED)
        self.provides = (K.TERMINATED,)
        self.context = 1

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return Composite().set(K.TERMINATED, available[K.TERMINATED])

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        lives = batch.get(self.lives_key).float()
        prev = torch.cat([lives[..., :1], lives[..., :-1]], dim=-1)
        prev_ok = torch.cat(
            [torch.zeros_like(lives[..., :1], dtype=torch.bool), batch.get(K.MASK_OBSERVED)[..., :-1].bool()], -1
        )
        lost = (lives < prev) & prev_ok & ~batch.get(K.IS_INIT).bool()
        batch.set(K.TERMINATED, batch.get(K.TERMINATED).bool() | lost)
        return batch


#: how ``action_features`` encodes one action field: ``(key, "categorical", (n,))``, ``(key, "multi", nvec)``
#: or ``(key, "value", shape)``; plain data, so steps holding it copy and pickle cheaply
ActionLayout = list[tuple[NormKey, str, tuple[int, ...]]]


def action_layout(action_spec: Composite) -> ActionLayout:
    out: ActionLayout = []
    for k, leaf in action_spec.leaves():
        if isinstance(leaf, Categorical):
            out.append((k, "categorical", (leaf.n,)))
        elif isinstance(leaf, MultiCategorical):
            out.append((k, "multi", tuple(leaf.nvec)))
        else:
            out.append((k, "value", tuple(leaf.shape)))
    return out


def action_features(action: TensorDict, layout: Sequence[tuple[NormKey, str, tuple[int, ...]]]) -> Tensor:
    """``action/*`` as one float vector per position: categorical fields one-hot, multi-categorical fields one-hot
    per factor, other fields as their values (flattened)."""
    parts = []
    for k, kind, dims in layout:
        v = action.get(k)
        if kind == "categorical":
            parts.append(nn.functional.one_hot(v.long().clamp(0, dims[0] - 1), dims[0]).float())
        elif kind == "multi":
            parts += [nn.functional.one_hot(v[..., i].long(), n).float() for i, n in enumerate(dims)]
        else:
            parts.append(v.float().flatten(v.ndim - len(dims)))
    return torch.cat(parts, -1)


def action_size(layout: Sequence[tuple[NormKey, str, tuple[int, ...]]]) -> int:
    return sum(sum(dims) if kind != "value" else int(torch.Size(dims).numel()) for _, kind, dims in layout)


class PreviousAction(Step):
    """``key`` (default ``obs/prev_action``): the action taken at the record before, as features
    (``action_features``); zeros at an episode start and where the window has no earlier record. Recurrent world
    models condition their next state on it. Mark it ``acting: true``: the actor keeps each decision in its history
    (04 §4.1), so acting and learning see the same input."""

    def __init__(self, key: Key = "obs/prev_action") -> None:
        self.key = as_key(key)
        self.requires = requirements(K.ACTION, K.IS_INIT, K.MASK_OBSERVED)
        self.context = 1
        self.fields: ActionLayout = []

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (self.key,)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        sub = available[K.ACTION]
        assert isinstance(sub, Composite)
        self.fields = action_layout(sub)
        return Composite().set(self.key, Unbounded((action_size(self.fields),), meta=Meta(provenance="derived")))

    def __call__(self, batch: TensorDict, ctx: StepContext) -> TensorDict:
        feats = action_features(batch.get(K.ACTION), self.fields)
        prev = torch.zeros_like(feats)
        prev[:, 1:] = feats[:, :-1]
        keep = ~batch.get(K.IS_INIT).bool()
        keep[:, 1:] &= batch.get(K.MASK_OBSERVED).bool()[:, :-1]
        keep[:, 0] = False
        batch.set(self.key, prev * keep.unsqueeze(-1))
        return batch
