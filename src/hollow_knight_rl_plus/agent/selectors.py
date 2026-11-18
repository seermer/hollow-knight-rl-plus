"""Action selectors: model outputs → ``action/*`` and ``behavior/*`` (spec 04 §3)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from tensordict import TensorDict
from torch import Tensor

from ..core import keys as K
from ..core.counters import CounterSnapshot
from ..core.keys import Key, NormKey, as_key
from ..core.specs import Categorical, Composite, Unbounded
from .distributions import Policy, default_policy
from .schedules import ScalarSchedule, as_schedule


@dataclass(kw_only=True)
class ActorContext:
    counters: CounterSnapshot
    action_spec: Composite
    rng: torch.Generator = field(default_factory=torch.Generator)


class ActionSelector:
    """Base selector. ``requires`` are read from the acting batch; output holds ``action/*`` and ``behavior/*``.

    ``behavior_spec`` declares the ``behavior/*`` keys the selector writes (besides ``behavior/policy_version``,
    which the actor adds), so every record of a run can carry the same keys whichever selector a phase uses.
    """

    requires: tuple[NormKey, ...] = ()
    optional: tuple[NormKey, ...] = (K.MASK_ACTION,)  # read when the env provides it
    behavior_spec: Composite = Composite()

    def __call__(self, td: TensorDict, ctx: ActorContext) -> TensorDict:
        raise NotImplementedError

    def compatible(self, action_spec: Composite) -> bool:
        return True


def _single_categorical(action_spec: Composite, action_key: NormKey) -> Categorical | None:
    spec = action_spec.get(action_key[1:]) if action_key[0] == "action" else None
    return spec if isinstance(spec, Categorical) else None


def _legal(td: TensorDict, n: int) -> Tensor | None:
    mask = td.get(K.MASK_ACTION, None)
    if mask is None:
        return None
    if mask.shape[-1] != n:
        raise ValueError(f"mask/action has {mask.shape[-1]} entries for {n} actions")
    return mask.bool()


class Greedy(ActionSelector):
    """argmax of ``q_key`` over legal actions (``mask/action`` if present)."""

    def __init__(self, q_key: Key = "pred/q", action_key: Key = "action/index") -> None:
        self.q_key, self.action_key = as_key(q_key), as_key(action_key)
        self.requires = (self.q_key,)

    def compatible(self, action_spec: Composite) -> bool:
        """One categorical field and nothing else: a Q value per action cannot choose other fields (00 §4)."""
        only = len(list(action_spec.leaves())) == 1
        return only and _single_categorical(action_spec, self.action_key) is not None

    def greedy(self, td: TensorDict) -> Tensor:
        q = td.get(self.q_key)
        legal = _legal(td, q.shape[-1])
        if legal is not None:
            q = q.masked_fill(~legal, float("-inf"))
        return q.argmax(-1)

    def __call__(self, td: TensorDict, ctx: ActorContext) -> TensorDict:
        return TensorDict({self.action_key: self.greedy(td)}, batch_size=td.batch_size)


class EpsilonGreedy(Greedy):
    """Greedy with probability ``1 - ε``, else uniform over legal actions; writes ``behavior/epsilon``."""

    def __init__(
        self, epsilon: float | ScalarSchedule, q_key: Key = "pred/q", action_key: Key = "action/index"
    ) -> None:
        super().__init__(q_key, action_key)
        self.epsilon = as_schedule(epsilon)
        self.behavior_spec = Composite().set(("behavior", "epsilon"), Unbounded())

    def __call__(self, td: TensorDict, ctx: ActorContext) -> TensorDict:
        eps = self.epsilon(ctx.counters)
        greedy = self.greedy(td)
        spec = _single_categorical(ctx.action_spec, self.action_key)
        assert spec is not None
        random = spec.rand(td.batch_size, generator=ctx.rng, mask=_legal(td, spec.n)).to(greedy.device)
        explore = torch.rand(td.batch_size, generator=ctx.rng).to(greedy.device) < eps
        out = torch.where(explore, random, greedy)
        return TensorDict(
            {self.action_key: out, ("behavior", "epsilon"): torch.full(td.batch_size, eps)}, batch_size=td.batch_size
        )


class Uniform(ActionSelector):
    """Uniform random actions from the action spec (warm-up). ``mask/action`` restricts the first categorical
    field (the action type of a hybrid action; the env's mask is over that field)."""

    def __call__(self, td: TensorDict, ctx: ActorContext) -> TensorDict:
        out = TensorDict({}, batch_size=td.batch_size)
        masked = False
        for k, spec in ctx.action_spec.leaves():
            mask = None
            if isinstance(spec, Categorical) and not masked:
                mask, masked = _legal(td, spec.n), True
            out.set((*K.ACTION, *k), spec.rand(td.batch_size, generator=ctx.rng, mask=mask))
        return out


class Sample(ActionSelector):
    """Samples the policy over legal actions; writes ``behavior/log_prob``, which on-policy losses compare against
    (05 §4.1). With ``mode=True`` takes the most likely action instead (the log probability is still that
    action's). ``dist`` is the policy (04 §2; the builder passes ``model.dist`` when the config sets one); without
    it, one categorical field ``action_key`` from ``logits_key``."""

    def __init__(
        self,
        logits_key: Key = "pred/logits",
        action_key: Key = "action/index",
        mode: bool = False,
        dist: Policy | None = None,
    ) -> None:
        self.dist = default_policy(dist, logits_key, action_key)
        self.mode = mode
        self.requires = self.dist.requires
        self.optional = tuple(dict.fromkeys((*self.dist.optional, K.MASK_ACTION)))
        self.behavior_spec = Composite().set(K.BEHAVIOR_LOG_PROB, Unbounded())

    def compatible(self, action_spec: Composite) -> bool:
        return self.dist.compatible(action_spec)

    def __call__(self, td: TensorDict, ctx: ActorContext) -> TensorDict:
        dist = self.dist(td)
        action = dist.mode() if self.mode else dist.sample(ctx.rng)
        out = TensorDict({K.ACTION: action}, batch_size=td.batch_size)
        out.set(K.BEHAVIOR_LOG_PROB, dist.log_prob(action))
        return out
