"""``losses`` steps: write ``loss/<name>`` (spec 05 §8)."""

from __future__ import annotations

from typing import Literal

import torch
from tensordict import TensorDict
from torch import Tensor

from ..agent.distributions import Policy, default_policy
from ..agent.schedules import ScalarSchedule, as_schedule
from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str
from ..core.learning import LearnerContext, ModelInfo, Step, loss_mask, masked_mean, requirements
from ..core.specs import Categorical, Composite, Unbounded


class CategoricalTDLoss(Step):
    """Cross-entropy between the projected target and the online distribution of the taken action.

    Writes ``loss/<name>`` and a per-position priority signal (``priority_key``) for replay.
    ``priority="kl"`` subtracts the target entropy, as in Rainbow's replay rule. The optimization
    loss uses cross-entropy in either case. With ``use_is_weights`` positions are weighted by
    ``info/priority_weight``.
    """

    def __init__(
        self,
        logits_key: Key = "pred/q_logits",
        target_key: Key = "target/probs",
        action_key: Key = "action/index",
        priority_key: Key = "aux/td_error",
        use_is_weights: bool = True,
        priority: Literal["cross_entropy", "kl"] = "cross_entropy",
    ) -> None:
        self.logits_key, self.target_key, self.action_key, self.priority_key = map(
            as_key, (logits_key, target_key, action_key, priority_key)
        )
        if priority not in ("cross_entropy", "kl"):
            raise ValueError(f"unknown replay priority {priority!r}")
        self.priority = priority
        self.use_is_weights = use_is_weights
        keys: list[NormKey] = [self.logits_key, self.target_key, self.action_key]
        if use_is_weights:
            keys.append(K.INFO_PRIORITY_WEIGHT)
        self.requires = requirements(*keys)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), self.priority_key)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        action, logits = available[self.action_key], available[self.logits_key]
        if not isinstance(action, Categorical):
            raise TypeError(f"{key_str(self.action_key)} must be Categorical, got {action!r}")
        if len(logits.shape) != 2 or logits.shape[0] != action.n:
            raise ValueError(
                f"{key_str(self.logits_key)} has shape {tuple(logits.shape)}; expected "
                f"[{action.n} actions, atoms] to match {key_str(self.action_key)}"
            )
        return Composite().set(("loss", self.name), Unbounded()).set(self.priority_key, Unbounded())

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        logits = batch.get(self.logits_key)  # [B, T, A, atoms]
        action = batch.get(self.action_key).long()
        chosen = logits.gather(-2, action[..., None, None].expand(*action.shape, 1, logits.shape[-1])).squeeze(-2)
        target = batch.get(self.target_key)
        ce = -(target * chosen.log_softmax(-1)).sum(-1)  # [B, T]
        mask = loss_mask(batch, ctx.layout)
        weight = batch.get(K.INFO_PRIORITY_WEIGHT) if self.use_is_weights else None
        ctx.scalars.set(("loss", self.name), masked_mean(ce, mask, weight))
        priority = ce.detach()
        if self.priority == "kl":
            target = target.detach()
            priority = (priority + target.xlogy(target).sum(-1)).clamp_min(0)
        batch.set(self.priority_key, torch.where(mask, priority, 0.0))
        return batch


def _check_policy(available: Composite, logits_key: NormKey, action_key: NormKey) -> None:
    """Value-based checks (``CQLPenalty``): one categorical action field with matching ``[n]`` values."""
    action, logits = available[action_key], available[logits_key]
    if not isinstance(action, Categorical):
        raise TypeError(f"{key_str(action_key)} must be Categorical, got {action!r}")
    if tuple(logits.shape) != (action.n,):
        raise ValueError(f"{key_str(logits_key)} has shape {tuple(logits.shape)}; expected [{action.n}] logits")


class _PolicyStep(Step):
    """A step that reads the policy through its distribution (04 §2): ``dist`` (``model.dist`` when the config sets
    one), else one categorical field ``action_key`` from ``logits_key``."""

    def _init_policy(self, dist: Policy | None, logits_key: Key, action_key: Key, *extra: Key) -> None:
        self.dist = default_policy(dist, logits_key, action_key)
        self.requires = requirements(*self.dist.requires, *self.dist.action_keys, *extra)
        self.optional = requirements(*self.dist.optional, K.MASK_ACTION)

    def _check(self, available: Composite) -> None:
        try:
            self.dist.check(available)
        except (KeyError, TypeError, ValueError) as e:
            raise type(e)(f"{type(self).__name__}: {e}") from e


class ClippedSurrogate(_PolicyStep):
    """PPO's clipped policy objective (Schulman et al. 2017) against ``behavior/log_prob``, the probability the
    actor stored (05 §4.1). ``clip`` is a constant or a schedule over counters. Also reports ``approx_kl``
    (the ``(r - 1) - log r`` estimator) and ``clip_fraction``."""

    def __init__(
        self,
        clip: float | ScalarSchedule = 0.1,
        logits_key: Key = "pred/logits",
        action_key: Key = "action/index",
        advantage_key: Key = "target/advantage",
        dist: Policy | None = None,
    ) -> None:
        self.clip = as_schedule(clip)
        self.advantage_key = as_key(advantage_key)
        self._init_policy(dist, logits_key, action_key, self.advantage_key, K.BEHAVIOR_LOG_PROB)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "approx_kl"), ("metric", self.name, "clip_fraction"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        self._check(available)
        return (
            Composite()
            .set(("loss", self.name), Unbounded())
            .set(("metric", self.name, "approx_kl"), Unbounded())
            .set(("metric", self.name, "clip_fraction"), Unbounded())
        )

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        new = self.dist(batch).log_prob(batch.get(K.ACTION))
        log_ratio = new - batch.get(K.BEHAVIOR_LOG_PROB)
        ratio = log_ratio.exp()
        adv = batch.get(self.advantage_key)
        c = float(self.clip(ctx.counters))
        objective = torch.minimum(ratio * adv, ratio.clamp(1 - c, 1 + c) * adv)
        mask = loss_mask(batch, ctx.layout)
        ctx.scalars.set(("loss", self.name), -masked_mean(objective, mask))
        with torch.no_grad():
            ctx.scalars.set(("metric", self.name, "approx_kl"), masked_mean((ratio - 1) - log_ratio, mask))
            ctx.scalars.set(("metric", self.name, "clip_fraction"), masked_mean(((ratio - 1).abs() > c).float(), mask))
        return batch


class ValueLoss(Step):
    """``0.5 (V - R)^2`` against ``target/return``; with ``clip``, the larger of that and the error of the value
    clipped to within ``clip`` of the value stored before the update (``old_key``), as PPO implementations do."""

    def __init__(
        self,
        clip: float | None = None,
        value_key: Key = "pred/value",
        return_key: Key = "target/return",
        old_key: Key = "aux/value_old",
    ) -> None:
        self.clip_range = clip
        self.value_key, self.return_key, self.old_key = map(as_key, (value_key, return_key, old_key))
        keys = [self.value_key, self.return_key] + ([self.old_key] if clip is not None else [])
        self.requires = requirements(*keys)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name),)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        if len(available[self.value_key].shape) != 0:
            raise ValueError(f"{key_str(self.value_key)} must be a scalar per position")
        return Composite().set(("loss", self.name), Unbounded())

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        v, ret = batch.get(self.value_key), batch.get(self.return_key)
        err: Tensor = (v - ret) ** 2
        if self.clip_range is not None:
            old = batch.get(self.old_key)
            clipped = old + (v - old).clamp(-self.clip_range, self.clip_range)
            err = torch.maximum(err, (clipped - ret) ** 2)
        ctx.scalars.set(("loss", self.name), 0.5 * masked_mean(err, loss_mask(batch, ctx.layout)))
        return batch


class EntropyBonus(_PolicyStep):
    """``loss/<name> = -entropy`` of the policy (weight it in the optimize rule, e.g. 0.01)."""

    def __init__(self, logits_key: Key = "pred/logits", dist: Policy | None = None) -> None:
        self._init_policy(dist, logits_key, "action/index")
        self.requires = requirements(*self.dist.requires)
        self._explicit = dist is not None

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "entropy"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        if self._explicit:
            self._check(available)
        return Composite().set(("loss", self.name), Unbounded()).set(("metric", self.name, "entropy"), Unbounded())

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        entropy = masked_mean(self.dist(batch).entropy(), loss_mask(batch, ctx.layout))
        ctx.scalars.set(("loss", self.name), -entropy)
        ctx.scalars.set(("metric", self.name, "entropy"), entropy.detach())
        return batch


class BehaviorCloning(_PolicyStep):
    """Cross-entropy of the policy's logits against the recorded action (``loss/<name>``): imitation of
    demonstrations or of any recorded behaviour. Positions without a real action are masked by the source."""

    def __init__(
        self, logits_key: Key = "pred/logits", action_key: Key = "action/index", dist: Policy | None = None
    ) -> None:
        self._init_policy(dist, logits_key, action_key)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "accuracy"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        self._check(available)
        return Composite().set(("loss", self.name), Unbounded()).set(("metric", self.name, "accuracy"), Unbounded())

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        dist = self.dist(batch)
        action = batch.get(K.ACTION)
        mask = loss_mask(batch, ctx.layout)
        ctx.scalars.set(("loss", self.name), -masked_mean(dist.log_prob(action), mask))
        with torch.no_grad():  # accuracy over the categorical fields (a bounded one is never exactly equal)
            mode = dist.mode()
            fields = [f for f, d in dist.fields.items() if not d.branch_value] or list(dist.fields)
            hit = torch.stack([mode[f] == action[f] for f in fields]).all(0)
            ctx.scalars.set(("metric", self.name, "accuracy"), masked_mean(hit.float(), mask))
        return batch


class CQLPenalty(Step):
    """Conservative Q-learning's regulariser for discrete actions (Kumar et al. 2020):
    ``alpha * (logsumexp_a Q(s, a) - Q(s, a_data))``, which pushes down actions the data does not take. Added to a
    value-based program's losses (``trick/cql``); reads the online ``pred/q`` and the recorded action."""

    def __init__(self, alpha: float = 1.0, q_key: Key = "pred/q", action_key: Key = "action/index") -> None:
        self.alpha = alpha
        self.q_key, self.action_key = as_key(q_key), as_key(action_key)
        self.requires = requirements(self.q_key, self.action_key)
        self.optional = requirements(K.MASK_ACTION)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "gap"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        _check_policy(available, self.q_key, self.action_key)
        return Composite().set(("loss", self.name), Unbounded()).set(("metric", self.name, "gap"), Unbounded())

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        q = batch.get(self.q_key)
        legal = batch.get(K.MASK_ACTION, None)
        if legal is not None:
            q_all = q.masked_fill(~legal.bool(), torch.finfo(q.dtype).min)
        else:
            q_all = q
        data = q.gather(-1, batch.get(self.action_key).long()[..., None]).squeeze(-1)
        gap = masked_mean(q_all.logsumexp(-1) - data, loss_mask(batch, ctx.layout))
        ctx.scalars.set(("loss", self.name), self.alpha * gap)
        ctx.scalars.set(("metric", self.name, "gap"), gap.detach())
        return batch
