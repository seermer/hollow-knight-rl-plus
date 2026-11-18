"""Model-based learning (spec 00 §4, 05 §1, 03 §2): world-model losses, imagined rollouts, actor-critic steps.

Two programs share one model, in the style of DreamerV3 (Hafner et al. 2023):

- ``world_model`` samples replay windows, unrolls the encoder and the ``LatentDynamics`` core over them
  (``SequenceForward``), runs the decoder, reward and continuation heads on the features, and learns from
  ``ReconstructionLoss``, ``PredictionLoss`` (reward), ``ContinueLoss`` and ``LatentKL``.
- ``behavior`` samples an ``ImaginationSource``: starting from posterior states of replay windows, the current
  policy acts inside the world model for ``horizon`` steps. Its rows are ordinary windows (``[B, H + 1]``, the same
  key names as records plus ``info/imagined`` and ``info/continue``), so the actor-critic steps are ordinary steps:
  ``LambdaReturn`` targets, ``PolicyGradient`` (REINFORCE with return normalisation), ``ValueLoss``,
  ``EntropyBonus``.

Imagination runs without gradient into the world model, as DreamerV3 does for discrete actions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor

from ..agent.distributions import Policy, default_policy
from ..agent.schedules import ScalarSchedule, as_schedule
from ..core import keys as K
from ..core.data import Buffer, SampleRequest
from ..core.keys import Key, NormKey, as_key, key_str, loss_mask_key
from ..core.learning import LearnerContext, ModelInfo, Step, loss_mask, masked_mean, requirements
from ..core.specs import Binary, Composite, Unbounded
from .forward import unroll
from .prepare import action_features, action_layout

IMAGINED: NormKey = ("info", "imagined")
CONTINUE: NormKey = ("info", "continue")


def _loss_spec(name: str, *metrics: str) -> Composite:
    spec = Composite().set(("loss", name), Unbounded())
    for m in metrics:
        spec = spec.set(("metric", name, m), Unbounded())
    return spec


# --- world-model losses --------------------------------------------------------------------------


class ReconstructionLoss(Step):
    """Squared error of the decoded observation against the observed one, summed over its elements (``uint8``
    pixels are scaled to ``[0, 1]``)."""

    def __init__(self, pred_key: Key = "pred/recon", target_key: Key = "obs/pixels") -> None:
        self.pred_key, self.target_key = as_key(pred_key), as_key(target_key)
        self.requires = requirements(self.pred_key, self.target_key)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name),)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        pred, target = available[self.pred_key], available[self.target_key]
        if tuple(pred.shape) != tuple(target.shape):
            raise ValueError(f"{key_str(self.pred_key)} {tuple(pred.shape)} must match {key_str(self.target_key)}")
        return _loss_spec(self.name)

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        pred, target = batch.get(self.pred_key), batch.get(self.target_key)
        target = target.float() / 255.0 if target.dtype == torch.uint8 else target.float()
        err = (pred - target).pow(2).flatten(2).sum(-1)
        ctx.scalars.set(("loss", self.name), masked_mean(err, loss_mask(batch, ctx.layout)))
        return batch


class PredictionLoss(Step):
    """``0.5 (pred - target)^2`` for a scalar per position, e.g. the reward that arrived with each record."""

    def __init__(self, pred_key: Key = "pred/reward", target_key: Key = "reward") -> None:
        self.pred_key, self.target_key = as_key(pred_key), as_key(target_key)
        self.requires = requirements(self.pred_key, self.target_key)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name),)

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return _loss_spec(self.name)

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        err = 0.5 * (batch.get(self.pred_key) - batch.get(self.target_key).float()).pow(2)
        ctx.scalars.set(("loss", self.name), masked_mean(err, loss_mask(batch, ctx.layout)))
        return batch


class ContinueLoss(Step):
    """Binary cross-entropy of a continuation logit against "the episode goes on" (not ``terminated``); a
    truncated record still continues."""

    def __init__(self, logit_key: Key = "pred/continue") -> None:
        self.logit_key = as_key(logit_key)
        self.requires = requirements(self.logit_key, K.TERMINATED)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "accuracy"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return _loss_spec(self.name, "accuracy")

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        logit, target = batch.get(self.logit_key), (~batch.get(K.TERMINATED).bool()).float()
        mask = loss_mask(batch, ctx.layout)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, target, reduction="none")
        ctx.scalars.set(("loss", self.name), masked_mean(bce, mask))
        with torch.no_grad():
            ctx.scalars.set(
                ("metric", self.name, "accuracy"), masked_mean(((logit > 0).float() == target).float(), mask)
            )
        return batch


def categorical_kl(p_logits: Tensor, q_logits: Tensor) -> Tensor:
    """``KL(p || q)`` of categorical variables over the last dim, summed over the one before: ``[..., S, C] -> [...]``."""
    p_log, q_log = p_logits.log_softmax(-1), q_logits.log_softmax(-1)
    return (p_log.exp() * (p_log - q_log)).sum(-1).sum(-1)


class LatentKL(Step):
    """DreamerV3's KL terms between the posterior and the prior of the latent state, with free bits:
    ``dyn · max(free, KL(sg(post) || prior)) + rep · max(free, KL(post || sg(prior)))``. The first trains the prior
    to predict, the second keeps the posterior predictable."""

    def __init__(
        self,
        post_key: Key = "pred/post_logits",
        prior_key: Key = "pred/prior_logits",
        dyn: float = 0.5,
        rep: float = 0.1,
        free: float = 1.0,
    ) -> None:
        self.post_key, self.prior_key = as_key(post_key), as_key(prior_key)
        self.dyn, self.rep, self.free = dyn, rep, free
        self.requires = requirements(self.post_key, self.prior_key)

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "kl"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        if tuple(available[self.post_key].shape) != tuple(available[self.prior_key].shape):
            raise ValueError("posterior and prior logits must have the same shape")
        return _loss_spec(self.name, "kl")

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        post, prior = batch.get(self.post_key), batch.get(self.prior_key)
        dyn = categorical_kl(post.detach(), prior)
        rep = categorical_kl(post, prior.detach())
        loss = self.dyn * dyn.clamp(min=self.free) + self.rep * rep.clamp(min=self.free)
        mask = loss_mask(batch, ctx.layout)
        ctx.scalars.set(("loss", self.name), masked_mean(loss, mask))
        ctx.scalars.set(("metric", self.name, "kl"), masked_mean(dyn.detach(), mask))
        return batch


# --- actor-critic on imagined rollouts ----------------------------------------------------------


class LambdaReturn(Step):
    """TD(λ) returns over a window (05 §8): ``R_t = r_{t+1} + γ c_{t+1} ((1 - λ) v_{t+1} + λ R_{t+1})``, with
    ``R = v`` at the last position. ``c`` is ``continue_key`` (a continuation probability, as an
    ``ImaginationSource`` writes) or, without it, ``1 - terminated``. Writes ``return_key`` and ``advantage_key``
    (``R - v``); the last position has no return of its own (``mask/loss/<name>`` false there)."""

    def __init__(
        self,
        gamma: float = 0.997,
        lam: float = 0.95,
        value_key: Key = "pred/value",
        continue_key: Key | None = CONTINUE,
        return_key: Key = "target/return",
        advantage_key: Key = "target/advantage",
    ) -> None:
        self.gamma, self.lam = gamma, lam
        self.value_key, self.return_key, self.advantage_key = map(as_key, (value_key, return_key, advantage_key))
        self.continue_key = as_key(continue_key) if continue_key is not None else None
        self.requires = requirements(self.value_key, K.REWARD, K.TERMINATED)
        self.optional = requirements(*([self.continue_key] if self.continue_key is not None else []))
        self.lookahead = 1

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (self.return_key, self.advantage_key, loss_mask_key(self.name))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return (
            Composite()
            .set(self.return_key, Unbounded())
            .set(self.advantage_key, Unbounded())
            .set(loss_mask_key(self.name), Binary())
        )

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        value, reward = batch.get(self.value_key).detach(), batch.get(K.REWARD).float()
        cont = batch.get(self.continue_key, None) if self.continue_key is not None else None
        cont = (~batch.get(K.TERMINATED).bool()).float() if cont is None else cont.float()
        ret = torch.empty_like(value)
        ret[:, -1] = value[:, -1]
        for t in range(value.shape[1] - 2, -1, -1):
            nxt = (1 - self.lam) * value[:, t + 1] + self.lam * ret[:, t + 1]
            ret[:, t] = reward[:, t + 1] + self.gamma * cont[:, t + 1] * nxt
        has = torch.ones_like(value, dtype=torch.bool)
        has[:, -1] = False
        batch.set(self.return_key, ret)
        batch.set(self.advantage_key, (ret - value) * has)
        batch.set(loss_mask_key(self.name), has)
        return batch


class PolicyGradient(Step):
    """REINFORCE with a baseline: ``-log π(a | s) · A / max(1, S)``, where ``A`` is ``advantage_key`` and ``S`` a
    running estimate of the spread of returns (the 5th to 95th percentile, decayed by ``decay``; DreamerV3's
    return normalisation). ``normalize=False`` uses ``A`` as it is. Reads the policy through ``dist`` (04 §2)."""

    def __init__(
        self,
        advantage_key: Key = "target/advantage",
        return_key: Key = "target/return",
        logits_key: Key = "pred/logits",
        action_key: Key = "action/index",
        normalize: bool = True,
        decay: float | ScalarSchedule = 0.99,
        dist: Policy | None = None,
    ) -> None:
        self.dist = default_policy(dist, logits_key, action_key)
        self.advantage_key, self.return_key = as_key(advantage_key), as_key(return_key)
        self.normalize, self.decay = normalize, as_schedule(decay)
        self.requires = requirements(*self.dist.requires, *self.dist.action_keys, self.advantage_key, self.return_key)
        self.optional = requirements(*self.dist.optional, K.MASK_ACTION)
        self.scale: float | None = None

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (("loss", self.name), ("metric", self.name, "return_scale"))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        self.dist.check(available)
        return _loss_spec(self.name, "return_scale")

    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        mask = loss_mask(batch, ctx.layout)
        adv = batch.get(self.advantage_key).detach()
        if self.normalize:
            with torch.no_grad():
                ret = batch.get(self.return_key)[mask].float()
                if ret.numel() > 1:
                    spread = float(torch.quantile(ret, 0.95) - torch.quantile(ret, 0.05))
                    d = float(self.decay(ctx.counters))
                    self.scale = spread if self.scale is None else d * self.scale + (1 - d) * spread
            adv = adv / max(1.0, self.scale or 0.0)
        logp = self.dist(batch).log_prob(batch.get(K.ACTION))
        ctx.scalars.set(("loss", self.name), -masked_mean(logp * adv, mask))
        ctx.scalars.set(("metric", self.name, "return_scale"), torch.tensor(float(self.scale or 0.0)))
        return batch

    def state_dict(self) -> dict:
        return {"scale": self.scale}

    def load_state_dict(self, sd: dict) -> None:
        self.scale = sd.get("scale")


# --- imagination ---------------------------------------------------------------------------------


def _imagined_spec(feature: int, feature_key: NormKey, action: Composite) -> Composite:
    return (
        Composite()
        .set(feature_key, Unbounded((feature,)))
        .set(K.ACTION, action)
        .set(K.REWARD, Unbounded())
        .set(K.TERMINATED, Binary())
        .set(K.TRUNCATED, Binary())
        .set(K.VALID, Binary())
        .set(K.IS_INIT, Binary())
        .set(K.MASK_VALID_ACTION, Binary())
        .set(K.MASK_OBSERVED, Binary())
        .set(K.BEHAVIOR_LOG_PROB, Unbounded())
        .set(K.INFO_INDEX, Unbounded((), torch.int64))
        .set(CONTINUE, Unbounded())
        .set(IMAGINED, Binary())
    )


class ImaginationSource:
    """Rollouts of the current policy inside the world model (03 §2): ``[B, horizon + 1]`` windows.

    Each row starts from the posterior state after the last observed record of a replay window of
    ``start_window`` records (``encoder`` modules, then the ``dynamics`` core, unrolled like ``SequenceForward``).
    Then ``policy`` modules read ``feature_key`` and the policy (``dist``, else one categorical field from
    ``pred/logits``) picks an action; ``dynamics.imagine`` predicts the next state from it, and the ``reward`` and
    ``cont`` heads the reward that arrives with it and its continuation probability (``info/continue``, a sigmoid of
    the head's logit). Record alignment holds: the reward at position ``k`` is the result of the action at ``k - 1``.

    ``feature`` is the dynamics core's feature size; it is part of the spec, which is described from config before
    the model exists (07 §2), and checked against the core when the source is built.
    """

    def __init__(
        self,
        buffer: Buffer,
        model: Any,
        feature: int,
        horizon: int = 15,
        start_window: int = 8,
        encoder: Sequence[str] = ("wm_encoder",),
        dynamics: str = "wm_dynamics",
        policy: Sequence[str] = ("ac_policy",),
        reward: str = "wm_reward",
        cont: str = "wm_continue",
        feature_key: Key = "pred/feature",
        prev_action_key: Key = "obs/prev_action",
        dist: Policy | None = None,
    ) -> None:
        if horizon < 1 or start_window < 1:
            raise ValueError("ImaginationSource: horizon and start_window must be >= 1")
        self.buffer, self.model, self.horizon, self.start_window = buffer, model, horizon, start_window
        self.encoder, self.dynamics, self.policy = tuple(encoder), dynamics, tuple(policy)
        self.reward, self.cont = reward, cont
        self.feature_key, self.prev_action_key = as_key(feature_key), as_key(prev_action_key)
        action = buffer.spec[K.ACTION]
        assert isinstance(action, Composite)
        self.action_spec, self.fields = action, action_layout(action)
        self.dist = default_policy(dist, "pred/logits", "action/index")
        self.dist.bind(action)
        core = model.blocks[dynamics].module
        size = getattr(core, "feature_size", None)
        if size is not None and size != feature:
            raise ValueError(f"ImaginationSource: feature={feature}, but {dynamics} has feature size {size}")
        self.spec = _imagined_spec(feature, self.feature_key, action)

    @classmethod
    def describe(cls, cfg: Mapping[str, Any], env_spec: Composite, sources: Mapping[str, Composite]) -> Composite:
        action = env_spec[K.ACTION]
        assert isinstance(action, Composite)
        return _imagined_spec(int(cfg["feature"]), as_key(cfg.get("feature_key", "pred/feature")), action)

    def feedback(self, batch: TensorDict) -> None:
        pass  # imagined rows have no replay index

    def _starts(self, request: SampleRequest) -> tuple[Tensor, Tensor, Tensor]:
        model = self.model
        win = self.buffer.sample(
            SampleRequest(request.batch_size, self.start_window, device=request.device, counters=request.counters)
        )
        feats = action_features(win.get(K.ACTION), self.fields)
        prev = torch.zeros_like(feats)
        prev[:, 1:] = feats[:, :-1]
        observed = win.get(K.MASK_OBSERVED).bool()
        keep = ~win.get(K.IS_INIT).bool()
        keep[:, 1:] &= observed[:, :-1]
        keep[:, 0] = False
        win.set(self.prev_action_key, prev * keep.unsqueeze(-1))
        out = unroll(model, win, [*self.encoder, self.dynamics])
        b, t = observed.shape
        last = (observed * torch.arange(1, t + 1, device=observed.device)).argmax(1)  # last observed position
        rows = torch.arange(b, device=observed.device)
        h = out.get(("next_state", self.dynamics, "h"))[rows, last]
        z = out.get(("next_state", self.dynamics, "z"))[rows, last]
        return out.get(self.feature_key)[rows, last], h, z

    def _head(self, name: str, feature: Tensor) -> Tensor:
        block = self.model.blocks[name]
        td = TensorDict({self.feature_key: feature}, batch_size=feature.shape[:1])
        return block(td).get(as_key(block.out_keys[0]))

    @torch.no_grad()
    def sample(self, request: SampleRequest) -> TensorDict:
        h_len = self.horizon
        if request.window != h_len + 1:
            raise ValueError(
                f"ImaginationSource: the program asks for windows of {request.window}; horizon {h_len} gives "
                f"{h_len + 1} (set the program's trained: {h_len} with a one-step lookahead target)"
            )
        feature, h, z = self._starts(request)
        core = self.model.blocks[self.dynamics].module
        b = feature.shape[0]
        feats, actions, logps, rewards, conts = [], [], [], [torch.zeros(b, device=feature.device)], []
        conts.append(torch.ones(b, device=feature.device))
        for k in range(h_len + 1):
            td = self.model.run(TensorDict({self.feature_key: feature}, batch_size=[b]), self.policy)
            dist = self.dist(td)
            action = dist.sample()
            feats.append(feature)
            logps.append(dist.log_prob(action))
            if k == h_len:
                actions.append(self.action_spec.zero((b,), device=feature.device))
                break
            actions.append(action)
            feature, h, z = core.imagine(h, z, action_features(action, self.fields))
            rewards.append(self._head(self.reward, feature))
            conts.append(torch.sigmoid(self._head(self.cont, feature)))
        t = h_len + 1
        flags = torch.zeros(b, t, dtype=torch.bool, device=feature.device)
        valid_action = torch.ones(b, t, dtype=torch.bool, device=feature.device)
        valid_action[:, -1] = False
        is_init = flags.clone()
        is_init[:, 0] = True
        out = TensorDict(
            {
                self.feature_key: torch.stack(feats, 1),
                K.REWARD: torch.stack(rewards, 1),
                CONTINUE: torch.stack(conts, 1),
                K.BEHAVIOR_LOG_PROB: torch.stack(logps, 1),
                K.TERMINATED: flags,
                K.TRUNCATED: flags.clone(),
                K.VALID: ~flags,
                K.IS_INIT: is_init,
                K.MASK_VALID_ACTION: valid_action,
                K.MASK_OBSERVED: ~flags,
                IMAGINED: ~flags,
                K.INFO_INDEX: torch.full((b, t), -1, dtype=torch.int64, device=feature.device),
            },
            batch_size=[b, t],
            device=feature.device,
        )
        out.set(K.ACTION, TensorDict.stack(actions, 1).to(feature.device))
        return out
