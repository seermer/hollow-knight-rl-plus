"""``losses`` steps: write ``loss/<name>`` (spec 05 §8)."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str
from ..core.learning import LearnerContext, ModelInfo, Step, loss_mask, masked_mean, requirements
from ..core.specs import Categorical, Composite, Unbounded


class CategoricalTDLoss(Step):
    """Cross-entropy between the projected target and the online distribution of the taken action.

    Writes ``loss/<name>`` and a per-position priority signal (``priority_key``, the
    cross-entropy) for prioritized replay. With ``use_is_weights`` positions are weighted by
    ``info/priority_weight``.
    """

    def __init__(
        self,
        logits_key: Key = "pred/q_logits",
        target_key: Key = "target/probs",
        action_key: Key = "action/index",
        priority_key: Key = "aux/td_error",
        use_is_weights: bool = True,
    ) -> None:
        self.logits_key, self.target_key, self.action_key, self.priority_key = map(
            as_key, (logits_key, target_key, action_key, priority_key)
        )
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
        ce = -(batch.get(self.target_key) * chosen.log_softmax(-1)).sum(-1)  # [B, T]
        mask = loss_mask(batch, ctx.layout)
        weight = batch.get(K.INFO_PRIORITY_WEIGHT) if self.use_is_weights else None
        ctx.scalars.set(("loss", self.name), masked_mean(ce, mask, weight))
        batch.set(self.priority_key, torch.where(mask, ce.detach(), 0.0))
        return batch
