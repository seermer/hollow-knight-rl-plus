"""``targets`` steps: no-grad bootstrap targets (spec 05 §8)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str
from ..core.learning import LearnerContext, ModelInfo, Step, requirements
from ..core.specs import Bounded, Composite, Unbounded
from ..ops.distributional import project_categorical
from ..ops.returns import gather_time
from .forward import run_on_positions


class CategoricalTarget(Step):
    """C51 target ``Φ(r + γᵐ Z(obs[t+m], a*))`` from the ``bootstrap/*`` keys (01 §4.2).

    ``a*`` is the greedy action of the target network, or of the online network with
    ``double=True``. Reads ``obs_key`` at ``t + bootstrap/offset``; its reach is taken from
    the bound of the ``bootstrap/offset`` spec. The support comes from the head's output spec.
    """

    def __init__(
        self,
        modules: Sequence[str] = ("encoder", "q_head"),
        double: bool = True,
        obs_key: Key = K.PIXELS,
        logits_key: Key = "pred/q_logits",
        q_key: Key = "pred/q",
        out_key: Key = "target/probs",
    ) -> None:
        self.net = tuple(modules)
        self.double = double
        self.obs_key, self.logits_key, self.q_key, self.out_key = map(as_key, (obs_key, logits_key, q_key, out_key))
        self.requires = requirements(self.obs_key, K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET)
        self.optional = requirements(K.MASK_ACTION)  # greedy action at the bootstrap record is a legal one
        self.provides = (self.out_key,)
        self.target_modules = self.net
        self.modules = self.net if double else ()

    def reach_of(self, key: NormKey, available: Composite) -> tuple[int, int]:
        if key not in (self.obs_key, K.MASK_ACTION):
            return 0, 0
        offset = available[K.BOOTSTRAP_OFFSET]
        if not isinstance(offset, Bounded):
            raise TypeError(f"{key_str(K.BOOTSTRAP_OFFSET)} must be Bounded to derive how far ahead to read")
        return 0, int(offset.bounds()[1].max())

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        out = model.describe(self.net, available)
        logits = out[self.logits_key]
        support = logits.meta.extra.get("support")
        if support is None:
            raise ValueError(f"{key_str(self.logits_key)} has no 'support' in its spec metadata")
        v_min, v_max, atoms = support
        if logits.shape[-1] != atoms:
            raise ValueError(f"{key_str(self.logits_key)} has {logits.shape[-1]} atoms, support says {atoms}")
        if self.q_key not in out:
            raise ValueError(f"modules {list(self.net)} do not write {key_str(self.q_key)}")
        self.support = torch.linspace(v_min, v_max, atoms)
        return Composite().set(self.out_key, Unbounded((atoms,)))

    @torch.no_grad()
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        offset = batch.get(K.BOOTSTRAP_OFFSET)
        nxt = TensorDict({self.obs_key: gather_time(batch.get(self.obs_key), offset)}, batch_size=batch.batch_size)
        keys = (self.obs_key,)
        target = run_on_positions(nxt, ctx, keys, lambda td: ctx.targets.run(td, self.net), "trained")
        logits = target.get(self.logits_key)
        if self.double:
            online = run_on_positions(nxt, ctx, keys, lambda td: ctx.model.run(td, self.net), "trained")
            q = online.get(self.q_key)
        else:
            q = target.get(self.q_key)
        legal = batch.get(K.MASK_ACTION, None)
        if legal is not None:  # the bootstrap record's legal actions
            q = q.masked_fill(~gather_time(legal.bool(), offset), float("-inf"))
        greedy = q.argmax(-1)
        probs = logits.softmax(-1).gather(-2, greedy[..., None, None].expand(*greedy.shape, 1, logits.shape[-1]))
        projected = project_categorical(
            probs.squeeze(-2),
            self.support.to(logits.device),
            batch.get(K.BOOTSTRAP_REWARD),
            batch.get(K.BOOTSTRAP_DISCOUNT),
        )
        batch.set(self.out_key, projected)
        return batch
