"""``targets`` steps: no-grad bootstrap targets (spec 05 §8)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str, loss_mask_key
from ..core.learning import LearnerContext, ModelInfo, Step, requirements
from ..core.specs import Binary, Bounded, Composite, Unbounded
from ..ops.distributional import project_categorical
from ..ops.returns import gae, gather_time
from .forward import run_on_positions, unroll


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
        sequence: bool = False,
    ) -> None:
        self.net = tuple(modules)
        self.double = double
        self.sequence = sequence  # recurrent modules: unroll over the window, then read t + offset
        self.obs_key, self.logits_key, self.q_key, self.out_key = map(as_key, (obs_key, logits_key, q_key, out_key))
        self.requires = requirements(self.obs_key, K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET)
        self.optional = requirements(K.MASK_ACTION)  # greedy action at the bootstrap record is a legal one
        self.provides = (self.out_key,)
        self.target_modules = self.net
        self.modules = self.net if double else ()

    def bind(self, model: ModelInfo) -> None:
        if self.sequence:  # the unroll reads every input of the modules, plus the episode structure
            inputs, _ = model.io(self.net)
            self.requires = {
                **requirements(K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET),
                **{k: None for k in inputs},
                K.IS_INIT: None,
                K.MASK_OBSERVED: None,
            }

    def reach_of(self, key: NormKey, available: Composite) -> tuple[int, int]:
        sequence_input = self.sequence and key not in (K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET)
        if key not in (self.obs_key, K.MASK_ACTION) and not sequence_input:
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
        if self.sequence:
            target = unroll(ctx.model, batch, self.net, run=ctx.targets.run)
            logits = gather_time(target.get(self.logits_key), offset)
            source = unroll(ctx.model, batch, self.net) if self.double else target
            q = gather_time(source.get(self.q_key), offset)
        else:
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


class ComputeValues(Step):
    """Runs value modules without gradient on every observed position and stores the result as ``out_key``.

    For on-policy rollouts (05 §4.1) this runs once per rollout in the ``pre`` stage, with the weights that
    collected it; GAE and value clipping read the stored values. Positions are evaluated in chunks of ``chunk``
    so a long rollout does not have to fit through the network at once.
    """

    def __init__(
        self,
        modules: Sequence[str] = ("encoder", "value_head"),
        value_key: Key = "pred/value",
        out_key: Key = "aux/value_old",
        chunk: int = 1024,
    ) -> None:
        self.net = tuple(modules)
        self.modules = self.net
        self.value_key, self.out_key = as_key(value_key), as_key(out_key)
        self.chunk = chunk
        self.provides = (self.out_key,)

    def bind(self, model: ModelInfo) -> None:
        inputs, outputs = model.io(self.net)
        if self.value_key not in outputs:
            raise ValueError(f"modules {list(self.net)} do not write {key_str(self.value_key)}")
        self.inputs = tuple(inputs)
        self.requires = {**requirements(*inputs), K.MASK_OBSERVED: None}

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        out = model.describe(self.net, available)[self.value_key]
        if len(out.shape) != 0:
            raise ValueError(f"{key_str(self.value_key)} must be a scalar per position, got shape {tuple(out.shape)}")
        return Composite().set(self.out_key, Unbounded())

    @torch.no_grad()
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        observed = batch.get(K.MASK_OBSERVED).bool()
        where = observed.nonzero(as_tuple=True)
        inputs = batch.select(*self.inputs)[where]
        values = []
        for i in range(0, inputs.batch_size[0], self.chunk):
            values.append(ctx.model.run(inputs[i : i + self.chunk].clone(), self.net).get(self.value_key))
        out = torch.zeros(batch.batch_size, device=batch.device)
        if values:
            out[where] = torch.cat(values).float()
        batch.set(self.out_key, out)
        return batch


class GAE(Step):
    """Advantages and value targets by GAE (``ops.returns.gae``): writes ``target/advantage``, ``target/return``
    and ``mask/loss/<name>`` (positions with no advantage). Reads one record ahead of each position; the λ-sum
    runs to the end of the window (a whole rollout, for ``Epochs``)."""

    def __init__(
        self,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_key: Key = "aux/value_old",
        advantage_key: Key = "target/advantage",
        return_key: Key = "target/return",
    ) -> None:
        self.gamma, self.lam = gamma, lam
        self.value_key, self.advantage_key, self.return_key = map(as_key, (value_key, advantage_key, return_key))
        self.requires = requirements(
            self.value_key,
            K.REWARD,
            K.TERMINATED,
            K.TRUNCATED,
            K.VALID,
            K.MASK_VALID_ACTION,
            K.MASK_OBSERVED,
            K.IS_INIT,
        )
        self.optional = requirements(K.TIME_STALE)
        self.lookahead = 1

    @property
    def provides(self) -> tuple[NormKey, ...]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return (self.advantage_key, self.return_key, loss_mask_key(self.name))

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        return (
            Composite()
            .set(self.advantage_key, Unbounded())
            .set(self.return_key, Unbounded())
            .set(loss_mask_key(self.name), Binary())
        )

    @torch.no_grad()
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict:
        out = gae(
            batch.get(self.value_key).float(),
            batch.get(K.REWARD),
            batch.get(K.TERMINATED),
            batch.get(K.TRUNCATED),
            self.gamma,
            self.lam,
            valid=batch.get(K.VALID),
            valid_action=batch.get(K.MASK_VALID_ACTION),
            observed=batch.get(K.MASK_OBSERVED),
            is_init=batch.get(K.IS_INIT),
            stale=batch.get(K.TIME_STALE, None),
        )
        batch.set(self.advantage_key, out.advantage)
        batch.set(self.return_key, out.ret)
        batch.set(loss_mask_key(self.name), out.mask)
        return batch
