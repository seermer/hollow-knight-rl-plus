"""``targets`` steps: no-grad bootstrap targets (spec 05 §8)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict
from torch import Tensor

from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str, loss_mask_key
from ..core.learning import LearnerContext, ModelInfo, Step, requirements
from ..core.specs import Binary, Bounded, Composite, Unbounded
from ..ops.distributional import project_categorical
from ..ops.masks import legal_only
from ..ops.returns import gae, gather_time
from .forward import run_on_positions, unroll


class Argmax:
    """How a value target picks its next action ``a*`` from Q-values: the argmax over every action, as in DQN and
    Rainbow. ``reads`` are the record keys it needs at the bootstrap record (none)."""

    reads: tuple[NormKey, ...] = ()

    def __call__(self, q: Tensor, at_bootstrap: TensorDict) -> Tensor:
        return q.argmax(-1)


class MaskedArgmax(Argmax):
    """The argmax over the actions ``mask_key`` marks legal at the bootstrap record (the env's ``mask/action``,
    which must be present)."""

    def __init__(self, mask_key: Key = "mask/action") -> None:
        self.mask_key = as_key(mask_key)
        self.reads = (self.mask_key,)

    def __call__(self, q: Tensor, at_bootstrap: TensorDict) -> Tensor:
        return legal_only(q, at_bootstrap.get(self.mask_key)).argmax(-1)


class CategoricalTarget(Step):
    """C51 target ``Φ(r + γᵐ Z(obs[t+m], a*))`` from the ``bootstrap/*`` keys (01 §4.2).

    ``a*`` comes from Q-values of the target network, or of the online network with ``double=True``, through
    ``next_action`` (default ``Argmax``: every action; ``MaskedArgmax``: legal ones). Reads the modules' inputs
    (every key they declare, e.g. pixels and a second field) and what ``next_action`` reads at ``t + bootstrap/offset``; the reach is taken from the bound of the
    ``bootstrap/offset`` spec. The support comes from the head's output spec.
    """

    def __init__(
        self,
        modules: Sequence[str] = ("encoder", "q_head"),
        double: bool = True,
        logits_key: Key = "pred/q_logits",
        q_key: Key = "pred/q",
        out_key: Key = "target/probs",
        sequence: bool = False,
        next_action: Argmax | None = None,
    ) -> None:
        self.net = tuple(modules)
        self.double = double
        self.sequence = sequence  # recurrent modules: unroll over the window, then read t + offset
        self.next_action = next_action if next_action is not None else Argmax()
        self.logits_key, self.q_key, self.out_key = map(as_key, (logits_key, q_key, out_key))
        self.inputs: tuple[NormKey, ...] = ()  # the modules' inputs, set by bind
        self.requires = requirements(
            K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET, *self.next_action.reads
        )
        self.provides = (self.out_key,)
        self.target_modules = self.net
        self.modules = self.net if double else ()

    def bind(self, model: ModelInfo) -> None:
        inputs, _ = model.io(self.net)
        self.inputs = tuple(inputs)
        if not self.sequence:
            self.requires = requirements(
                *self.inputs, K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET, *self.next_action.reads
            )
        else:  # the unroll reads every input of the modules, plus the episode structure
            self.requires = {
                **requirements(K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET),
                **{k: None for k in inputs},
                **requirements(*self.next_action.reads),
                K.IS_INIT: None,
                K.MASK_OBSERVED: None,
            }

    def reach_of(self, key: NormKey, available: Composite) -> tuple[int, int]:
        sequence_input = self.sequence and key not in (K.BOOTSTRAP_REWARD, K.BOOTSTRAP_DISCOUNT, K.BOOTSTRAP_OFFSET)
        if key not in self.inputs and key not in self.next_action.reads and not sequence_input:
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
            nxt = TensorDict({k: gather_time(batch.get(k), offset) for k in self.inputs}, batch_size=batch.batch_size)
            keys = self.inputs
            target = run_on_positions(nxt, ctx, keys, lambda td: ctx.targets.run(td, self.net), "trained")
            logits = target.get(self.logits_key)
            if self.double:
                online = run_on_positions(nxt, ctx, keys, lambda td: ctx.model.run(td, self.net), "trained")
                q = online.get(self.q_key)
            else:
                q = target.get(self.q_key)
        at_bootstrap = TensorDict(
            {k: gather_time(batch.get(k), offset) for k in self.next_action.reads}, batch_size=batch.batch_size
        )
        greedy = self.next_action(q, at_bootstrap)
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
