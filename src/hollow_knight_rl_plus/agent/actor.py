"""The actor: acting-time pipeline, acting modules, selector (spec 04 §4)."""

from __future__ import annotations

import copy
import time
from collections import defaultdict, deque
from collections.abc import Sequence

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn.parameter import UninitializedTensorMixin

from ..core import keys as K
from ..core.counters import CounterSnapshot
from ..core.learning import StepContext, WindowLayout
from ..core.pipeline import ActingPlan
from ..core.specs import Composite
from ..core.sync import WeightsPacket
from .model import Model
from .selectors import ActionSelector, ActorContext


@torch.no_grad()
def _copy_into(dst: list[Tensor], src: list[Tensor]) -> None:
    """``dst[i].copy_(src[i])`` for all i, with one transfer per (source device, dtype, target device) group
    instead of one per tensor: per-tensor device copies dominated weight loading in profiles."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(src):
        groups[(s.device, s.dtype, dst[i].device)].append(i)
    for (src_dev, _, dst_dev), idx in groups.items():
        targets = [dst[i] for i in idx]
        if src_dev == dst_dev:
            torch._foreach_copy_(targets, [src[i] for i in idx])
            continue
        flat = torch.cat([src[i].reshape(-1) for i in idx]).to(dst_dev)
        parts = flat.split([src[i].numel() for i in idx])
        torch._foreach_copy_(targets, [p.view_as(t) for p, t in zip(parts, targets, strict=True)])


class LocalWeightSync:
    """Same-process weight sync: ``publish`` copies acting-module weights; ``poll`` returns each packet once."""

    def __init__(self, modules: Sequence[str]) -> None:
        self.modules = tuple(modules)
        self._latest: WeightsPacket | None = None
        self._delivered = -1

    def publish(self, model: Model, version: int, steps: dict[str, dict] | None = None) -> None:
        prefixes = tuple(f"blocks.{m}." for m in self.modules)
        state = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(prefixes)}
        self._latest = WeightsPacket(version=version, state=state, steps=steps or {}, created_at=time.time())

    def poll(self) -> WeightsPacket | None:
        if self._latest is None or self._latest.version == self._delivered:
            return None
        self._delivered = self._latest.version
        return self._latest


class ActorHistory:
    """The last ``W`` records, presented as a ``[1, W]`` window padded like replay windows (03 §1)."""

    def __init__(self, size: int, keys: Sequence[tuple[str, ...]]) -> None:
        self.size, self.keys = size, tuple(keys)
        self._records: deque[TensorDict] = deque(maxlen=size)

    def clear(self) -> None:
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)

    def push(self, record: TensorDict) -> None:
        """``record``: one ``[1]``-batched step record. A record with ``is_init`` starts a new episode."""
        if bool(record.get(K.IS_INIT).reshape(-1)[0]):
            self._records.clear()
        self._records.append(record.select(*self.keys)[0])

    def set_last(self, values: TensorDict) -> None:
        """Add what was decided at the newest record (its ``action/*``), which acting steps read at later ones."""
        self._records[-1].update(values)

    def window(self) -> TensorDict:
        recs = list(self._records)
        pad = self.size - len(recs)
        observed = torch.tensor([False] * pad + [True] * len(recs))
        stacked = TensorDict.stack([recs[0]] * pad + recs)
        stacked.set(K.MASK_OBSERVED, observed)
        return stacked.unsqueeze(0)


class Actor:
    """Runs ``record → history → acting steps → acting modules → selector`` (04 §4.1) on its own model copy."""

    def __init__(
        self,
        model: Model,
        plan: ActingPlan,
        selector: ActionSelector,
        action_spec: Composite,
        device: str | torch.device = "cpu",
        seed: int | None = None,
        recurrent_on_sync: str = "defer",
    ) -> None:
        if recurrent_on_sync not in ("defer", "keep"):
            raise ValueError(
                f"recurrent_on_sync {recurrent_on_sync!r}: use defer or keep (recompute is not implemented)"
            )
        self.recurrent_on_sync = recurrent_on_sync
        self.model = copy.deepcopy(model).to(device).eval()
        self.model.requires_grad_(False)
        self.model.set_exploration(False)  # matches the initial mode, "eval"
        self.plan, self.selector, self.action_spec = plan, selector, action_spec
        self.device = torch.device(device)
        self.modules = self.model.acting
        need = {k for s in plan.steps for k in s.requires} | set(plan.module_inputs) | {K.IS_INIT}
        need |= set(plan.selector_inputs)
        # keys the acting steps create (not ones they modify in place) are not in records
        need -= {k for s in plan.steps for k in s.provides} - {k for s in plan.steps for k in s.requires}
        self.history = ActorHistory(plan.history, sorted(k for k in need if k != K.MASK_OBSERVED))
        self.layout = WindowLayout(past=plan.history - 1, trained=1, future=0)
        # acting steps that read earlier decisions (e.g. PreviousAction): the history keeps each record's action
        self._history_actions = any(k[:1] == K.ACTION for k in self.history.keys)
        self.rng = torch.Generator()
        if seed is not None:
            self.rng.manual_seed(seed)
        self.policy_version = -1
        self.mode = "eval"
        # recurrent state (04 §1.1, §4.3): carried between steps, reset at episode starts, never checkpointed
        self.state_keys = [k for k, _ in self.model.state_spec(self.modules).leaves()]
        self.carry = self.model.initial_state((1,), self.modules)
        self._pending: WeightsPacket | None = None

    def set_mode(self, mode: str) -> None:
        """``train``: noisy layers active and resampled every step (NoisyNet exploration);
        ``eval``: mean weights. Acting is inference either way, so the model stays in ``eval()`` (normalisation,
        dropout); only the exploration switch changes."""
        if mode not in ("train", "eval"):
            raise ValueError(f"unknown actor mode {mode!r}")
        self.mode = mode
        self.model.set_exploration(mode == "train")

    def set_selector(self, selector: ActionSelector) -> None:
        """Switch selectors (e.g. per phase). The history was planned for the run's selectors, so a selector
        reading a record key the history does not keep is refused rather than silently starved."""
        if not selector.compatible(self.action_spec):
            raise ValueError(f"{type(selector).__name__} is not compatible with the action spec {self.action_spec}")
        record_keys = [k for k in (*selector.requires, *selector.optional) if k in self.plan.spec]
        missing = [K.key_str(k) for k in record_keys if k not in self.history.keys]
        if missing:
            raise ValueError(
                f"{type(selector).__name__} reads {missing}, which the actor's history does not keep; "
                "plan the acting path with this selector (Runner phase_selectors)"
            )
        self.selector = selector

    def reset(self) -> None:
        self.history.clear()
        self._start_episode()

    def state(self) -> TensorDict:
        """The carried recurrent state (``state/*``, batch ``[1]``): what a record without a decision, such as an
        episode's final record, stores as the state before it. Empty for stateless models."""
        return self.carry.clone()

    def _start_episode(self) -> None:
        self.carry = self.model.initial_state((1,), self.modules)
        if self._pending is not None:
            packet, self._pending = self._pending, None
            self._apply(packet)

    def load_weights(self, packet: WeightsPacket) -> None:
        """Stateless models apply a packet at once. Recurrent ones, with ``recurrent_on_sync: defer`` (default),
        keep a packet that arrives mid-episode until the next episode starts, so one episode's hidden states all
        come from one set of weights (04 §4.3); ``keep`` applies it now."""
        if self.state_keys and self.recurrent_on_sync == "defer" and len(self.history) > 0:
            self._pending = packet
            return
        self._apply(packet)

    def _apply(self, packet: WeightsPacket) -> None:
        state = packet.state
        targets = self._weight_targets()
        if targets is not None and all(k in targets and targets[k].shape == v.shape for k, v in state.items()):
            _copy_into([targets[k] for k in state], list(state.values()))
        else:  # first load (lazy modules still to materialise) or a mismatch worth load_state_dict's error
            _missing, unexpected = self.model.load_state_dict(state, strict=False)
            if unexpected:
                raise KeyError(f"weights packet has unknown entries {unexpected[:5]}")
            self._targets = None
        for step in self.plan.steps:
            if step.name in packet.steps:
                step.load_state_dict(packet.steps[step.name])
        self.policy_version = packet.version

    def _weight_targets(self) -> dict[str, Tensor] | None:
        """The model's own parameters and buffers by state-dict name; None while any is still lazy."""
        if getattr(self, "_targets", None) is None:
            state = self.model.state_dict(keep_vars=True)
            if any(isinstance(t, UninitializedTensorMixin) for t in state.values()):
                return None
            self._targets = state
        return self._targets

    @torch.inference_mode()
    def act(self, record: TensorDict, counters: CounterSnapshot) -> TensorDict:
        """``record``: the current ``[1]`` step record. Returns ``action/*``, ``behavior/*`` and, for recurrent
        models, ``state/*`` (the state before this step, which replay stores for burn-in; 01 §1.1), batch ``[1]``."""
        if self.state_keys:
            if bool(record.get(K.IS_INIT).reshape(-1)[0]):
                self._start_episode()
            record = record.clone(recurse=False)
            record.update(self.carry.to(record.device))
        if self._history_actions:  # not decided yet: a placeholder until the selector has chosen
            record = record.clone(recurse=False)
            record.set(K.ACTION, self.action_spec.zero((1,)))
        self.history.push(record)
        window = self.history.window().to(self.device)
        if self.mode == "train":
            self.model.reset_noise(self.modules)
        ctx = StepContext(model=self.model, counters=counters, layout=self.layout, rng=self.rng, device=self.device)
        for step in self.plan.steps:
            window = step(window, ctx)
        td = window[:, -1]
        td = self.model.run(td, self.modules)
        out = self.selector(td, ActorContext(counters=counters, action_spec=self.action_spec, rng=self.rng))
        out.set(K.BEHAVIOR_POLICY_VERSION, torch.full(out.batch_size, self.policy_version, dtype=torch.int64))
        if self._history_actions:
            self.history.set_last(out.select(K.ACTION).to("cpu")[0])
        if self.state_keys:
            out.update(self.carry.to(out.device))
            nxt = TensorDict({k: td.get(("next_state", *k[1:])) for k in self.state_keys}, batch_size=td.batch_size)
            self.carry = nxt.to("cpu")
        return out.to("cpu")
