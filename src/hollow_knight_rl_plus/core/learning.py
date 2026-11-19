"""Learning-side contracts (spec 05): steps, stages, learner context, budgets, reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import torch
from tensordict import TensorDict
from torch import Tensor, nn

from . import keys as K
from .counters import CounterSnapshot
from .keys import Key, NormKey, as_key
from .specs import Composite, Spec

# --- Steps -----------------------------------------------------------------------


class ModelInfo(Protocol):
    """What a step may ask about the model while the pipeline is built."""

    def describe(self, names: Sequence[str], available: Composite) -> Composite: ...
    def io(self, names: Sequence[str]) -> tuple[list[NormKey], list[NormKey]]: ...  # external inputs, outputs


class Step:
    """A keyed batch transform; the unit every learning stage is made of (05 §2).

    Subclasses set, usually in ``__init__``:

    - ``requires``: keys read, each with an optional spec constraint (``None`` = presence only).
      A key also matches anything nested below it.
    - ``optional``: keys read when present (e.g. ``mask/action``, ``time/stale``). A present optional key is
      validated like a requirement (constraint, margins, privilege); an absent one is skipped, and the step
      must work without it.
    - ``provides``: keys written. A key that is both required and provided is modified in place.
    - ``context`` / ``lookahead`` / ``reach``: how far around a position each key is read (01 §5).
    - ``modules`` / ``target_modules``: model modules used online / as target copies.
    - ``acting``: the actor also runs this step (04 §4.1). Set from the reserved config field, not by
      constructors, so any step can be marked.

    and implement ``describe`` (output specs) and ``__call__``. The pipeline sets ``name``
    and calls ``bind(model)`` before ordering, so steps whose keys depend on the model (e.g.
    ``Forward``) can set ``requires``/``provides`` there. Steps that write a per-writer leaf
    (``mask/loss/<name>``) derive it from the name.
    """

    name: str = ""
    requires: Mapping[NormKey, Spec | None] = {}
    optional: Mapping[NormKey, Spec | None] = {}
    provides: tuple[NormKey, ...] = ()
    context: int = 0
    lookahead: int = 0
    reach: Mapping[NormKey, tuple[int, int]] = {}
    burn_in: int = 0
    modules: tuple[str, ...] = ()
    target_modules: tuple[str, ...] = ()
    acting: bool = False

    def bind(self, model: ModelInfo) -> None:
        """Called once before ordering; the default does nothing."""

    def describe(self, available: Composite, model: ModelInfo) -> Composite:
        """Specs of everything in ``provides``, given the specs available before this step.

        Called once while the pipeline is built. A step may record what it derives here
        (e.g. a horizon from a spec bound) for use in ``__call__``.
        """
        raise NotImplementedError

    def reach_of(self, key: NormKey, available: Composite) -> tuple[int, int]:
        """(past, future) records read around a position for ``key``. Override to derive from specs."""
        return self.reach.get(key, (self.context, self.lookahead))

    def __call__(self, batch: TensorDict, ctx: Any) -> TensorDict:
        """Subclasses annotate ``ctx`` with the context they use: ``StepContext`` for steps that
        may run at acting time, ``LearnerContext`` for learning-only steps."""
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, sd: dict) -> None:
        pass

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


def requirements(*keys: Key, constraints: Mapping[Key, Spec] | None = None) -> dict[NormKey, Spec | None]:
    """Helper for ``Step.requires``: presence-only keys plus optional spec constraints."""
    out: dict[NormKey, Spec | None] = {as_key(k): None for k in keys}
    out.update({as_key(k): v for k, v in (constraints or {}).items()})
    return out


@dataclass(frozen=True)
class StageKind:
    no_grad: bool
    losses: bool


#: The six built-in stage names and their kinds (05 §1). ``optimize`` holds the optimize rule.
BUILTIN_STAGES: Mapping[str, StageKind] = {
    "prepare": StageKind(no_grad=True, losses=False),
    "forward": StageKind(no_grad=False, losses=False),
    "targets": StageKind(no_grad=True, losses=False),
    "losses": StageKind(no_grad=False, losses=True),
    "after": StageKind(no_grad=True, losses=False),
}
OPTIMIZE = "optimize"
DEFAULT_STAGE_ORDER: tuple[str, ...] = ("prepare", "forward", "targets", "losses", OPTIMIZE, "after")


# --- Windows ---------------------------------------------------------------------


@dataclass(frozen=True)
class WindowLayout:
    """Where the trained positions sit in a ``[B, T]`` window: ``T = past + L + future``."""

    past: int
    trained: int
    future: int

    @property
    def window(self) -> int:
        return self.past + self.trained + self.future

    @property
    def trained_slice(self) -> slice:
        return slice(self.past, self.past + self.trained)


def loss_mask(batch: TensorDict, layout: WindowLayout) -> Tensor:
    """Positions that may contribute to losses (01 §4.2): trained, observed, and every
    ``mask/loss/<step>`` leaf true. Returns ``[B, T]`` bool."""
    shape = batch.batch_size
    out = torch.zeros(shape, dtype=torch.bool, device=batch.device)
    out[..., layout.trained_slice] = True
    observed = batch.get(K.MASK_OBSERVED, None)
    if observed is not None:
        out &= observed.bool()
    leaves = batch.get(K.MASK_LOSS, None)
    if leaves is not None:
        for v in leaves.values(include_nested=True, leaves_only=True):
            out &= v.bool()
    return out


def masked_mean(x: Tensor, mask: Tensor, weight: Tensor | None = None) -> Tensor:
    """Mean of ``x`` over ``mask`` (optionally weighted); 0 when the mask is empty."""
    w = mask.to(x.dtype) if weight is None else mask.to(x.dtype) * weight.to(x.dtype)
    return (x * w).sum() / mask.sum().clamp(min=1)


# --- Learner context -------------------------------------------------------------


class TargetModules(Protocol):
    def run(self, td: TensorDict, names: Sequence[str]) -> TensorDict: ...
    def sync(self, names: Sequence[str] | None = None, tau: float = 1.0) -> None: ...
    def reset_noise(self, names: Sequence[str] | None = None) -> None: ...


class FeedbackSource(Protocol):
    def feedback(self, batch: TensorDict) -> None: ...


@dataclass(kw_only=True)
class StepContext:
    """What every step receives, at learning and at acting time (04 §4.1).

    Steps must not keep references to other steps.
    """

    model: Any  # agent.Model; typed loosely because core does not import agent
    counters: CounterSnapshot
    layout: WindowLayout
    rng: torch.Generator = field(default_factory=torch.Generator)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    scratch: dict = field(default_factory=dict)  # per call; cleared each update / act


@dataclass(kw_only=True)
class LearnerContext(StepContext):
    """Learning-only additions (05 §3): target networks, the program's source, scalar outputs."""

    targets: TargetModules
    source: FeedbackSource
    program: str = "main"
    scalars: TensorDict = field(default_factory=lambda: TensorDict({}, batch_size=[]))  # loss/*, metric/*


class OptimizeRule(Protocol):
    def bind(self, model: nn.Module) -> None: ...
    def __call__(self, batch: TensorDict, ctx: LearnerContext) -> TensorDict: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, sd: dict) -> None: ...


# --- Budgets and reports (06 §8) -------------------------------------------------


@dataclass
class UpdateBudget:
    updates: int | None = None
    wall_s: float | None = None
    programs: list[str] | Literal["all"] = "all"
    policy_version: int | None = None  # the version the learner is at (None: it updated since publishing, 04 §4.2)
    rollout_tail: TensorDict | None = None  # pending observation after step-based collection


@dataclass
class UpdateReport:
    updates: dict[str, int]
    wall_s: float
    stopped_early: bool
    metrics: dict[str, float]


class Algorithm(Protocol):
    """What runners see of the learning side (05 §5); ``PipelineAlgorithm`` is the default."""

    model: Any

    def build(self, model: Any, counters: Any) -> None: ...
    def update(self, budget: UpdateBudget) -> UpdateReport: ...
    def acting_modules(self) -> Sequence[str]: ...
    def acting_steps(self) -> dict[str, Step]: ...  # copies of the acting-time prepare steps (04 §4.1)
    def acting_step_states(self) -> dict[str, dict]: ...  # their learner-side state, for weight packets
    def on_policy_programs(self) -> list[str]: ...  # programs that learn only from the current policy's records
    def describe(self) -> list[str]: ...  # what ``hkrl check`` prints of the learning side
    def state_dict(self) -> dict: ...  # everything a resume needs, random generators included
    def load_state_dict(self, sd: dict) -> None: ...
    def after_load(self) -> None: ...  # a checkpoint is loaded (replay included): drop what cannot continue
