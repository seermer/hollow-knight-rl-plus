"""``PipelineAlgorithm``: programs of ordered stages, run by update loops (spec 05 §1, §4-5)."""

from __future__ import annotations

import contextlib
import copy
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import torch
from tensordict import TensorDict
from torch import Tensor

from ..agent.model import Model, TargetNetworks
from ..core import keys as K
from ..core.counters import Counters
from ..core.data import SampleRequest
from ..core.keys import NormKey
from ..core.learning import (
    OPTIMIZE,
    LearnerContext,
    OptimizeRule,
    StageKind,
    Step,
    UpdateBudget,
    UpdateReport,
    WindowLayout,
    loss_mask,
)
from ..core.pipeline import PipelineError, ProgramPlan, StepEntry, plan_program
from ..core.specs import Composite


class ProgramSource(Protocol):
    spec: Composite

    def sample(self, request: SampleRequest) -> TensorDict: ...
    def feedback(self, batch: TensorDict) -> None: ...


@dataclass
class Program:
    source: ProgramSource
    stages: Mapping[str, Mapping[str, Step | StepEntry | None]]
    optimize: OptimizeRule
    loop: UpdateLoop
    stage_order: Sequence[str] | None = None
    stage_kinds: Mapping[str, StageKind] = field(default_factory=dict)
    supports: Sequence[str] = ()
    trained: int = 1  # L: positions trained per window


class UpdateLoop(Protocol):
    def run(self, runner: ProgramRunner, budget: UpdateBudget) -> tuple[int, bool]: ...  # (updates, stopped early)


class Replay:
    """For each update: sample → every stage in order (05 §4)."""

    def __init__(self, batch_size: int = 32) -> None:
        self.batch_size = batch_size

    def run(self, runner: ProgramRunner, budget: UpdateBudget) -> tuple[int, bool]:
        start, done = time.monotonic(), 0
        while budget.updates is None or done < budget.updates:
            if budget.wall_s is not None and time.monotonic() - start >= budget.wall_s:
                return done, True
            runner.update(runner.sample(self.batch_size))
            done += 1
            if budget.updates is None and budget.wall_s is None:
                break  # an empty budget means one update
        return done, False


class StalePolicyError(RuntimeError):
    """An on-policy rollout was not collected by the learner's current weights (05 §4.1 step 1)."""


class Epochs:
    """The on-policy lifecycle of one update call (05 §4.1).

    1. The rollout is every record the source committed since its last clear, with boundary context when provided.
       Every committed record must carry the learner's current version, and the learner must be at it (no update since that
       publish; the learner passes it as ``UpdateBudget.policy_version``). Otherwise the call fails, unless
       ``allow_stale_policy``, in which case the mismatch is only counted (``metric/stale_records``).
    2. ``rollout_stages`` run once over the whole rollout, without gradient, with every position trained.
    3. ``epochs`` passes: the positions that may contribute to losses are shuffled and split into
       ``minibatches``; the remaining stages run per minibatch (as ``[M, 1]`` windows) and each is one update.
    4. A step may set ``ctx.scratch["stop"]`` (``KLEarlyStop``) to end the epochs early.
    5. The source is cleared afterwards if it has ``clear_after``, also after an early stop.

    One call consumes the whole rollout once, whatever the update budget says; a wall-clock budget can still
    end it between minibatches.
    """

    def __init__(
        self,
        epochs: int = 4,
        minibatches: int = 4,
        rollout_stages: Sequence[str] = ("prepare", "pre"),
        allow_stale_policy: bool = False,
        seed: int | None = None,
    ) -> None:
        if epochs < 1 or minibatches < 1:
            raise ValueError("need epochs >= 1 and minibatches >= 1")
        self.epochs, self.minibatches = epochs, minibatches
        self.rollout_stages = tuple(rollout_stages)
        self.allow_stale_policy = allow_stale_policy
        # Without a seed, follow the run's seed (the builder seeds torch first) so each run seed shuffles differently.
        self.generator = torch.Generator()
        self.generator.manual_seed(torch.initial_seed() if seed is None else seed)

    def run(self, runner: ProgramRunner, budget: UpdateBudget) -> tuple[int, bool]:
        source = runner.program.source
        snapshot = getattr(source, "snapshot", None)
        if snapshot is None:
            raise TypeError(f"Epochs needs a source with snapshot()/clear() (RolloutSource), got {type(source)}")
        recurrent = runner.algo.model.recurrent([m for _, st in runner.plan.steps() for m in st.modules])
        if recurrent:
            raise NotImplementedError(
                f"Epochs trains on single positions; recurrent modules {recurrent} need sequence minibatches"
            )
        start = time.monotonic()
        try:
            with_context = getattr(source, "snapshot_with_context", None)
            rollout = snapshot() if with_context is None else with_context(runner.plan.layout.past, budget.rollout_tail)
            if rollout.batch_size.numel() == 0:
                return 0, False
            rollout = rollout.to(runner.algo.device)
            committed = rollout.get(K.MASK_OBSERVED).bool() if with_context is None else rollout.get(K.INFO_INDEX) >= 0
            stale = self._check_version(rollout, budget.policy_version, committed)
            t = rollout.batch_size[1]
            whole = WindowLayout(past=0, trained=t, future=0)
            rollout = runner.run_stages(rollout, self.rollout_stages, runner.context(whole))
            positions = rollout[loss_mask(rollout, whole) & committed]
            n = positions.batch_size[0]
            rest = [s for s in runner.plan.stage_order if s not in self.rollout_stages]
            one = WindowLayout(past=0, trained=1, future=0)
            scratch: dict = {}
            done, stopped = 0, False
            for _ in range(self.epochs):
                order = torch.randperm(n, generator=self.generator).to(rollout.device)
                for idx in order.tensor_split(self.minibatches):
                    if idx.numel() == 0:
                        continue
                    if budget.wall_s is not None and time.monotonic() - start >= budget.wall_s:
                        return done, True
                    runner.update(positions[idx].unsqueeze(1), stages=rest, layout=one, scratch=scratch)
                    done += 1
                    if scratch.get("stop"):
                        stopped = True
                        break
                if stopped:
                    break
            runner.add_metrics(
                {"metric/rollout_positions": float(n), "metric/epochs_stopped": float(stopped), "metric/stale": stale}
            )
            return done, stopped
        finally:
            if getattr(source, "clear_after", False):
                source.clear()  # pyright: ignore[reportAttributeAccessIssue]

    def _check_version(self, rollout: TensorDict, version: int | None, committed: Tensor) -> float:
        versions = rollout.get(K.BEHAVIOR_POLICY_VERSION)[committed]
        if version is None:  # the learner updated since its last publish: nothing collected is current
            stale = int(versions.numel())
        else:
            stale = int((versions != version).sum())
        if stale and not self.allow_stale_policy:
            found = sorted({int(v) for v in versions.unique()})
            raise StalePolicyError(
                f"rollout has {stale} records not collected by the learner's current version "
                f"(learner at {version}, records from {found}); publish after every update and collect afresh, "
                "or set allow_stale_policy"
            )
        return float(stale)


class ProgramRunner:
    """A built program: its plan plus everything needed to run one update."""

    def __init__(self, name: str, program: Program, plan: ProgramPlan, algo: PipelineAlgorithm) -> None:
        self.name, self.program, self.plan, self.algo = name, program, plan, algo
        self.metric_sums: dict[str, Tensor] = {}  # on the learner device until reported
        self.metric_counts: dict[str, int] = {}
        # The learning steps' generator (augmentation, …): one per program for the whole run, so draws differ
        # between updates; seeded from the run's seed (the builder seeds torch first) and the program's position.
        self.rng = torch.Generator()
        self.rng.manual_seed(torch.initial_seed() + len(algo.runners))

    def sample(self, batch_size: int) -> TensorDict:
        layout = self.plan.layout
        req = SampleRequest(
            batch_size,
            layout.window,
            past=layout.past,
            future=layout.future,
            device=self.algo.device,
            counters=self.algo.counters.snapshot(),
        )
        return self.program.source.sample(req)

    def context(self, layout: WindowLayout | None = None, scratch: dict | None = None) -> LearnerContext:
        return LearnerContext(
            model=self.algo.model,
            targets=self.algo.targets,
            counters=self.algo.counters.snapshot(),
            source=self.program.source,
            layout=layout or self.plan.layout,
            program=self.name,
            rng=self.rng,
            device=self.algo.device,
            scratch={} if scratch is None else scratch,
        )

    def run_stages(self, batch: TensorDict, stages: Sequence[str], ctx: LearnerContext) -> TensorDict:
        """Run ``stages`` (in plan order) on ``batch``; ``optimize`` runs the optimize rule."""
        for stage in self.plan.stage_order:
            if stage not in stages:
                continue
            if stage == OPTIMIZE:
                batch = self.program.optimize(batch, ctx)
                continue
            grad = contextlib.nullcontext() if not self.plan.kinds[stage].no_grad else torch.no_grad()
            with grad:
                for step in self.plan.stages[stage]:
                    batch = step(batch, ctx)
        return batch

    def update(
        self,
        batch: TensorDict,
        stages: Sequence[str] | None = None,
        layout: WindowLayout | None = None,
        scratch: dict | None = None,
    ) -> TensorDict:
        """One update: every stage (or ``stages``) on ``batch``, counted as an update of this program."""
        ctx = self.context(layout, scratch)
        batch = self.run_stages(batch, self.plan.stage_order if stages is None else stages, ctx)
        self.algo.counters.add_update(self.name)
        self._collect(ctx.scalars)
        return batch

    def _collect(self, scalars: TensorDict) -> None:
        for k, v in scalars.items(include_nested=True, leaves_only=True):
            name = "/".join(k) if isinstance(k, tuple) else k
            value = cast(Tensor, v).detach().float()
            self.metric_sums[name] = self.metric_sums[name] + value if name in self.metric_sums else value
            self.metric_counts[name] = self.metric_counts.get(name, 0) + 1

    def add_metrics(self, values: Mapping[str, float]) -> None:
        """Metrics an update loop reports once per call (averaged like step scalars)."""
        for name, v in values.items():
            value = torch.tensor(float(v))
            self.metric_sums[name] = self.metric_sums[name] + value if name in self.metric_sums else value
            self.metric_counts[name] = self.metric_counts.get(name, 0) + 1

    def pop_metrics(self) -> dict[str, float]:
        out = {f"{self.name}/{k}": float(s) / self.metric_counts[k] for k, s in self.metric_sums.items()}
        self.metric_sums.clear()
        self.metric_counts.clear()
        return out


class PipelineAlgorithm:
    """The default ``Algorithm`` (05 §5): validates and runs ``programs`` in order on each call."""

    def __init__(
        self,
        programs: Mapping[str, Program],
        device: str | torch.device = "cpu",
        providers: Callable[[NormKey], list[str]] | None = None,
    ) -> None:
        self.programs = dict(programs)
        self.device = torch.device(device)
        self.providers = providers  # registry lookup for error messages (01 §5)
        self.runners: dict[str, ProgramRunner] = {}

    def build(self, model: Model, counters: Counters) -> None:
        """Validate every program (01 §5), then create target copies and optimizers."""
        self.model, self.counters = model, counters
        for name in self.programs:
            counters.register_program(name)
        model.to(self.device)
        self.targets = TargetNetworks(model)
        for name, program in self.programs.items():
            plan = plan_program(
                program.source.spec,
                program.stages,
                model,
                trained=program.trained,
                stage_order=program.stage_order,
                stage_kinds=program.stage_kinds,
                program=name,
                providers=self.providers,
            )
            self.runners[name] = ProgramRunner(name, program, plan, self)
        model.to(self.device)  # lazy layers were materialised by the dry runs
        for runner in self.runners.values():
            for _, step in runner.plan.steps():
                self.targets.ensure(step.target_modules)
            runner.program.optimize.bind(model)
        self.targets.copies.to(self.device)

    def acting_modules(self) -> Sequence[str]:
        return self.model.acting

    def _acting(self) -> dict[str, Step]:
        """The ``prepare`` steps marked ``acting`` of every program (04 §4.1), by name.

        A step that two programs both have (the same config, and no state) runs once. Two different acting steps
        that write the same key are an error: the actor can build one version of a key, so one program would learn
        from inputs the actor never makes. A name used by two programs for different keys is qualified as
        ``<program>.<step>``.
        """
        chosen: dict[str, Step] = {}
        writers: dict[NormKey, str] = {}
        for pname, runner in self.runners.items():
            for s in runner.plan.stages.get("prepare", []):
                if not s.acting or any(_same_step(s, c) for c in chosen.values()):
                    continue
                for k in s.provides:
                    if k in writers:
                        raise PipelineError(
                            f"acting steps {writers[k]} and {pname}.{s.name} both write {K.key_str(k)}, differently "
                            "(other settings, or each keeps its own state); write different keys or make them the same"
                        )
                    writers[k] = f"{pname}.{s.name}"
                chosen[s.name if s.name not in chosen else f"{pname}.{s.name}"] = s
        return chosen

    def acting_step_states(self) -> dict[str, dict]:
        """State of the learner's acting-time steps, sent with every weights packet (04 §4.3)."""
        return {name: s.state_dict() for name, s in self._acting().items()}

    def acting_steps(self) -> dict[str, Step]:
        """Deep copies of the acting steps of every program (``_acting``).

        Copies, so stateful steps on the actor change only through weight packets (04 §4.3).
        """
        return {name: copy.deepcopy(s) for name, s in self._acting().items()}

    def update(self, budget: UpdateBudget) -> UpdateReport:
        start = time.monotonic()
        names = list(self.runners) if budget.programs == "all" else list(budget.programs)
        updates: dict[str, int] = {}
        stopped = False
        metrics: dict[str, float] = {}
        self.model.train()
        for name in names:
            runner = self.runners[name]
            n, early = runner.program.loop.run(runner, budget)
            updates[name] = n
            stopped |= early
            metrics.update(runner.pop_metrics())
        return UpdateReport(updates=updates, wall_s=time.monotonic() - start, stopped_early=stopped, metrics=metrics)

    def on_policy_programs(self) -> list[str]:
        return [n for n, r in self.runners.items() if getattr(r.program.source, "on_policy", False)]

    def describe(self) -> list[str]:
        lines = []
        for name, runner in self.runners.items():
            plan, lay = runner.plan, runner.plan.layout
            lines.append(
                f"program {name}: window T={lay.window} (past={lay.past}, trained={lay.trained}, future={lay.future})"
            )
            for stage in plan.stage_order:
                steps = plan.stages.get(stage)
                if steps is None:
                    lines.append(f"  {stage}: {type(runner.program.optimize).__name__}")
                else:
                    lines.append(f"  {stage}: " + ", ".join(f"{s.name} ({type(s).__name__})" for s in steps))
        return lines

    def _generators(self) -> dict[str, torch.Generator]:
        """Each program's random generators: its learning steps' and its update loop's (e.g. ``Epochs``)."""
        out = {}
        for n, r in self.runners.items():
            out[f"{n}/steps"] = r.rng
            loop_gen = getattr(r.program.loop, "generator", None)
            if isinstance(loop_gen, torch.Generator):
                out[f"{n}/loop"] = loop_gen
        return out

    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "targets": self.targets.state_dict(),
            "optimizers": {n: r.program.optimize.state_dict() for n, r in self.runners.items()},
            "steps": {n: {s.name: s.state_dict() for _, s in r.plan.steps()} for n, r in self.runners.items()},
            "rng": {k: g.get_state() for k, g in self._generators().items()},
        }

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd["model"])
        self.targets.load_state_dict(sd["targets"])
        for n, r in self.runners.items():
            r.program.optimize.load_state_dict(sd["optimizers"][n])
            for _, s in r.plan.steps():
                s.load_state_dict(sd["steps"][n].get(s.name, {}))
        for k, g in self._generators().items():
            g.set_state(sd["rng"][k])

    def after_load(self) -> None:
        """An on-policy rollout in progress is not resumed, like an episode in progress: its context (earlier
        frames, the next observation) is gone, and the next collection would overfill a one-rollout buffer."""
        for name in self.on_policy_programs():
            self.runners[name].program.source.clear()  # pyright: ignore[reportAttributeAccessIssue]


def _same_step(a: Step, b: Step) -> bool:
    """One step written in two programs: the same object, or the same type and config (``step._build_config``, set by
    the builder) with no state of its own."""
    if a is b:
        return True
    config = getattr(a, "_build_config", None)
    return (
        type(a) is type(b)
        and config is not None
        and config == getattr(b, "_build_config", None)
        and not a.state_dict()
        and not b.state_dict()
    )
