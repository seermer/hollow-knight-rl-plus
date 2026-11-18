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
)
from ..core.pipeline import ProgramPlan, StepEntry, plan_program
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


class ProgramRunner:
    """A built program: its plan plus everything needed to run one update."""

    def __init__(self, name: str, program: Program, plan: ProgramPlan, algo: PipelineAlgorithm) -> None:
        self.name, self.program, self.plan, self.algo = name, program, plan, algo
        self.metric_sums: dict[str, Tensor] = {}  # on the learner device until reported
        self.metric_counts: dict[str, int] = {}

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

    def context(self) -> LearnerContext:
        return LearnerContext(
            model=self.algo.model,
            targets=self.algo.targets,
            counters=self.algo.counters.snapshot(),
            source=self.program.source,
            layout=self.plan.layout,
            program=self.name,
            device=self.algo.device,
        )

    def update(self, batch: TensorDict) -> TensorDict:
        ctx = self.context()
        for stage in self.plan.stage_order:
            if stage == OPTIMIZE:
                batch = self.program.optimize(batch, ctx)
                continue
            grad = contextlib.nullcontext() if not self.plan.kinds[stage].no_grad else torch.no_grad()
            with grad:
                for step in self.plan.stages[stage]:
                    batch = step(batch, ctx)
        self.algo.counters.add_update(self.name)
        self._collect(ctx.scalars)
        return batch

    def _collect(self, scalars: TensorDict) -> None:
        for k, v in scalars.items(include_nested=True, leaves_only=True):
            name = "/".join(k) if isinstance(k, tuple) else k
            value = cast(Tensor, v).detach().float()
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

    def acting_step_states(self) -> dict[str, dict]:
        """State of the learner's acting-time steps, sent with every weights packet (04 §4.3)."""
        first = next(iter(self.runners.values()))
        return {s.name: s.state_dict() for s in first.plan.stages.get("prepare", []) if s.acting}

    def acting_steps(self) -> dict[str, Step]:
        """Deep copies of the first program's ``prepare`` steps marked ``acting`` (04 §4.1).

        Copies, so stateful steps on the actor change only through weight packets (04 §4.3).
        """
        first = next(iter(self.runners.values()))
        return {s.name: copy.deepcopy(s) for s in first.plan.stages.get("prepare", []) if s.acting}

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

    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "targets": self.targets.state_dict(),
            "optimizers": {n: r.program.optimize.state_dict() for n, r in self.runners.items()},
            "steps": {n: {s.name: s.state_dict() for _, s in r.plan.steps()} for n, r in self.runners.items()},
        }

    def load_state_dict(self, sd: dict) -> None:
        self.model.load_state_dict(sd["model"])
        self.targets.load_state_dict(sd["targets"])
        for n, r in self.runners.items():
            r.program.optimize.load_state_dict(sd["optimizers"][n])
            for _, s in r.plan.steps():
                s.load_state_dict(sd["steps"][n].get(s.name, {}))
