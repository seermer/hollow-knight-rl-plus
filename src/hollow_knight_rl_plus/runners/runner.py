"""The runner: wires a built algorithm to an env, an actor and sinks, then runs a schedule (spec 06 §1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from ..agent.actor import Actor, LocalWeightSync
from ..agent.selectors import ActionSelector
from ..core import keys as K
from ..core.counters import Counters
from ..core.env import EnvAdapter, StepSink
from ..core.events import EventBus
from ..core.learning import Algorithm
from ..core.pipeline import plan_acting
from ..core.specs import Composite
from .collector import Collector
from .driver import RunReport, SyncDriver
from .learner import Learner
from .schedule import Schedule


class Runner:
    """Assembles collector, actor and learner around a **built** algorithm.

    ``spec`` is the run's record spec (``collector.record_spec``); the buffer behind the
    algorithm's sources must have been created with it. Nothing does I/O until ``run``.
    """

    def __init__(
        self,
        env: EnvAdapter,
        algorithm: Algorithm,
        counters: Counters,
        spec: Composite,
        selector: ActionSelector,
        sinks: Mapping[str, StepSink],
        actor_device: str | torch.device = "cpu",
        allow_privileged_acting: bool = False,
        events: EventBus | None = None,
        seed: int | None = None,
        publish_every: int = 1,
        phase_selectors: Sequence[ActionSelector] = (),
        recurrent_on_sync: str = "defer",
        driver: SyncDriver | None = None,
    ) -> None:
        model = algorithm.model
        everyone = [selector, *phase_selectors]  # the actor's history must serve every selector of the run
        acting_spec = env.record_spec.merge(model.state_spec(algorithm.acting_modules()))
        if K.ACTION not in acting_spec:  # earlier records' decisions, for steps such as PreviousAction
            acting_spec = acting_spec.set(K.ACTION, env.action_spec)
        plan = plan_acting(
            acting_spec,
            algorithm.acting_steps(),
            model,
            algorithm.acting_modules(),
            tuple(dict.fromkeys(k for s in everyone for k in s.requires)),
            tuple(dict.fromkeys(k for s in everyone for k in s.optional)),
            allow_privileged=allow_privileged_acting,
        )
        actor = Actor(
            model, plan, selector, env.action_spec, device=actor_device, seed=seed, recurrent_on_sync=recurrent_on_sync
        )
        if not selector.compatible(env.action_spec):
            raise ValueError(f"{type(selector).__name__} is not compatible with the env's action spec")
        self.sync = LocalWeightSync(algorithm.acting_modules())
        self.counters = counters
        self.collector = Collector(env, actor, sinks, counters, spec, sync=self.sync)
        self.learner = Learner(algorithm, self.sync, publish_every)
        self.driver = driver or SyncDriver(counters, events)

    def run(self, schedule: Schedule, resume: bool = False) -> RunReport:
        """``resume``: continue the schedule at the counters' phase (after ``checkpoint.load``)."""
        self.driver.validate(schedule, self.collector.env.can_park)
        try:
            self.collector.open()  # inside: a failed start still closes the env (stops the game it launched)
            self.learner.publish_weights()  # version 0 before the first collection (04 §4.2)
            report = self.driver.run(schedule, self.collector, self.learner, resume)
            info = getattr(self.collector.env, "run_info", None)  # optional env health summary
            if info is not None:
                report.metrics.update({f"env/{k}": float(v) for k, v in info().items()})
            return report
        finally:
            self.collector.close()
