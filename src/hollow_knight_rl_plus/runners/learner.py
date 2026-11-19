"""The learner: the algorithm plus weight publishing (spec 06 §3, 04 §4.2)."""

from __future__ import annotations

from ..core.learning import Algorithm, UpdateBudget, UpdateReport
from ..core.sync import WeightSync


class Learner:
    """``version`` counts publishes, not updates (04 §4.2). ``publish_weights`` before the first collection
    makes version 0, so every record has a version the learner knows."""

    def __init__(self, algorithm: Algorithm, sync: WeightSync, publish_every: int = 1) -> None:
        if publish_every < 1:
            raise ValueError("publish_every must be >= 1")
        self.algorithm, self.sync, self.publish_every = algorithm, sync, publish_every
        self.version = -1
        self.updates_since_publish = 0

    def update(self, budget: UpdateBudget) -> UpdateReport:
        """Run the algorithm; tells it which version it is at, for on-policy checks (05 §4.1)."""
        budget.policy_version = self.version if self.updates_since_publish == 0 else None
        report = self.algorithm.update(budget)
        self.updates_since_publish += sum(report.updates.values())
        return report

    def maybe_publish(self) -> None:
        """Publish when ``publish_every`` updates have run since the last publish (EveryKUpdates)."""
        if self.updates_since_publish >= self.publish_every:
            self.publish_weights()

    def publish_weights(self) -> None:
        self.version += 1
        self.sync.publish(self.algorithm.model, self.version, self.algorithm.acting_step_states())
        self.updates_since_publish = 0

    def state_dict(self) -> dict:
        return {"version": self.version, "updates_since_publish": self.updates_since_publish}

    def load_state_dict(self, sd: dict) -> None:
        self.version, self.updates_since_publish = int(sd["version"]), int(sd["updates_since_publish"])
