"""The collector: env + actor → step sinks (spec 06 §2)."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
from tensordict import TensorDict

from ..agent.actor import Actor
from ..agent.selectors import ActionSelector
from ..core import keys as K
from ..core.counters import Counters
from ..core.env import EnvAdapter, EpisodeSummary, StepSink
from ..core.keys import key_str
from ..core.specs import Composite, Unbounded
from ..core.sync import WeightSync


def record_spec(env_spec: Composite, action_spec: Composite, selectors: Iterable[ActionSelector]) -> Composite:
    """Everything a stored step record holds: env keys, ``action/*``, behaviour keys, identity (01 §4)."""
    spec = env_spec
    for k, leaf in action_spec.leaves():
        spec = spec.set((*K.ACTION, *k), leaf)
    spec = spec.set(K.BEHAVIOR_POLICY_VERSION, Unbounded((), torch.int64))
    for sel in selectors:
        spec = spec.merge(sel.behavior_spec)
    return spec.set(K.EPISODE_ID, Unbounded((), torch.int64)).set(K.T, Unbounded((), torch.int64))


@dataclass
class CollectTarget:
    steps: int | None = None
    episodes: int | None = None
    finish_episode: bool = False  # run to the end of the current episode


@dataclass
class CollectReport:
    steps: int
    episodes: list[EpisodeSummary] = field(default_factory=list)
    wall_s: float = 0.0
    overruns: int = 0


class Collector:
    """Owns the env and the actor; assigns ``episode_id``/``t``; writes every record to its sinks.

    An episode may span several ``collect`` calls (e.g. ``every_k_steps`` learning) but not phases: the
    driver abandons an open episode when a phase ends. Weights are polled before every decision; stateless
    models apply them at once (04 §4.3). After every step the env's health is checked; a fault ends the
    episode with an invalid final record and reports the invalid interval to the sinks (01 §4.4).
    """

    def __init__(
        self,
        env: EnvAdapter,
        actor: Actor,
        sinks: Mapping[str, StepSink],
        counters: Counters,
        spec: Composite,
        sync: WeightSync | None = None,
    ) -> None:
        self.env, self.actor, self.sinks, self.counters, self.spec, self.sync = (
            env,
            actor,
            dict(sinks),
            counters,
            spec,
            sync,
        )
        self._record: TensorDict | None = None  # current record, awaiting a decision
        self._episode: dict = {}
        self._paused = False
        self.tags: tuple[str, ...] = ()

    # --- lifecycle ----------------------------------------------------------
    def open(self) -> None:
        self.env.open()

    def close(self) -> None:
        """Abandon an open episode, flush and close sinks (a file sink finishes its queued writes) and close the env."""
        self.abandon_episode()
        try:
            for sink in self.sinks.values():
                sink.flush()
                sink.close()
        finally:
            self.env.close()

    def abandon_episode(self) -> EpisodeSummary | None:
        """End the open episode without a final record (phase ends, shutdown).

        Its records stay; positions near the cut are masked by the horizon rule (01 §4.2). Only the sinks
        that received records of this episode are told, so a later phase with other sinks starts clean.
        """
        if self._record is None:
            return None
        summary = self._summary(terminated=False, truncated=False, valid=True, extra={"abandoned": True})
        for sink in self._episode["sinks"]:
            sink.end_episode(summary)
        self._record = None
        return summary

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def park(self) -> None:
        self.pause()
        self.env.park()

    def set_actor_mode(self, mode: Literal["train", "eval"]) -> None:
        self.actor.set_mode(mode)
        hook = getattr(self.env, "set_mode", None)  # optional: e.g. a different clock for evaluation
        if hook is not None:
            hook(mode)

    # --- records ------------------------------------------------------------
    def _conform(self, rec: TensorDict) -> TensorDict:
        """Fill keys the spec declares but this record lacks (e.g. ``behavior/epsilon`` under a greedy
        selector) with zeros, so every record of a run has the same keys. Unknown keys are an error."""
        unknown = [key_str(k) for k in rec.keys(include_nested=True, leaves_only=True) if K.as_key(k) not in self.spec]
        if unknown:
            raise KeyError(f"record has keys outside the run's record spec: {unknown}")
        full = self.spec.zero(rec.batch_size)
        full.update(rec)
        return full

    def _start_episode(self) -> None:
        self.actor.reset()
        rec = self.env.reset()
        self._episode = {"id": self.counters.new_episode_id(), "t": 0, "return": 0.0, "sinks": []}
        self._record = rec

    def _stamp(self, rec: TensorDict) -> None:
        rec.set(K.EPISODE_ID, torch.full(rec.batch_size, self._episode["id"], dtype=torch.int64))
        rec.set(K.T, torch.full(rec.batch_size, self._episode["t"], dtype=torch.int64))

    def rollout_tail(self) -> TensorDict | None:
        """Read the next observation for bootstrapping before the actor decides on it."""
        if self._record is None:
            return None
        tail = self._record.clone()
        self._stamp(tail)
        tail.set(K.MASK_VALID_ACTION, torch.zeros_like(tail.get(K.VALID)))
        return self._conform(tail)

    def _write(self, rec: TensorDict, sinks: Sequence[StepSink]) -> None:
        self._stamp(rec)
        full = self._conform(rec)
        for sink in sinks:
            sink.write(full)
            if not any(s is sink for s in self._episode["sinks"]):
                self._episode["sinks"].append(sink)

    def _poll_weights(self) -> None:
        if self.sync is not None:
            packet = self.sync.poll()
            if packet is not None:
                self.actor.load_weights(packet)

    def collect(self, target: CollectTarget, sinks: Sequence[str] | Literal["all"] = "all") -> CollectReport:
        if target.steps is None and target.episodes is None and not target.finish_episode:
            raise ValueError("CollectTarget needs steps, episodes or finish_episode")
        self.resume()
        out = [self.sinks[n] for n in (self.sinks if sinks == "all" else sinks)]
        start, steps, done = time.monotonic(), 0, []
        while not self._target_met(target, steps, len(done)):
            if self._record is None:
                self._start_episode()
            assert self._record is not None
            self._poll_weights()
            rec = self._record
            decision = self.actor.act(rec, self.counters.snapshot())
            rec.update(decision)
            self._write(rec, out)
            nxt = self.env.step(decision)
            steps += 1
            self.counters.add_env_steps(1)
            self._episode["t"] += 1
            self._episode["return"] += float(nxt.get(K.REWARD).sum())
            health = self.env.health()
            if not health.ok:
                done.append(self._end_invalid(nxt, out, health.invalid_from_t))
            elif bool(nxt.get(K.TERMINATED).any() or nxt.get(K.TRUNCATED).any()):
                done.append(self._end_episode(nxt, out))
            else:
                self._record = nxt
        return CollectReport(steps=steps, episodes=done, wall_s=time.monotonic() - start)

    def _target_met(self, target: CollectTarget, steps: int, episodes: int) -> bool:
        """Episodes: stop after that many. Steps: stop after that many, or at the next episode end with
        ``finish_episode``. ``finish_episode`` alone: stop at the end of the current (or next) episode."""
        mid_episode = self._record is not None
        if target.episodes is not None:
            return episodes >= target.episodes
        if target.steps is not None:
            return steps >= target.steps and not (target.finish_episode and mid_episode)
        return steps > 0 and not mid_episode

    def _summary(
        self,
        terminated: bool,
        truncated: bool,
        valid: bool,
        invalid_from_t: int | None = None,
        extra: dict | None = None,
    ) -> EpisodeSummary:
        return EpisodeSummary(
            episode_id=self._episode["id"],
            length=self._episode["t"],
            return_=self._episode["return"],
            terminated=terminated,
            truncated=truncated,
            valid=valid,
            invalid_from_t=invalid_from_t,
            tags=self.tags,
            extra=extra or {},
        )

    def _end_invalid(self, final: TensorDict, sinks: Sequence[StepSink], t_from: int | None) -> EpisodeSummary:
        """The env reported a fault: end the episode as truncated with an invalid final record and report
        the invalid interval ``[t_from, end]`` (01 §4.4; the episode start when the fault time is unknown)."""
        t_from = 0 if t_from is None else max(0, min(int(t_from), self._episode["t"]))
        final.set(K.TRUNCATED, torch.ones_like(final.get(K.TRUNCATED)))
        final.set(K.VALID, torch.zeros_like(final.get(K.VALID)))
        final.set(K.MASK_VALID_ACTION, torch.zeros_like(final.get(K.VALID)))
        for sink in self._episode["sinks"]:
            sink.invalidate(self._episode["id"], t_from)
        return self._end_episode(final, sinks, invalid_from_t=t_from)

    def _end_episode(
        self, final: TensorDict, sinks: Sequence[StepSink], invalid_from_t: int | None = None
    ) -> EpisodeSummary:
        """Store the final record with a placeholder action (01 §4) and close the episode in every sink."""
        noop = self.actor.action_spec.zero(final.batch_size)
        for k, v in noop.items(include_nested=True, leaves_only=True):
            final.set((*K.ACTION, *K.as_key(k)), v)
        final.set(K.BEHAVIOR_POLICY_VERSION, torch.full(final.batch_size, self.actor.policy_version))
        final.update(self.actor.state())  # recurrent state before the final record (04 §1.1); empty if stateless
        self._write(final, sinks)
        info = getattr(self.env, "episode_info", None)  # optional env extras (wins, reward per term, ...)
        summary = self._summary(
            terminated=bool(final.get(K.TERMINATED).any()),
            truncated=bool(final.get(K.TRUNCATED).any()),
            valid=bool(final.get(K.VALID).all()),
            invalid_from_t=invalid_from_t,
            extra=dict(info()) if info is not None else None,
        )
        for sink in self._episode["sinks"]:
            sink.end_episode(summary)
        self.counters.episodes += 1
        self._record = None
        return summary
