"""The demo recorder (spec 03 §6): a person plays, the env records what they saw, pressed and got.

The env runs in its human input mode: it injects nothing, steps at the realtime clock and reports in every record
what the game read as pressed during the tick before it (``input/<name>``). The recorder turns the inputs of the
tick after record ``t`` into record ``t``'s action with the action codec (``encode``), so demonstrations line up
with agent episodes: same observations, rewards, episode ends and action set. A tick whose input combination the
codec cannot represent keeps its record (with its inputs), but gets the no-op placeholder and
``mask/valid_action = False``, so learning never treats it as a real action. The codec first cleans inputs that
change nothing it can express (``MacroDiscrete.clean``); the raw inputs stay in ``input/*``.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from tensordict import TensorDict

from ..core import keys as K
from ..core.env import EpisodeSummary, StepSink

log = logging.getLogger(__name__)


@dataclass
class RecordReport:
    episodes: list[EpisodeSummary] = field(default_factory=list)
    steps: int = 0
    unrepresentable: int = 0
    combos: Counter = field(default_factory=Counter)  # input combinations the codec could not represent

    def summary(self) -> str:
        n = max(self.steps, 1)
        top = ", ".join(f"{'+'.join(sorted(c)) or 'none'} x{k}" for c, k in self.combos.most_common(5))
        wins = sum(float(e.extra.get("win", 0) or 0) > 0 for e in self.episodes)
        return (
            f"{len(self.episodes)} episodes ({wins} won), {self.steps} steps; "
            f"{self.unrepresentable} steps ({self.unrepresentable / n:.1%}) had inputs the action set cannot "
            f"represent" + (f": {top}" if top else "")
        )


class DemoRecorder:
    """Records ``episodes`` demonstrations from ``env`` (an ``HKEnv`` in ``input_mode="human"``, or any env that
    writes ``input/*`` and has a ``codec`` with ``encode_pressed``) into ``sinks`` (episode files)."""

    def __init__(
        self,
        env: Any,
        sinks: Sequence[StepSink],
        episodes: int = 5,
        tags: Sequence[str] = ("demo",),
        first_episode_id: int = 0,
    ) -> None:
        if getattr(env, "input_mode", "human") != "human":
            raise ValueError("the demo recorder needs the env in input_mode='human' (it must not inject input)")
        self.env, self.sinks, self.episodes, self.tags = env, list(sinks), int(episodes), tuple(tags)
        self.codec = env.codec
        self._next_id = int(first_episode_id)

    def _pressed(self, rec: TensorDict) -> frozenset[str]:
        inputs = rec.get(K.INPUT, None)
        if inputs is None:
            raise KeyError("the env's records have no input/* (what was pressed); it cannot record demonstrations")
        return frozenset(k for k, v in inputs.items() if bool(v.reshape(-1)[0]))

    def _write(self, rec: TensorDict, eid: int, t: int) -> None:
        rec.set(K.EPISODE_ID, torch.full(rec.batch_size, eid, dtype=torch.int64))
        rec.set(K.T, torch.full(rec.batch_size, t, dtype=torch.int64))
        rec.set(K.BEHAVIOR_POLICY_VERSION, torch.full(rec.batch_size, -1, dtype=torch.int64))  # not a policy
        for sink in self.sinks:
            sink.write(rec)

    def run(self) -> RecordReport:
        report = RecordReport()
        noop = self.env.action_spec.zero(torch.Size([1]))
        try:
            self.env.open()  # inside: an env that fails while opening (after launching the game) is still closed
            for _ in range(self.episodes):
                report.episodes.append(self._episode(report, noop))
                log.info("demo %d/%d: %s", len(report.episodes), self.episodes, report.summary())
        except KeyboardInterrupt:
            log.info("recording stopped; the episode in progress is discarded")
        finally:
            for sink in self.sinks:
                sink.flush()
                sink.close()
            self.env.close()
        return report

    def _episode(self, report: RecordReport, noop: TensorDict) -> EpisodeSummary:
        eid, self._next_id = self._next_id, self._next_id + 1
        rec = self.env.reset()
        t, ret = 0, 0.0
        previous: frozenset[str] = frozenset()
        while True:
            nxt = self.env.step(TensorDict({K.ACTION: noop}, batch_size=[1]))
            pressed = self._pressed(nxt)
            action = self.codec.encode_pressed(pressed, previous, tick_s=getattr(self.env, "tick_s", None))
            previous = pressed
            if action is None:
                report.unrepresentable += 1
                report.combos[pressed] += 1
                rec.set(K.MASK_VALID_ACTION, torch.zeros_like(rec.get(K.MASK_VALID_ACTION)))
                action = noop[0]
            for k, v in action.items(include_nested=True, leaves_only=True):
                rec.set((*K.ACTION, *K.as_key(k)), v.reshape(1))
            self._write(rec, eid, t)
            report.steps += 1
            t += 1
            ret += float(nxt.get(K.REWARD).sum())
            health = self.env.health()
            done = bool(nxt.get(K.TERMINATED).any() or nxt.get(K.TRUNCATED).any()) or not health.ok
            if done:
                for k, v in noop.items(include_nested=True, leaves_only=True):
                    nxt.set((*K.ACTION, *K.as_key(k)), v)
                if not health.ok:
                    nxt.set(K.VALID, torch.zeros_like(nxt.get(K.VALID)))
                    nxt.set(K.TRUNCATED, torch.ones_like(nxt.get(K.TRUNCATED)))
                    nxt.set(K.MASK_VALID_ACTION, torch.zeros_like(nxt.get(K.MASK_VALID_ACTION)))
                self._write(nxt, eid, t)
                info = getattr(self.env, "episode_info", None)
                summary = EpisodeSummary(
                    episode_id=eid,
                    length=t,
                    return_=ret,
                    terminated=bool(nxt.get(K.TERMINATED).any()),
                    truncated=bool(nxt.get(K.TRUNCATED).any()),
                    valid=health.ok,
                    invalid_from_t=None if health.ok else health.invalid_from_t,
                    tags=self.tags,
                    extra={**(dict(info()) if info is not None else {}), "recorded_at": time.time()},
                )
                for sink in self.sinks:
                    sink.end_episode(summary)
                return summary
            rec = nxt
