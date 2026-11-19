"""Regression tests for the integration seams found in the M1 review: each drives the wired path end to end."""

import tempfile
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.agent.schedules import Linear
from hollow_knight_rl_plus.agent.selectors import (
    ActionSelector,
    Greedy,
    MaskedEpsilonGreedy,
    MaskedGreedy,
    MaskedUniform,
    Uniform,
)
from hollow_knight_rl_plus.components.after import UpdatePriorities
from hollow_knight_rl_plus.components.targets import MaskedArgmax
from hollow_knight_rl_plus.core.counters import Counters, CounterSnapshot
from hollow_knight_rl_plus.core.env import EnvHealth
from hollow_knight_rl_plus.core.events import Event
from hollow_knight_rl_plus.core.learning import UpdateBudget, WindowLayout
from hollow_knight_rl_plus.core.specs import Binary
from hollow_knight_rl_plus.data.replay import AnchorSampler
from hollow_knight_rl_plus.data.sinks import BufferSink
from hollow_knight_rl_plus.envs.base.gym_adapter import GymAdapter
from hollow_knight_rl_plus.envs.sim.mock import MockEnv
from hollow_knight_rl_plus.runners.collector import CollectTarget
from hollow_knight_rl_plus.runners.driver import ScheduleError, SyncDriver
from hollow_knight_rl_plus.runners.runner import Runner
from hollow_knight_rl_plus.runners.schedule import CollectSpec, LearnSpec, Phase
from hollow_knight_rl_plus.runtime.logging import CSV_FIELDS, MetricsLogger
from tests.helpers import adapter, build_rainbow


class MaskedAdapter(GymAdapter):
    """MockEnv whose records say only action 0 is legal."""

    def __init__(self, **kw):
        super().__init__(lambda: MockEnv(**kw), seed=0)
        self.record_spec = self.record_spec.set("mask/action", Binary((self.action_spec["index"].n,)))

    def _record(self, *args, **kw):
        rec = super()._record(*args, **kw)
        legal = torch.zeros(1, self.action_spec["index"].n, dtype=torch.bool)
        legal[:, 0] = True
        rec.set(("mask", "action"), legal)
        return rec


class FaultyAdapter(GymAdapter):
    """MockEnv whose watchdog reports a fault after ``fail_at`` steps, invalid from ``t_from``."""

    def __init__(self, fail_at: int, t_from: int | None, **kw):
        super().__init__(lambda: MockEnv(**kw), seed=0)
        self.fail_at, self.t_from, self.steps = fail_at, t_from, 0

    def reset(self):
        self.steps = 0
        return super().reset()

    def step(self, action):
        self.steps += 1
        return super().step(action)

    def health(self):
        return (
            EnvHealth(ok=False, reason="test", invalid_from_t=self.t_from)
            if self.steps == self.fail_at
            else EnvHealth()
        )


def runner_for(env, selector=None, selectors=(), commit="episode", next_action=None, **kw):
    algo, counters, spec, buffer = build_rainbow(
        env, selectors=[selector or Greedy(), *selectors], next_action=next_action
    )
    sink = BufferSink(buffer, commit=commit)
    runner = Runner(
        env, algo, counters, spec, selector or Greedy(), {"replay": sink}, seed=0, phase_selectors=list(selectors), **kw
    )
    return runner, buffer, sink, counters


def test_episodes_do_not_leak_across_phases():
    runner, buffer, sink, _ = runner_for(adapter(episode_length=12))
    schedule = [
        Phase("train", {"env_steps": 5}, CollectSpec(target=CollectTarget(steps=1))),
        Phase("eval", {"phase.episodes": 1}, CollectSpec(mode="eval", sinks=[], target=CollectTarget(episodes=1))),
    ]
    report = runner.run(schedule)
    assert report.metrics["eval/length"] == 12  # a fresh episode, not the tail of the training one
    assert len(buffer) == 5 and not sink._staged  # the cut training episode was committed, nothing leaked


@pytest.mark.parametrize(
    "selector", [MaskedUniform(), MaskedGreedy(), MaskedEpsilonGreedy(1.0)], ids=lambda s: type(s).__name__
)
def test_action_masks_reach_every_masked_selector(selector):
    runner, buffer, _, _ = runner_for(MaskedAdapter(episode_length=6), selector=selector, next_action=MaskedArgmax())
    assert ("mask", "action") in runner.collector.actor.history.keys
    runner.collector.open()
    runner.learner.publish_weights()
    runner.collector.collect(CollectTarget(episodes=4))
    stored = buffer._get(torch.arange(len(buffer)))
    taken = stored["action", "index"][stored["mask", "valid_action"]]
    assert (taken == 0).all(), taken.tolist()
    runner.learner.update(UpdateBudget(updates=2))  # the target's masked greedy action runs too
    runner.collector.close()


def test_target_reads_the_mask_at_the_bootstrap_record_only_when_masked():
    runner, *_ = runner_for(MaskedAdapter(), next_action=MaskedArgmax())
    plan = runner.learner.algorithm.runners["main"].plan
    assert plan.margins[("target", "probs")][1] >= 3  # reach into the future includes mask/action at t + n
    step = plan.stages["targets"][0]
    assert ("mask", "action") in step.requires
    runner, *_ = runner_for(MaskedAdapter())  # default Argmax, as in Rainbow: the mask is not read
    step = runner.learner.algorithm.runners["main"].plan.stages["targets"][0]
    assert ("mask", "action") not in step.requires and ("mask", "action") not in step.optional


def test_phase_selector_inputs_are_planned():
    class NeedsTerminated(ActionSelector):
        requires = (("terminated",),)

        def __call__(self, td, ctx):
            return Uniform()(td, ctx)

    runner, *_ = runner_for(adapter())
    with pytest.raises(ValueError, match="history does not keep"):
        runner.collector.actor.set_selector(NeedsTerminated())
    runner, *_ = runner_for(adapter(), selectors=[NeedsTerminated()])
    runner.collector.actor.set_selector(NeedsTerminated())


@pytest.mark.parametrize("commit", ["episode", "step"])
def test_env_faults_invalidate_and_end_the_episode(commit):
    runner, buffer, _, _ = runner_for(FaultyAdapter(fail_at=4, t_from=2, episode_length=12), commit=commit)
    runner.collector.open()
    runner.learner.publish_weights()
    report = runner.collector.collect(CollectTarget(episodes=1))
    ep = report.episodes[0]
    assert (ep.valid, ep.truncated, ep.invalid_from_t, ep.length) == (False, True, 2, 4)
    stored = buffer._get(torch.arange(len(buffer)))
    if commit == "episode":
        assert stored["t"].tolist() == [0, 1]  # the invalid interval never entered replay
    else:
        assert stored["valid"].tolist() == [True, True, False, False, False]
        assert not buffer.sampler.eligible[2:5].any()
    runner.collector.close()


def test_since_update_gate_opens_before_the_first_update():
    runner, _, _, counters = runner_for(adapter(episode_length=12))
    learn = LearnSpec(trigger="episode_end", per_trigger=1, when={"since_update.main": 20})
    runner.run([Phase("train", {"env_steps": 60}, CollectSpec(target=CollectTarget(episodes=1)), learn)])
    assert counters.updates["main"] >= 1


def test_episode_end_learning_needs_an_episode_boundary_target():
    learn = LearnSpec(trigger="episode_end", ratio=1.0)
    with pytest.raises(ScheduleError, match="parked mid-episode"):
        SyncDriver(Counters()).validate(
            [Phase("x", {"env_steps": 1}, CollectSpec(target=CollectTarget(steps=10)), learn)], True
        )
    SyncDriver(Counters()).validate(
        [Phase("x", {"env_steps": 1}, CollectSpec(target=CollectTarget(steps=10, finish_episode=True)), learn)], True
    )


def test_weight_packets_carry_acting_step_state():
    runner, *_ = runner_for(adapter())
    runner.learner.publish_weights()
    packet = runner.sync.poll()
    assert packet is not None and "frames" in packet.steps


def test_episode_ids_are_unique_across_collectors_sharing_counters():
    counters = Counters()
    ids = [counters.new_episode_id() for _ in range(3)]
    restored = Counters()
    restored.load_state_dict(counters.state_dict())
    assert ids == [0, 1, 2] and restored.new_episode_id() == 3


def test_reopened_env_is_reseeded_differently():
    env = adapter(episode_length=200)

    def rollout():
        env.open()
        env.reset()
        rewards = [
            env.step(TensorDict({("action", "index"): torch.tensor([0])}, batch_size=[1]))["reward"].item()
            for _ in range(60)
        ]
        env.close()
        return rewards

    assert rollout() != rollout()


def test_per_beta_follows_its_schedule():
    sampler = AnchorSampler(prioritized=True, beta=Linear(0.4, 1.0, steps=100))
    sampler.bind(8)
    sampler.on_extend(torch.arange(8), torch.ones(8, dtype=torch.bool))
    sampler.update_priority(torch.arange(8), torch.arange(1.0, 9.0))
    g = torch.Generator().manual_seed(0)
    _, w0 = sampler.sample(64, g, CounterSnapshot(env_steps=0))
    _, w1 = sampler.sample(64, torch.Generator().manual_seed(0), CounterSnapshot(env_steps=100))
    assert w1.min() < w0.min()  # stronger correction at beta = 1
    assert sampler.beta_at(CounterSnapshot(env_steps=50)) == pytest.approx(0.7)


def test_untrainable_positions_get_the_batch_mean_priority():
    sent = {}

    class Source:
        def feedback(self, batch):
            sent["td"] = batch

    batch = TensorDict(
        {
            ("info", "index"): torch.tensor([[5], [7], [-1]]),
            ("aux", "td_error"): torch.tensor([[2.0], [9.0], [4.0]]),
            ("mask", "loss", "nstep"): torch.tensor([[True], [False], [True]]),
            ("mask", "observed"): torch.tensor([[True], [True], [False]]),
        },
        batch_size=[3, 1],
    )

    class Ctx:
        layout = WindowLayout(0, 1, 0)
        source = Source()

    UpdatePriorities()(batch, Ctx())
    assert sent["td"]["info", "index"].tolist() == [[5], [7], [-1]]
    assert sent["td"]["info", "priority"][:2].tolist() == [[2.0], [2.0]]


def test_metrics_logger_writes_long_format():
    path = Path(tempfile.mkdtemp()) / "m.csv"
    log = MetricsLogger(path, every_s=1e9, echo=lambda s: None)
    snap = CounterSnapshot(env_steps=3, episodes=1, updates={"main": 2})
    log(Event("metrics", snap, {"metrics": {"a": 1.0}, "phase": "p"}))
    log(Event("metrics", snap, {"metrics": {"b": 2.0, "env_steps": 3.0}, "phase": "p"}))
    log(Event("run_end", snap, {}))
    rows = path.read_text().splitlines()
    assert rows[0] == ",".join(CSV_FIELDS)
    assert rows[1:] == ["p,3,1,2,a,1.0", "p,3,1,2,b,2.0"]


def test_metrics_logger_steps_per_second_count_from_run_start(monkeypatch):
    import hollow_knight_rl_plus.runtime.logging as logging_mod

    now = [100.0]
    monkeypatch.setattr(logging_mod.time, "monotonic", lambda: now[0])
    lines = []
    log = MetricsLogger(None, every_s=0.0, echo=lines.append)
    now[0] = 150.0  # building and launching take time; it does not count
    log(Event("run_start", CounterSnapshot(env_steps=500), {}))  # a resume starts from its restored counters
    now[0] = 160.0
    log(Event("metrics", CounterSnapshot(env_steps=1500), {"metrics": {}, "phase": "p"}))
    assert "sps=100" in lines[-1]
