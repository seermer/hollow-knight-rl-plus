"""Env adapter, collector, sinks, driver, and a full Rainbow run on MockEnv."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.agent.selectors import EpsilonGreedy, Greedy, Uniform
from hollow_knight_rl_plus.core.conditions import condition
from hollow_knight_rl_plus.core.counters import Counters, CounterSnapshot
from hollow_knight_rl_plus.core.env import EpisodeSummary
from hollow_knight_rl_plus.core.specs import Bounded, Categorical, Composite, MultiCategorical, Unbounded
from hollow_knight_rl_plus.data.replay import ReplayBuffer
from hollow_knight_rl_plus.data.sinks import BufferSink
from hollow_knight_rl_plus.envs.base.spaces import from_gymnasium, to_gymnasium
from hollow_knight_rl_plus.runners.collector import CollectTarget, record_spec
from hollow_knight_rl_plus.runners.driver import ScheduleError, SyncDriver
from hollow_knight_rl_plus.runners.runner import Runner
from hollow_knight_rl_plus.runners.schedule import CollectSpec, LearnSpec, Phase
from tests.helpers import adapter, build_rainbow


def test_adapter_records_follow_alignment():
    env = adapter(episode_length=3)
    assert env.record_spec["obs/pixels"].shape == (1, 8, 8) and env.record_spec["reward"].meta.privileged
    assert env.action_spec["index"] == Categorical(3)
    env.open()
    first = env.reset()
    assert first.batch_size == (1,) and first["is_init"].item() and first["reward"].item() == 0
    recs = [first]
    for _ in range(3):
        level = int(recs[-1]["obs", "pixels"][0, 0, 0, 0])
        good = (level - 20) // 110
        recs.append(env.step(TensorDict({("action", "index"): torch.tensor([good])}, batch_size=[1])))
    assert [r["reward"].item() for r in recs] == [0.0, 1.0, 1.0, 1.0]  # reward arrives with the next record
    assert [r["terminated"].item() for r in recs] == [False, False, False, True]
    assert [r["mask", "valid_action"].item() for r in recs] == [True, True, True, False]
    env.close()


def test_space_converters_round_trip():
    for space in (
        gym.spaces.Discrete(5),
        gym.spaces.MultiDiscrete([3, 2]),
        gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32),
        gym.spaces.Box(0, 255, (4, 4), dtype=np.uint8),
    ):
        spec = from_gymnasium(space)
        assert from_gymnasium(to_gymnasium(spec)) == spec
    assert isinstance(from_gymnasium(gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)), Bounded)
    assert isinstance(from_gymnasium(gym.spaces.MultiDiscrete([3, 2])), MultiCategorical)
    with pytest.raises(TypeError):
        from_gymnasium(gym.spaces.Text(5))


def test_conditions():
    c = CounterSnapshot(env_steps=100, updates={"main": 7}, since_update={"main": 30})
    assert condition({"env_steps": 100})(c, {}) and not condition({"env_steps": 101})(c, {})
    assert condition({"updates.main": 7})(c, {}) and condition({"since_update.main": 30})(c, {})
    assert condition({"all": [{"env_steps": 1}, {"not": {"episodes": 1}}]})(c, {})
    assert condition({"any": [{"env_steps": 1e9}, {"metric": "eval/return", "gte": 5}]})(c, {"eval/return": 6})
    assert not condition({"metric": "eval/return", "gte": 5})(c, {})
    assert not condition(None)(c, {})
    with pytest.raises(ValueError):
        condition({"env_steps": 1, "episodes": 2})
    with pytest.raises(ValueError):
        condition({"bogus": 1})


def test_collector_writes_aligned_episodes_into_replay():
    env = adapter(episode_length=4)
    selectors = [Greedy(), EpsilonGreedy(0.5)]
    algo, counters, spec, buffer = build_rainbow(env, selectors=selectors)
    runner = Runner(env, algo, counters, spec, Greedy(), {"replay": BufferSink(buffer)}, seed=0)
    runner.collector.open()
    runner.learner.publish_weights()
    runner.collector.actor.set_selector(EpsilonGreedy(0.5))
    report = runner.collector.collect(CollectTarget(episodes=2))
    assert [e.length for e in report.episodes] == [4, 4] and report.steps == 8
    assert counters.env_steps == 8 and counters.episodes == 2 and len(buffer) == 10  # 2 × (4 + final record)
    stored = buffer._get(torch.arange(10))
    assert stored["episode_id"].tolist() == [0] * 5 + [1] * 5
    assert stored["t"].tolist() == [0, 1, 2, 3, 4] * 2
    assert stored["mask", "valid_action"].tolist() == [True] * 4 + [False] + [True] * 4 + [False]
    assert (stored["behavior", "policy_version"] == 0).all()
    assert (stored["behavior", "epsilon"][stored["mask", "valid_action"]] == 0.5).all()
    # steps target with finish_episode stops at the next episode end
    report = runner.collector.collect(CollectTarget(steps=1, finish_episode=True))
    assert report.steps == 4 and len(report.episodes) == 1
    runner.collector.close()


def test_buffer_sink_invalidation_modes():
    env = adapter(episode_length=5)
    _, _, spec, buffer = build_rainbow(env)
    sink = BufferSink(buffer, commit="episode")
    rec = spec.zero((1,))
    for t in range(6):
        r = rec.clone()
        r["t"] = torch.tensor([t])
        r["valid"] = torch.tensor([True])
        sink.write(r)
    sink.invalidate(0, 3)
    sink.end_episode(EpisodeSummary(0, 5, 0.0, True, False))
    assert len(buffer) == 3  # the invalid tail never entered replay

    step_buf = ReplayBuffer(spec, 50)
    step_sink = BufferSink(step_buf, commit="step")
    for t in range(6):
        r = rec.clone()
        r["episode_id"] = torch.tensor([7])
        r["t"] = torch.tensor([t])
        r["valid"] = torch.tensor([True])
        step_sink.write(r)
    step_sink.invalidate(7, 2)
    assert step_buf._get(torch.arange(6))["valid"].tolist() == [True, True, False, False, False, False]
    assert not step_buf.sampler.eligible[2:6].any()


def test_driver_rejects_unrealisable_schedules():
    driver = SyncDriver(Counters())
    collect = CollectSpec()
    with pytest.raises(ScheduleError, match="async"):
        driver.validate([Phase("x", {"env_steps": 1}, collect, LearnSpec(trigger="continuous", ratio=1))], True)
    with pytest.raises(ScheduleError, match="cannot park"):
        driver.validate([Phase("x", {"env_steps": 1}, collect, LearnSpec(ratio=1))], can_park=False)
    with pytest.raises(ScheduleError, match="ratio or per_trigger"):
        driver.validate([Phase("x", {"env_steps": 1}, collect, LearnSpec())], True)
    with pytest.raises(ScheduleError, match="neither"):
        driver.validate([Phase("x", {"env_steps": 1})], True)
    with pytest.raises(ScheduleError, match="every_k_steps"):
        driver.validate([Phase("x", {"env_steps": 1}, collect, LearnSpec(trigger="every_k_steps", ratio=1))], True)


def test_rainbow_learns_mock_env_end_to_end():
    env = adapter(episode_length=12)
    algo, counters, spec, buffer = build_rainbow(env, capacity=20_000)
    runner = Runner(env, algo, counters, spec, Greedy(), {"replay": BufferSink(buffer)}, seed=0)
    schedule = [
        Phase("warmup", {"env_steps": 500}, CollectSpec(selector=Uniform())),
        Phase("train", {"env_steps": 2500}, CollectSpec(mode="train"), LearnSpec(ratio=0.25, trigger="episode_end")),
        Phase("eval", {"episodes": 230}, CollectSpec(mode="eval", sinks=[], tags=("eval",))),
    ]
    report = runner.run(schedule)
    assert counters.updates["main"] == pytest.approx(0.25 * 2000, abs=2)
    assert runner.learner.version > 100  # one publish per learn trigger (an episode end), plus version 0
    assert report.metrics["eval/return"] >= 11.0, report.metrics  # optimum 12, random ≈ 4
    assert len(buffer) < 2500 + 300  # eval episodes went to no sink


def test_unknown_record_keys_are_rejected():
    env = adapter()
    algo, counters, spec, buffer = build_rainbow(env)  # spec without behavior/epsilon
    runner = Runner(env, algo, counters, spec, EpsilonGreedy(0.1), {"replay": BufferSink(buffer)})
    runner.collector.open()
    runner.learner.publish_weights()
    with pytest.raises(KeyError, match="behavior/epsilon"):
        runner.collector.collect(CollectTarget(steps=1))
    runner.collector.close()


def test_spec_union_over_selectors():
    env = adapter()
    spec = record_spec(env.record_spec, env.action_spec, [Greedy(), EpsilonGreedy(0.1)])
    assert spec["behavior/epsilon"] == Unbounded() and spec["action/index"] == Categorical(3)
    assert isinstance(spec, Composite) and spec["behavior/policy_version"].dtype == torch.int64


def test_runner_can_run_twice_and_abandons_open_episodes():
    env = adapter(episode_length=50)
    algo, counters, spec, buffer = build_rainbow(env)
    runner = Runner(env, algo, counters, spec, Greedy(), {"replay": BufferSink(buffer)}, seed=0)
    first = [Phase("a", {"env_steps": 10}, CollectSpec(target=CollectTarget(steps=10)))]
    runner.run(first)
    assert len(buffer) == 10  # the open episode was abandoned at close and committed without a final record
    runner.run([Phase("b", {"env_steps": 20}, CollectSpec(target=CollectTarget(steps=10)))])
    stored = buffer._get(torch.arange(20))
    assert stored["episode_id"].tolist() == [0] * 10 + [1] * 10 and stored["is_init"][10].item()


@pytest.mark.parametrize(
    "override, match",
    [
        ("schedule.phases.1.learn.trigger=episode_ends", "unknown learn.trigger"),
        ("+schedule.phases.1.learn.programs=[mian]", "mian"),
        ("schedule.phases.1.collect.mode=evaluate", "unknown collect.mode"),
    ],
)
def test_schedule_fields_every_driver_shares_are_checked_at_build(override, match):
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.cli import compose
    from hollow_knight_rl_plus.runners.build import BuildError, build_run

    with pytest.raises(BuildError, match=match):
        build_run(compose(["schedule=tiny", "env.size=36", "run.device=cpu", override]), plugins.registry())


def test_the_buffer_is_a_config_target():
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.cli import compose
    from hollow_knight_rl_plus.data.replay import ReplayBuffer
    from hollow_knight_rl_plus.runners.build import build_run

    b = build_run(
        compose(["schedule=tiny", "env.size=36", "run.device=cpu", f"+buffer._target_={__name__}.SmallReplay"]),
        plugins.registry(),
    )
    buffer = b.runner.collector.sinks["replay"].buffer
    assert isinstance(buffer, SmallReplay) and isinstance(buffer, ReplayBuffer)


class SmallReplay(ReplayBuffer):
    """A swapped-in buffer (any class meeting the Buffer contract)."""
