"""``AsyncDriver`` (06 §5): the learner in its own process, talking to the collector only through sinks, weights
and counters."""

import time

import pytest

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.agent.selectors import Uniform
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.runners.async_driver import AsyncDriver, QueueSink, SharedWeightSync
from hollow_knight_rl_plus.runners.build import build_run
from hollow_knight_rl_plus.runners.collector import CollectTarget
from hollow_knight_rl_plus.runners.driver import ScheduleError
from hollow_knight_rl_plus.runners.schedule import CollectSpec, LearnSpec, Phase


def build(*overrides, driver="AsyncDriver"):
    cfg = compose(["env.size=36", "schedule=tiny", "run.device=cpu", f"driver._target_={driver}", *overrides])
    return build_run(cfg, plugins.registry(), device="cpu")


def test_the_async_driver_realises_a_schedule_like_the_sync_one():
    sync, async_ = build(driver="SyncDriver"), build()
    assert isinstance(async_.runner.driver, AsyncDriver)
    reports = [b.runner.run(b.schedule) for b in (sync, async_)]
    assert sync.runner.counters.updates == async_.runner.counters.updates == {"main": 6}
    assert sync.runner.counters.env_steps == async_.runner.counters.env_steps
    assert all("main/loss/td" in r.metrics and "eval/return_mean" in r.metrics for r in reports)
    # the collector's sinks and weight sync are its own again after the run
    assert not isinstance(async_.runner.collector.sinks["replay"], QueueSink)
    assert not isinstance(async_.runner.collector.sync, SharedWeightSync)
    assert async_.runner.collector.actor.policy_version >= 1  # weights from the learner process reached the actor


def test_rainbow_learns_while_collecting_and_the_ratio_holds_per_phase():
    fast = ("after.target.every=50", "optimize.optimizer.lr=1e-3", "prepare.nstep.gamma=0.5")  # as tests/helpers
    b = build("buffer.capacity=20000", "env.episode_length=12", *(f"algo.programs.main.stages.{o}" for o in fast))
    schedule = [
        Phase("warmup", {"env_steps": 500}, CollectSpec(selector=Uniform(), target=CollectTarget(steps=50))),
        Phase(
            "train",
            {"env_steps": 2500},
            CollectSpec(mode="train", target=CollectTarget(steps=16)),
            LearnSpec(ratio=0.25, trigger="continuous"),
        ),
        Phase("eval", {"phase.episodes": 20}, CollectSpec(mode="eval", sinks=[], target=CollectTarget(episodes=1))),
    ]
    report = b.runner.run(schedule)
    assert b.runner.counters.updates["main"] == 500  # 0.25 × 2000 steps, finished before the phase ended
    assert b.runner.collector.actor.policy_version > 50  # one publish per chunk of updates
    assert report.metrics["eval/return_mean"] >= 11.0, report.metrics  # optimum 12, random ≈ 4


def test_a_learn_only_phase_runs_until_its_update_target():
    b = build("buffer.capacity=5000")
    schedule = [
        Phase("warmup", {"env_steps": 300}, CollectSpec(selector=Uniform(), target=CollectTarget(steps=50))),
        Phase("offline", {"updates.main": 40}, None, LearnSpec(trigger="now", per_trigger=8)),
    ]
    b.runner.run(schedule)
    assert 40 <= b.runner.counters.updates["main"] <= 40 + 8 * 4  # at most the chunks already in flight


def test_on_policy_programs_need_the_sync_driver():
    b = build("algo=ppo", "schedule=tiny_onpolicy")
    with pytest.raises(ScheduleError, match="on-policy"):
        b.runner.run(b.schedule)


def test_a_failure_in_the_learner_process_is_raised_here():
    b = build()
    schedule = [Phase("offline", {"updates.main": 5}, None, LearnSpec(trigger="now", per_trigger=1))]  # no data
    with pytest.raises(RuntimeError, match="learner process failed"):
        b.runner.run(schedule)


def test_a_budget_counts_per_program_as_in_the_sync_driver():
    from tests.components.test_world_model import SMALL

    wm = ["algo=dreamer", "model.modules.wm_decoder.shape=[1,36,36]", *SMALL]
    sync, async_ = build(*wm, driver="SyncDriver"), build(*wm)
    for b in (sync, async_):
        b.runner.run(b.schedule)
    assert sync.runner.counters.updates == async_.runner.counters.updates == {"world_model": 6, "behavior": 6}


def test_an_unbounded_continuous_phase_ends_at_its_boundary():
    b = build("buffer.capacity=5000")
    schedule = [
        Phase("warmup", {"env_steps": 200}, CollectSpec(selector=Uniform(), target=CollectTarget(steps=50))),
        Phase(
            "train", {"env_steps": 400}, CollectSpec(target=CollectTarget(steps=50)), LearnSpec(trigger="continuous")
        ),
    ]
    b.runner.run(schedule)  # used to wait for the learner forever (its budget is unlimited)
    assert b.runner.counters.env_steps >= 400


def test_weights_arrive_with_the_acting_step_state_of_their_publish():
    import torch

    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleDict({"enc": torch.nn.Linear(2, 2)})
    sync = SharedWeightSync(model, ["enc"])
    count = torch.zeros(1)
    sync.publish(model, 0, {"norm": {"n": count}})
    count += 1  # the learner keeps updating its own state in place
    sync.publish(model, 1, {"norm": {"n": count}})
    count += 1
    packet = None
    for _ in range(1000):  # never blocks: None until the version's state has arrived
        packet = packet or sync.poll()
        if packet is not None:
            break
        time.sleep(0.001)
    assert packet is not None and packet.version == 1 and packet.steps["norm"]["n"].item() == 1.0
    count += 1
    assert packet.steps["norm"]["n"].item() == 1.0  # a delivered packet is a snapshot
    assert sync.poll() is None
    sync.publish(model, 2, {})
    for _ in range(1000):
        if (later := sync.poll()) is not None:
            break
        time.sleep(0.001)
    assert later.version == 2 and later.steps == {}  # exactly that publish's state
