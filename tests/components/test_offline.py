"""Offline presets on recorded episodes: behaviour cloning and CQL-regularised Rainbow learn from the same files."""

from pathlib import Path

import torch
from tensordict import TensorDict

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.core.env import EpisodeSummary
from hollow_knight_rl_plus.data.episodes import EpisodeFileSink
from hollow_knight_rl_plus.envs.sim.mock import mock
from hollow_knight_rl_plus.runners.build import build_run

SIZE = 36


def expert_episodes(root: Path, episodes: int = 30) -> None:
    """MockEnv played perfectly (the frame's brightness names the paying action), written as episode files."""
    env = mock(size=SIZE, seed=0)
    env.open()
    sink = EpisodeFileSink(root=str(root), keep_last=1000, min_free_gb=0.0)
    for eid in range(episodes):
        rec, t, ret = env.reset(), 0, 0.0
        while True:
            good = (int(rec["obs", "pixels"][0, 0, 0, 0]) - 20) // 110
            rec.update(
                {
                    ("action", "index"): torch.tensor([good]),
                    K.BEHAVIOR_POLICY_VERSION: torch.tensor([0]),
                    K.EPISODE_ID: torch.tensor([eid]),
                    K.T: torch.tensor([t]),
                }
            )
            sink.write(rec)
            if bool(rec["terminated"].any()):
                break
            rec = env.step(TensorDict({("action", "index"): torch.tensor([good])}, batch_size=[1]))
            ret += float(rec["reward"].sum())
            t += 1
        sink.end_episode(EpisodeSummary(eid, t, ret, True, False, True, None, ("demo",), {}))
    sink.close()
    env.close()


def build(*overrides):
    return build_run(compose([f"env.size={SIZE}", "run.device=cpu", *overrides]), plugins.registry(), device="cpu")


def test_behaviour_cloning_imitates_recorded_play(tmp_path):
    expert_episodes(tmp_path)
    root = str(tmp_path).replace("\\", "/")
    b = build(
        "algo=bc",
        "schedule=offline_tiny",
        f"dataset.roots=['{root}']",
        "dataset.tags=[demo]",
        "schedule.phases.0.until={updates.main:300}",
        "schedule.phases.0.learn.per_trigger=100",
        "schedule.phases.1.until={phase.episodes:5}",
    )
    report = b.runner.run(b.schedule)
    assert report.metrics["main/metric/bc/accuracy"] > 0.95
    assert report.metrics["eval/return_mean"] >= 11.0, report.metrics


def test_the_same_files_feed_conservative_offline_value_learning(tmp_path):
    expert_episodes(tmp_path, episodes=10)
    root = str(tmp_path).replace("\\", "/")
    b = build(
        "schedule=offline_tiny",
        "+trick=[cql]",
        "~algo.programs.main.source",
        f"+algo.programs.main.source={{_target_:DatasetSource,roots:['{root}']}}",
    )
    assert [p.trick for p in b.patches] == ["cql"]
    report = b.runner.run(b.schedule)
    assert b.runner.counters.updates["main"] == 20 and "main/loss/cql" in report.metrics


def test_offline_then_online_trains_one_model_with_two_programs(tmp_path):
    expert_episodes(tmp_path, episodes=10)
    root = str(tmp_path).replace("\\", "/")
    b = build("+experiment=offline_to_online", "schedule=offline_online_tiny", f"dataset.roots=['{root}']")
    report = b.runner.run(b.schedule)
    updates = b.runner.counters.updates
    assert updates["pretrain"] == 20 and updates["main"] >= 2
    assert "pretrain/loss/td" in report.metrics and "main/loss/td" in report.metrics
    assert b.runner.collector.actor.policy_version > 2  # online acting used weights published after pretraining


def _buffer_at_train_start(*overrides) -> tuple[int, int]:
    """Run a uniform warm-up, then PPO's schedule; return the buffer size when the train phase starts and the
    number of PPO updates."""
    from hollow_knight_rl_plus.agent.selectors import Uniform
    from hollow_knight_rl_plus.runners.collector import CollectTarget
    from hollow_knight_rl_plus.runners.schedule import CollectSpec, Phase

    b = build("algo=ppo", "schedule=tiny_onpolicy", *overrides)
    warmup = Phase("warmup", {"env_steps": 40}, CollectSpec(selector=Uniform(), target=CollectTarget(steps=40)))
    buffer = b.runner.collector.sinks["replay"].buffer
    seen = {}
    enter = b.runner.driver._enter

    def spy(phase, collector):
        enter(phase, collector)
        seen[phase.name] = len(buffer)

    b.runner.driver._enter = spy
    b.runner.run([warmup, *b.schedule])
    return seen["train"], b.runner.counters.updates["main"]


def test_clear_buffer_on_entering_a_phase_keeps_warmup_out_of_ppo_rollouts():
    kept, _ = _buffer_at_train_start()
    assert kept >= 40  # without it, the random warm-up would sit in the first rollout
    cleared, updates = _buffer_at_train_start("+schedule.phases.0.on_enter=[clear_buffer]")
    assert cleared == 0 and updates >= 1
