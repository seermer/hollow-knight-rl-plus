"""``hkrl train`` freezes its config and checkpoints the run; ``resume`` continues it and ``eval`` plays it (07 §4)."""

import logging
import shutil
import uuid
from pathlib import Path
from typing import ClassVar

import pytest
import torch

from hollow_knight_rl_plus.cli import compose, evaluate, resume, train
from hollow_knight_rl_plus.runners.checkpoint import checkpoints
from hollow_knight_rl_plus.runners.driver import SyncDriver

# Rainbow on the mock env: warm-up, then training (2 updates per episode), then one eval episode.
TINY = ["algo=rainbow", "schedule=tiny", "env.size=36", "run.device=cpu", "~hooks.tensorboard"]


@pytest.fixture
def out():
    d = Path("outputs/test_scratch") / uuid.uuid4().hex[:8]
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_a_finished_run_is_frozen_and_checkpointed(out):
    train(compose([*TINY, "hooks.checkpoint.every={updates: 4}"]), out)
    assert (out / "config.yaml").exists() and (out / "result.json").exists()
    saved = checkpoints(out)
    assert 1 <= len(saved) <= 3  # keep: 3
    state = torch.load(saved[-1], weights_only=False)
    assert {"algorithm", "counters", "rng"} <= set(state)
    assert state["counters"]["phase"] == "eval"
    replays = sorted(p.name for p in (out / "checkpoints").glob("*.replay.pt"))
    assert replays == [saved[-1].with_suffix(".replay.pt").name]  # only the newest keeps the replay


def crash_in(phase_name):
    """A driver that fails once it reaches ``phase_name``, as a run whose resets keep failing would."""
    real = SyncDriver._run_phase

    def run_phase(self, phase, collector, learner, report):
        if phase.name == phase_name:
            raise RuntimeError("resets keep failing")
        return real(self, phase, collector, learner, report)

    return run_phase


def test_a_failed_run_is_checkpointed_and_resumes_where_it_stopped(out, monkeypatch):
    monkeypatch.setattr(SyncDriver, "_run_phase", crash_in("eval"))
    with pytest.raises(RuntimeError, match="resets keep failing"):
        train(compose(TINY), out)
    saved = torch.load(checkpoints(out)[-1], weights_only=False)["counters"]
    assert saved["phase"] == "eval" and saved["updates"]["main"] >= 2
    monkeypatch.undo()

    result = resume(out)
    assert result["metrics"]["eval/episodes"] == 1.0  # only the eval phase ran again
    final = torch.load(checkpoints(out)[-1], weights_only=False)["counters"]
    assert final["updates"] == saved["updates"]  # no training phase was repeated
    assert final["env_steps"] > saved["env_steps"] and final["next_episode_id"] > saved["next_episode_id"]


def test_eval_plays_a_checkpoint_without_learning(out):
    train(compose(TINY), out)
    before = torch.load(checkpoints(out)[-1], weights_only=False)["counters"]["updates"]
    result = evaluate(out)
    assert result["metrics"]["eval/episodes"] == 1.0
    assert (Path(result["checkpoint"]).parent.parent / f"eval-{checkpoints(out)[-1].stem}" / "result.json").exists()
    assert torch.load(checkpoints(out)[-1], weights_only=False)["counters"]["updates"] == before  # nothing saved


class Counting:
    """A user hook from config: counts events by kind; told the run directory."""

    seen: ClassVar[dict] = {}

    def __init__(self, output_dir=None):
        Counting.seen = {"output_dir": output_dir}

    def __call__(self, event):
        Counting.seen[event.kind] = Counting.seen.get(event.kind, 0) + 1


def test_hooks_come_from_config(out):
    """06 §6: hooks.<name> builds any EventHook; ~hooks.<name> removes a default one."""
    train(compose([*TINY, f"+hooks.count={{_target_: {__name__}.Counting}}"]), out)
    assert Counting.seen["output_dir"] == str(out) and Counting.seen["run_end"] == 1
    assert (out / "metrics.csv").exists() and not (out / "tb").exists()  # log kept, tensorboard removed


def test_hkrl_list_shows_presets_and_tricks():
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.cli import config_options

    options = config_options(plugins.registry().config_dirs)
    assert {"rainbow", "ppo"} <= set(options["algo"]) and set(options["trick"]) == {"cql", "drq"}


def test_save_and_load_round_trip_the_learner_counters_and_replay(out):
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.runners.build import build_run
    from hollow_knight_rl_plus.runners.checkpoint import load, save

    def fresh():
        return build_run(compose(TINY), plugins.registry(), device="cpu")

    a = fresh()
    a.runner.run(a.schedule)
    path = save(a, out)
    b = fresh()
    load(b, path)
    pa, pb = a.algorithm.model.state_dict(), b.algorithm.model.state_dict()
    assert all(torch.equal(pa[k], pb[k]) for k in pa)
    assert b.runner.counters.state_dict()["updates"] == a.runner.counters.state_dict()["updates"]
    buffer_a, buffer_b = a.runner.collector.sinks["replay"].buffer, b.runner.collector.sinks["replay"].buffer
    assert len(buffer_b) == len(buffer_a) > 0
    assert torch.equal(b.runner.collector.actor.rng.get_state(), a.runner.collector.actor.rng.get_state())
    for name, runner in a.algorithm.runners.items():
        assert torch.equal(b.algorithm.runners[name].rng.get_state(), runner.rng.get_state())


def test_learning_steps_draw_fresh_randomness_each_update():
    """One generator per program for the run: augmentation does not repeat the same draws every update."""
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.runners.build import build_run

    run = build_run(compose(TINY), plugins.registry(), device="cpu")
    runner = next(iter(run.algorithm.runners.values()))
    first, second = runner.context().rng, runner.context().rng
    assert first is second is runner.rng
    assert not torch.equal(torch.rand(4, generator=first), torch.rand(4, generator=second))


def test_pruning_keeps_the_highest_update_counts(out):
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.runners.build import build_run
    from hollow_knight_rl_plus.runners.checkpoint import save

    run = build_run(compose(TINY), plugins.registry(), device="cpu")
    for n in (1, 2, 3, 10):  # 10 after 3: numeric order, not text order
        run.runner.counters.updates = {"main": n}
        save(run, out, keep=3)
    assert [p.name for p in checkpoints(out)] == ["ckpt-000000002.pt", "ckpt-000000003.pt", "ckpt-000000010.pt"]
    assert [p.name for p in (out / "checkpoints").glob("*.replay.pt")] == ["ckpt-000000010.replay.pt"]


class CrashInTraining:
    """Fails the run at the second training episode while ``armed``, as a game whose resets start failing would."""

    armed: ClassVar[bool] = True

    def __call__(self, event):
        c = event.counters
        if CrashInTraining.armed and event.kind == "episode_end" and c.phase == "train" and c.phase_episodes >= 2:
            raise RuntimeError("resets keep failing")


def test_a_resume_in_the_middle_of_a_phase_continues_it(out):
    """07 §4: the resumed phase keeps its episodes for its summary and does not run on_enter again."""
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.cli import _frozen
    from hollow_knight_rl_plus.runners.build import build_run
    from hollow_knight_rl_plus.runners.checkpoint import load

    overrides = [
        *TINY,
        "~schedule.phases.1.until",
        "+schedule.phases.1.until={phase.episodes: 3}",
        "+schedule.phases.1.on_enter=[clear_buffer]",  # would wipe the restored replay if it ran again
        f"+hooks.crash={{_target_: {__name__}.CrashInTraining}}",
    ]
    CrashInTraining.armed = True
    with pytest.raises(RuntimeError, match="resets keep failing"):
        train(compose(overrides), out)
    path = checkpoints(out)[-1]
    saved = torch.load(path, weights_only=False)
    assert saved["counters"]["phase"] == "train" and len(saved["driver"]["phase_state"]["episodes"]) == 2
    crashed = build_run(_frozen(out), plugins.registry(), device="cpu")
    load(crashed, path)
    stored = len(crashed.runner.collector.sinks["replay"].buffer)
    assert stored > 0

    CrashInTraining.armed = False
    result = resume(out)
    assert result["metrics"]["train/episodes"] == 3.0  # two before the crash, one after
    after = build_run(_frozen(out), plugins.registry(), device="cpu")
    load(after, checkpoints(out)[-1])
    assert len(after.runner.collector.sinks["replay"].buffer) > stored  # clear_buffer did not run again


def test_hooks_without_a_run_directory_still_log(caplog):
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.runners.build import build_hooks, build_run
    from hollow_knight_rl_plus.runners.checkpoint import Checkpoint
    from hollow_knight_rl_plus.runtime.logging import MetricsLogger

    cfg = compose(["algo=rainbow", "schedule=tiny", "env.size=36", "run.device=cpu"])
    run = build_run(cfg, plugins.registry(), device="cpu")
    hooks = build_hooks(cfg, plugins.registry(), None, run=run)
    assert isinstance(hooks["log"], MetricsLogger) and hooks["log"].path is None  # prints, writes no CSV
    assert isinstance(hooks["checkpoint"], Checkpoint) and hooks["checkpoint"].output_dir is None  # saves nothing
    assert hooks.get("tensorboard") is None or hooks["tensorboard"].writer is None
    cfg = compose(["algo=rainbow", "schedule=tiny", "env.size=36", "run.device=cpu", "driver._target_=AsyncDriver"])
    run = build_run(cfg, plugins.registry(), device="cpu")
    assert build_hooks(cfg, plugins.registry(), None, run=run)["checkpoint"].output_dir is None  # builds, saves nothing


def test_checkpoint_settings_that_cannot_work_are_config_errors(out):
    from hollow_knight_rl_plus.runners.build import BuildError

    with pytest.raises(BuildError, match="phase"):
        train(compose([*TINY, "~hooks.checkpoint.every", "+hooks.checkpoint.every={phase.env_steps: 10}"]), out)
    with pytest.raises(BuildError, match="SyncDriver"):
        train(compose([*TINY, "driver._target_=AsyncDriver"]), out)
    with pytest.raises(BuildError, match="env_stepz"):
        train(compose([*TINY, "~hooks.checkpoint.every", "+hooks.checkpoint.every={env_stepz: 10}"]), out)


def test_a_failed_start_still_closes_the_env():
    """A launched game is stopped when the connection fails (HKEnv.open keeps it for a retry; close stops it)."""
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.runners.build import build_run

    run = build_run(compose(TINY), plugins.registry(), device="cpu")

    class FailsToOpen:
        def __init__(self, inner):
            self.inner, self.env, self.closed = inner, inner.env, False

        def open(self):
            raise ConnectionError("mod handshake failed")

        def close(self):
            self.closed = True

    run.runner.collector = FailsToOpen(run.runner.collector)
    with pytest.raises(ConnectionError):
        run.runner.run(run.schedule)
    assert run.runner.collector.closed


class CrashAfterFirstUpdate:
    """Fails PPO after its first update, at ``kind``: ``update_start`` (a rollout collected, not learned from) or
    ``episode_end`` (inside a collection)."""

    kind: ClassVar[str | None] = None

    def __call__(self, event):
        if event.kind == CrashAfterFirstUpdate.kind and sum(event.counters.updates.values()):
            raise RuntimeError("interrupted")


@pytest.mark.parametrize("kind", ["update_start", "episode_end"])
def test_ppo_resume_drops_the_rollout_in_progress(out, kind):
    """An on-policy rollout in progress is not resumed, like an episode in progress: no stale or overflowing
    rollout, whatever the point of interruption."""
    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.cli import _frozen
    from hollow_knight_rl_plus.runners.build import build_run
    from hollow_knight_rl_plus.runners.checkpoint import load

    overrides = [
        "algo=ppo",
        "schedule=tiny_onpolicy",
        "env.size=36",
        "env.episode_length=40",
        "run.device=cpu",
        "~hooks.tensorboard",
        "buffer.capacity=80",  # one rollout
        "~schedule.phases.0.until",
        "+schedule.phases.0.until={env_steps: 256}",
        f"+hooks.crash={{_target_: {__name__}.CrashAfterFirstUpdate}}",
    ]
    CrashAfterFirstUpdate.kind = kind
    with pytest.raises(RuntimeError, match="interrupted"):
        train(compose(overrides), out)
    saved = torch.load(checkpoints(out)[-1], weights_only=False)
    restored = build_run(_frozen(out), plugins.registry(), device="cpu")
    load(restored, checkpoints(out)[-1])
    assert len(restored.runner.collector.sinks["replay"].buffer) == 0
    CrashAfterFirstUpdate.kind = None
    resume(out)
    final = torch.load(checkpoints(out)[-1], weights_only=False)
    assert final["counters"]["updates"]["main"] > saved["counters"]["updates"]["main"]


def test_an_experiment_file_names_its_bases_and_sets_its_changes(out):
    """09 §4: a file's defaults list picks a packaged bundle, presets, tricks or a sibling file; then its values."""
    from hollow_knight_rl_plus.cli import compose_file

    (out / "base.yaml").write_text("defaults:\n  - /experiment/atari_sanity\n  - /trick: [drq]\nenv:\n  game: Pong\n")
    (out / "run.yaml").write_text("defaults:\n  - base\nenv:\n  game: Freeway\nbuffer:\n  capacity: 123\n")
    cfg = compose_file(out / "run.yaml")
    assert cfg.env.game == "Freeway" and cfg.buffer.capacity == 123  # the file's own values win over its bases
    assert list(cfg.trick) == ["drq"] and cfg.algo.programs.main.stages.prepare.nstep.n == 20  # from the bases


def test_every_example_experiment_composes():
    from hollow_knight_rl_plus.cli import compose_file

    files = sorted(Path("experiments").glob("*.yaml"))
    assert files
    for f in files:
        compose_file(f)


def test_hkrl_train_runs_a_file_into_outputs_name_and_never_reuses_a_name(out, monkeypatch):
    from hollow_knight_rl_plus import cli

    monkeypatch.setattr(cli, "OUTPUTS", out)
    exp = out / "tiny.yaml"
    exp.write_text(
        "defaults:\n  - override /schedule: tiny\nenv: {size: 36}\nrun: {device: cpu}\nhooks: {tensorboard: null}\n"
    )
    cli.main(["train", "--config", str(exp), "--name", "a"])
    assert (out / "a" / "config.yaml").exists() and checkpoints(out / "a") and (out / "a" / "hkrl.log").exists()
    with pytest.raises(SystemExit, match="already exists"):
        cli.main(["train", "--config", str(exp), "--name", "a"])
    for handler in logging.getLogger().handlers[:]:  # release hkrl.log so the folder can be removed
        handler.close()
        logging.getLogger().removeHandler(handler)
