"""HKEnv against a fake game (tests/envs/fake_game.py): record contract, alignment, reward, termination, faults."""

import itertools
import time

import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.components.reward import EventBonus, OnEvent, SignalDelta, StepLimit
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.envs.base.codecs import MacroDiscrete, Parameterized
from hollow_knight_rl_plus.envs.base.inputs import InputEvent, InputTimeline
from hollow_knight_rl_plus.envs.base.obs import PixelObs
from hollow_knight_rl_plus.envs.hk.env import EnvFault, HKEnv
from tests.envs.fake_game import FakeGame

MACROS = ["noop", "left", "right+jump", "attack!", "left+attack!"]
NOOP, ATTACK = 0, 3


class FakeHKEnv(HKEnv):
    def __init__(self, game: FakeGame, **kw):
        defaults = {
            "codec": MacroDiscrete(MACROS),
            "obs": PixelObs(size=(18, 32)),
            "reward": {
                "dealt": SignalDelta("signals/boss/hp_frac", weight=-10.0),
                "taken": SignalDelta("signals/hero/hp", weight=0.5),
                "win": EventBonus("events/boss_killed", weight=5.0),
            },
            "termination": {
                "death": OnEvent("events/hero_died", reason="death"),
                "win": OnEvent("events/boss_killed", reason="win"),
                "timeout": StepLimit(50),
            },
            "scenario": {"scene": "GG_Hornet_1", "level": 0},
            "launch": False,
            "port": game.port,
            "settle_s": 0.002,
        }
        super().__init__(**{**defaults, **kw})
        self.game = game

    def _start_game(self):
        pass

    def _find_window(self):
        return 1

    def _open_capture(self, hwnd):
        return self.game.capture


@pytest.fixture
def game():
    g = FakeGame()
    yield g
    g.close()


def act(i: int) -> TensorDict:
    return TensorDict({("action", "index"): torch.tensor([i])}, batch_size=[1])


def run(env, actions):
    out = [env.reset()]
    for a in actions:
        out.append(env.step(act(a)))
        if out[-1][K.TERMINATED].any() or out[-1][K.TRUNCATED].any():
            break
    return out


def test_codec_macros_hold_and_tap():
    codec = MacroDiscrete(MACROS)
    tl, _ = codec.decode(TensorDict({"index": torch.tensor(4)}), TensorDict(), codec.initial_state(), 0.1)
    assert tl.events == (InputEvent(0.0, "left", 1.0), InputEvent(0.0, "attack", 1.0), InputEvent(0.05, "attack", 0.0))
    assert (
        codec.encode(InputTimeline((InputEvent(0.0, "jump", 1.0), InputEvent(0.0, "right", 1.0))), None, 0.1)[0][
            "index"
        ].item()
        == 2
    )
    with pytest.raises(ValueError, match="noop"):
        MacroDiscrete(["left"])
    with pytest.raises(ValueError, match="unknown input"):
        MacroDiscrete(["noop", "kick!"])


def test_records_follow_the_spec_and_the_step_locked_frame(game):
    env = FakeHKEnv(game)
    env.open()
    try:
        recs = run(env, [NOOP] * 5)
        for r in recs:
            keys = {K.as_key(k) for k in r.keys(include_nested=True, leaves_only=True)}
            assert keys == {k for k, _ in env.record_spec.leaves()}
        assert recs[0][K.IS_INIT].item() and recs[0][K.REWARD].item() == 0
        assert recs[0][K.PIXELS].shape == (1, 1, 18, 32)
        frames = [int(r["time", "frame"]) for r in recs]
        assert all(b - a == 4 for a, b in itertools.pairwise(frames))  # exactly frames_per_step
        # the observation is the step's last frame: its pixels encode that frame number
        assert all(int(r[K.PIXELS].flatten()[0]) == f % 256 for r, f in zip(recs, frames, strict=True))
        # the input executed between two observations started after the earlier one
        assert all(int(r["time", "input_frame"]) == f0 + 1 for r, f0 in zip(recs[1:], frames, strict=False))
    finally:
        env.close()


def test_attacks_pay_and_killing_the_boss_wins(game):
    env = FakeHKEnv(game)
    env.open()
    try:
        recs = run(env, [ATTACK] * 20)
        last = recs[-1]
        assert last[K.TERMINATED].item() and not last[K.MASK_VALID_ACTION].item()
        assert len(recs) == 10  # 900 HP, 100 per attack: 9 attacks
        rewards = torch.cat([r[K.REWARD] for r in recs[1:]])
        assert torch.allclose(rewards[:-1], torch.full((8,), 10 / 9))
        assert rewards[-1].item() == pytest.approx(10 / 9 + 5.0)
        info = env.episode_info()
        assert info["win"] == 1.0 and info["end/win"] == 1.0 and info["reward/win"] == 5.0
        assert info["clock/realtime"] == 0.0
    finally:
        env.close()


def test_death_and_timeout(game):
    game.hurt_every = 8  # one mask every 2 steps
    env = FakeHKEnv(game)
    env.open()
    try:
        recs = run(env, [NOOP] * 40)
        assert recs[-1][K.TERMINATED].item() and recs[-1]["events", "hero_died"].item()
        assert env.episode_info()["end/death"] == 1.0
        hp0 = float(recs[0]["signals", "hero", "hp"])  # the fake may hurt the hero while the fight loads
        assert float(sum(r[K.REWARD].sum() for r in recs)) == pytest.approx(-0.5 * hp0)
        game.hurt_every = 10_000
        recs = run(env, [NOOP] * 60)  # reset works after a death; then the step limit truncates
        assert len(recs) == 51 and recs[-1][K.TRUNCATED].item() and not recs[-1][K.TERMINATED].item()
    finally:
        env.close()


def test_a_hung_step_invalidates_and_the_next_reset_recovers(game):
    env = FakeHKEnv(game, ack_timeout_s=0.3)
    env.open()
    try:
        env.reset()
        env.step(act(NOOP))
        game.drop_steps = True
        rec = env.step(act(NOOP))
        h = env.health()
        assert not h.ok and h.invalid_from_t == 2
        assert not rec[K.VALID].item() and rec[K.TRUNCATED].item()
        game.drop_steps = False
        env.reset()
        assert env.health().ok
        assert env.step(act(NOOP))[K.VALID].item()
    finally:
        env.close()


def test_realtime_clock_for_evaluation(game):
    env = FakeHKEnv(game)
    env.open()
    try:
        env.set_mode("eval")
        recs = run(env, [ATTACK, NOOP, NOOP])
        assert env.clock == "realtime" and env.episode_info()["clock/realtime"] == 1.0
        for prev, cur in itertools.pairwise(recs):  # next observation after the input was consumed
            assert float(cur["time", "capture"]) >= float(cur["time", "input_exec"]) >= float(prev["time", "capture"])
        assert recs[1]["events", "boss_damage"].item() == 100
        env.set_mode("train")
        env.reset()
        assert env.clock == "step_locked"
    finally:
        env.close()


def test_the_realtime_rate_counts_the_agents_time_between_steps(game):
    env = FakeHKEnv(game)
    env.open()
    try:
        env.set_mode("eval")
        env.reset()
        for _ in range(4):  # an agent slower than a tick: the cadence it gets is its own, not 1 / tick
            time.sleep(env.tick_s * 2)
            env.step(act(NOOP))
        assert env.run_info()["decisions_per_s/realtime"] < 0.6 / env.tick_s
    finally:
        env.close()


def test_marker_misses_while_syncing_capture_are_counted_apart(game):
    env = FakeHKEnv(game)
    env.open()
    real, calls = env._locked_frame, []

    def first_one_misses(reached, timeout=None):
        calls.append(reached)
        if len(calls) == 1:
            env.stats["marker_misses"] += 1
            raise EnvFault("no frame showing the stepped frame")
        return real(reached, timeout)

    try:
        env._locked_frame = first_one_misses
        env.reset()
        assert env.stats["sync_frames"] == 2
        assert env.stats["sync_marker_misses"] == 1 and env.stats["marker_misses"] == 0
    finally:
        env.close()


def test_reward_and_termination_keys_are_checked():
    game = FakeGame()
    try:
        with pytest.raises(ValueError, match="signals/nope"):
            FakeHKEnv(game, reward={"x": SignalDelta("signals/nope")})
    finally:
        game.close()


GAMES: dict[int, FakeGame] = {}


def fake_hk(**kw):
    """The env config's ``_target_`` in the run test: the real config, the fake game behind it."""
    return FakeHKEnv(GAMES[kw["port"]], **kw)


def test_the_hk_experiment_config_trains_on_the_fake_game(game):
    import json
    import shutil
    import uuid
    from pathlib import Path

    from omegaconf import OmegaConf

    from hollow_knight_rl_plus import plugins
    from hollow_knight_rl_plus.cli import compose
    from hollow_knight_rl_plus.runners.build import build_run

    GAMES[game.port] = game
    archive = Path("outputs/test_scratch") / uuid.uuid4().hex[:8]
    cfg = compose(
        [
            "+experiment=hk_hornet",
            "env._target_=tests.envs.test_hk_env.fake_hk",
            f"env.port={game.port}",
            "env.launch=false",
            "env.settle_s=0.002",
            "env.obs.size=[36,64]",
            "env.termination.timeout.max_steps=30",
            "buffer.capacity=2000",
            "run.device=cpu",
            f"+sinks.episodes.root={archive.as_posix()}",
        ]
    )
    OmegaConf.update(
        cfg,
        "schedule.phases",
        [
            {
                "name": "warmup",
                "until": {"env_steps": 64},
                "collect": {"selector": {"_target_": "Uniform"}, "target": {"steps": 32}},
            },
            {
                "name": "train",
                "until": {"env_steps": 160},
                "collect": {"target": {"steps": 1}},
                "learn": {"trigger": "every_k_steps", "ratio": 0.25},
            },
            {
                "name": "eval",
                "until": {"phase.episodes": 2},
                "collect": {"mode": "eval", "sinks": ["episodes"], "tags": ["eval"], "target": {"episodes": 1}},
            },
        ],
        force_add=True,
    )
    build = build_run(cfg, plugins.registry())
    try:
        report = build.runner.run(build.schedule)
        metas = [json.loads(p.read_text()) for p in archive.glob("ep*/meta.json")]
    finally:
        shutil.rmtree(archive, ignore_errors=True)
    assert metas and all(m["valid"] and m["videos"]["obs/pixels"]["shape"][0] == m["records"] for m in metas)
    assert sum("eval" in m["tags"] for m in metas) == 2  # evaluation episodes are saved too
    env = build.runner.collector.env
    assert env.stats["faults"] == 0 and env.stats["resets"] >= 3
    evals = [h for h in report.history if "eval/episodes" in h]
    assert sum(h["eval/episodes"] for h in evals) == 2
    assert all("eval/win" in h and h["eval/clock/realtime"] == 1.0 for h in evals)  # evaluated in realtime
    assert any(h.get("train/clock/realtime") == 0.0 for h in report.history)  # trained step-locked
    assert sum(build.runner.counters.updates.values()) > 0
    accept = compose(["+acceptance=hk_m2"]).acceptance.checks
    missing = [c.metric for c in accept.values() if c.metric not in report.metrics]
    assert not missing, f"acceptance metrics the run does not report: {missing}"


def test_frame_marker_round_trip():
    import numpy as np

    from hollow_knight_rl_plus.envs.hk.capture import FrameMarker
    from tests.envs.fake_game import draw_marker

    m = FrameMarker()
    px = np.full((40, 100, 4), 90, dtype=np.uint8)
    draw_marker(px, 70_000)
    assert m.read(px) == 70_000 % 65536 and m.unwrap(m.read(px), near=69_990) == 70_000
    assert m.unwrap(65535, near=65537) == 65535 and m.unwrap(2, near=65534) == 65538
    m.blank(px)
    assert m.read(px) is None and px[-4:, -m.width :].max() == 0 and px[0, 0, 0] == 90
    assert m.read(np.full((40, 100, 4), 255, dtype=np.uint8)) is None  # guards must be white then black


@pytest.mark.parametrize("marker", [True, False])
def test_the_marker_finds_a_steps_last_frame_when_it_arrives_late(game, marker):
    game.late_last_frame_s = 0.03  # longer than settle_s: the quiet-period guess picks an earlier frame
    env = FakeHKEnv(game, frame_marker=marker)
    env.open()
    try:
        recs = run(env, [NOOP] * 6)
        shown = [int(r[K.PIXELS].flatten()[0]) for r in recs[1:]]
        frames = [int(r["time", "frame"]) % 256 for r in recs[1:]]
        if marker:
            assert shown == frames and env.stats["marker_misses"] == 0
            assert int(recs[1][K.PIXELS][0, 0, -1, -1]) == 0  # the marker is blanked before the observation
        else:
            assert shown != frames
    finally:
        env.close()


def test_leaving_the_boss_scene_is_a_fault(game):
    env = FakeHKEnv(game)
    env.open()
    try:
        env.reset()
        env.step(act(NOOP))
        game.scene = "GG_Waterways"
        rec = env.step(act(NOOP))
        assert not env.health().ok and "GG_Waterways" in env.health().reason and not rec[K.VALID].item()
    finally:
        env.close()


def test_a_stateful_hybrid_codec_runs_and_its_state_is_recorded(game):
    """02 §4: the env threads the codec state and stores the state each record's action is decoded with."""
    env = FakeHKEnv(game, codec=Parameterized(MACROS, low=0.05, high=0.6))
    assert set(env.action_spec.keys()) == {("type",), ("duration",)}
    key = (*K.INPUT, "codec_state", "held")
    assert key in env.record_spec and not env.record_spec[key].meta.privileged
    env.open()
    try:
        first = env.reset()
        hold = TensorDict(
            {("action", "type"): torch.tensor([2]), ("action", "duration"): torch.full((1, len(MACROS)), 0.6)}, [1]
        )
        second = env.step(hold)  # right+jump for 0.6 s: longer than the tick, so the rest is carried
        assert env.record_spec.contains(first[0]) and env.record_spec.contains(second[0])
    finally:
        env.close()
    assert (first.get(key) == 0).all()
    held = second.get(key)[0]
    assert held.max() == pytest.approx(0.6 - env.tick_s, abs=1e-6) and int((held > 0).sum()) == 2
