"""Demonstrations (03 §6): records hold what the game read as pressed; in human mode nothing is injected and the
recorder turns a person's inputs into the agent's actions, flagging what the action set cannot represent."""

import torch

from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.data.datasets import EpisodeDataset
from hollow_knight_rl_plus.data.episodes import EpisodeFileSink, load_episode
from hollow_knight_rl_plus.envs.base.codecs import MacroDiscrete
from hollow_knight_rl_plus.envs.base.inputs import LOGICAL_INPUTS
from hollow_knight_rl_plus.runners.recorder import DemoRecorder
from tests.envs.fake_game import FakeGame
from tests.envs.test_hk_env import ATTACK, MACROS, NOOP, FakeHKEnv, act, game  # noqa: F401 - fixture


def pressed(rec) -> set[str]:
    return {n for n in LOGICAL_INPUTS if bool(rec["input", n].reshape(-1)[0])}


def test_agent_records_hold_what_the_mod_pressed(game):  # noqa: F811
    env = FakeHKEnv(game)
    env.open()
    try:
        env.reset()
        after_attack = env.step(act(ATTACK))
        after_noop = env.step(act(NOOP))
    finally:
        env.close()
    assert pressed(after_attack) == {"attack"}  # the tap reached the game during that tick
    assert pressed(after_noop) == set()


def player(frame: int) -> set[str]:
    """A scripted person: long stretches of one input combination each."""
    phase = (frame // 30) % 4
    return [{"left"}, {"attack"}, {"up", "dream_nail"}, set()][phase]


def test_recorded_demonstrations_use_the_agents_actions(tmp_path):
    g = FakeGame()
    g.player = player
    try:
        env = FakeHKEnv(g, input_mode="human")
        assert env.clock == "realtime"
        sink = EpisodeFileSink(root=str(tmp_path), keep_last=100, min_free_gb=0.0)
        report = DemoRecorder(env, [sink], episodes=1).run()
    finally:
        g.close()
    assert not [m for m in g.received if m["type"].startswith("input.")]  # nothing injected, ever
    assert "input" not in g.roles
    (ep,) = report.episodes
    assert ep.tags == ("demo",) and report.steps == ep.length > 0
    assert report.unrepresentable > 0 and frozenset({"up", "dream_nail"}) in report.combos  # raw inputs reported

    data = EpisodeDataset(tmp_path, tags=["demo"])
    assert len(data) == 1
    _meta, records = load_episode(data.manifest.episodes[0])
    actions = records["action", "index"][:-1]
    valid = records["mask", "valid_action"][:-1]
    left, attack = MACROS.index("left"), MACROS.index("attack!")
    assert {left, attack} <= set(actions[valid].tolist())  # the person's moves, in the agent's action set
    # the action of record t is what was pressed during the tick after it (shown on record t + 1)
    codec = MacroDiscrete(MACROS)
    for t in range(len(actions)):
        prev = {n for n in LOGICAL_INPUTS if bool(records["input", n][t])}
        nxt = codec.clean({n for n in LOGICAL_INPUTS if bool(records["input", n][t + 1])}, prev)
        if bool(valid[t]):
            macro = MACROS[int(actions[t])].replace("!", "")
            want = set() if macro == "noop" else set(macro.split("+"))
            assert want == nxt, (t, MACROS[int(actions[t])], nxt)
        else:
            assert nxt == {"dream_nail"} or not nxt <= {"left", "attack", "right", "jump"}  # up: only aiming
    assert (records[K.BEHAVIOR_POLICY_VERSION] == -1).all()
    assert torch.equal(records["episode_id"], torch.zeros_like(records["episode_id"]))


def test_a_failure_while_opening_still_closes_the_env(tmp_path):
    """The env may have launched the game before failing (e.g. capture unavailable): it must still be closed."""
    import pytest

    g = FakeGame()
    closed = []
    try:
        env = FakeHKEnv(g, input_mode="human")

        def broken(hwnd):
            raise ModuleNotFoundError("no capture backend")

        env._open_capture = broken
        env.close = lambda: closed.append(True)
        sink = EpisodeFileSink(root=str(tmp_path), keep_last=100, min_free_gb=0.0)
        with pytest.raises(ModuleNotFoundError):
            DemoRecorder(env, [sink], episodes=1).run()
    finally:
        g.close()
    assert closed == [True]


def test_cleaning_drops_what_the_macros_cannot_express_and_nothing_else():
    codec = MacroDiscrete(["noop", "left", "right", "jump", "attack!", "up+attack!", "right+jump"])
    clean = codec.clean
    assert clean({"down", "left"}) == {"left"}  # aiming without attacking
    assert clean({"down"}) == set()
    assert clean({"up", "attack"}) == {"up", "attack"}  # an up-slash keeps its direction
    assert clean({"up", "quick_cast"}) == {"up", "quick_cast"}  # so does a spell
    assert clean({"left", "right"}, previous={"left"}) == {"right"}  # turning around: the new direction
    assert clean({"left", "right", "jump"}, previous={"right"}) == {"left", "jump"}
    assert clean({"left", "right"}, previous={"left", "right"}) == set()  # unclear: neither
    assert clean({"left", "right"}, previous=set()) == set()
    idx = lambda d: None if d is None else int(d["index"])
    assert idx(codec.encode_pressed({"down", "left"})) == 1
    assert idx(codec.encode_pressed({"left", "right", "jump"}, {"left"})) == 6
    assert codec.encode_pressed({"jump", "attack", "right"}) is None  # air attack with a direction: flagged
    assert MacroDiscrete(["noop", "left"], clean=()).encode_pressed({"down", "left"}) is None
