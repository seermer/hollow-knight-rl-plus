import pytest
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.components.prepare import ClipReward
from hollow_knight_rl_plus.core.counters import CounterSnapshot
from hollow_knight_rl_plus.core.learning import StepContext, WindowLayout

ale_py = pytest.importorskip("ale_py")


def test_atari_adapter_emits_grayscale_records():
    from hollow_knight_rl_plus.envs.atari import atari

    env = atari("Pong", seed=0)
    assert env.record_spec["obs/pixels"].shape == (1, 84, 84) and env.action_spec["index"].n == 6
    env.open()
    first = env.reset()
    assert first["obs", "pixels"].shape == (1, 1, 84, 84) and first["is_init"].item()
    rec = env.step(TensorDict({("action", "index"): torch.tensor([0])}, batch_size=[1]))
    assert not rec["is_init"].item() and rec["valid"].item()
    assert env.record_spec["signals/lives"].meta.privileged  # for learning-time steps (LifeLossTerminal)
    assert rec["signals", "lives"].item() == first["signals", "lives"].item() == 0  # Pong has no lives
    env.close()


def test_clip_reward_in_place():
    step = ClipReward(-1.0, 1.0)
    batch = TensorDict({"reward": torch.tensor([[-5.0, 0.5, 3.0]])}, batch_size=[1, 3])
    ctx = StepContext(model=None, counters=CounterSnapshot(), layout=WindowLayout(0, 3, 0))
    assert step(batch, ctx)["reward"].tolist() == [[-1.0, 0.5, 1.0]]
