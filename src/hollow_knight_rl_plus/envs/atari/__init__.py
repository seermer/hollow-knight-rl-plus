"""Atari (ALE via Gymnasium) for validating presets (spec 02 §9). Needs the ``atari`` extra."""

from __future__ import annotations

from functools import partial

import gymnasium as gym

from ..base.gym_adapter import GymAdapter


def _make(
    game: str,
    frame_skip: int,
    screen_size: int,
    noop_max: int,
    sticky_actions: float,
    max_frames: int | None,
    full_action_space: bool,
    terminal_on_life_loss: bool,
) -> gym.Env:
    try:
        import ale_py
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Atari needs the 'atari' extra: uv sync --extra atari") from e
    gym.register_envs(ale_py)
    env = gym.make(
        f"ALE/{game}-v5",
        frameskip=1,  # AtariPreprocessing skips and max-pools
        repeat_action_probability=sticky_actions,
        full_action_space=full_action_space,
        max_num_frames_per_episode=max_frames,
    )
    return gym.wrappers.AtariPreprocessing(
        env,
        noop_max=noop_max,
        frame_skip=frame_skip,
        screen_size=screen_size,
        grayscale_obs=True,
        terminal_on_life_loss=terminal_on_life_loss,
    )


def atari(
    game: str = "Pong",
    frame_skip: int = 4,
    screen_size: int = 84,
    noop_max: int = 30,
    sticky_actions: float = 0.25,
    max_frames: int | None = 108_000,
    full_action_space: bool = False,
    terminal_on_life_loss: bool = False,
    seed: int | None = None,
) -> GymAdapter:
    """An ALE game as an ``EnvAdapter``: grayscale ``obs/pixels [1, size, size]``, ``action/index``.

    Defaults follow Machado et al. (2018): sticky actions 0.25, no life-loss terminals, 108k-frame
    episode cap. Reward is the raw score change; clipping belongs in a learning step (``ClipReward``).
    ``signals/lives`` carries the lives counter, so learning can treat a life loss as an episode end
    (``LifeLossTerminal``, what the DQN-family and PPO reference setups do) while episodes stay whole games.
    """
    make = partial(
        _make,
        game,
        frame_skip,
        screen_size,
        noop_max,
        sticky_actions,
        max_frames,
        full_action_space,
        terminal_on_life_loss,
    )
    return GymAdapter(make, obs_layout="hw", seed=seed, info_signals={"lives": "lives"})
