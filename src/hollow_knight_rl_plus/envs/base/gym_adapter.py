"""``GymAdapter``: any Gymnasium env as an ``EnvAdapter`` emitting aligned step records (spec 02 §1, 01 §4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict

from ...core import keys as K
from ...core.env import EnvHealth
from ...core.keys import Key, as_key, key_str
from ...core.specs import Binary, Bounded, Categorical, Composite, Leaf, Meta, MultiCategorical, Unbounded
from .spaces import from_gymnasium

ObsLayout = Literal["auto", "hw", "hwc", "chw", "vector"]


def _pixel_layout(shape: tuple[int, ...], layout: ObsLayout) -> ObsLayout:
    if layout != "auto":
        return layout
    if len(shape) == 2:
        return "hw"
    if len(shape) == 3:
        return "hwc" if shape[-1] <= 4 < shape[0] else "chw"
    return "vector"


class GymAdapter:
    """Wraps a Gymnasium env factory.

    - The observation becomes ``obs_key`` (default ``obs/pixels``); images are stored channel-first
      (``hw`` gains a channel dim, ``hwc`` is transposed).
    - The action spec has one field, ``index``, for ``Discrete`` spaces (``action/index``). A ``Dict`` space of
      ``Discrete``, ``MultiDiscrete`` and bounded ``Box`` spaces gives one field per entry (hybrid actions, e.g.
      ``action/type`` and ``action/duration``); the env receives a dict of numpy values.
    - ``reward`` is declared privileged by default: it comes from the env's internals (01 §2).
    - ``valid`` is always true: a plain Gymnasium env has no watchdog.
    - ``info_signals`` maps numeric ``info`` entries to ``signals/<name>`` (privileged: env internals), e.g. an
      Atari game's ``lives`` for learning-time steps such as ``LifeLossTerminal``.

    The factory is called once at construction to read the spaces (the env is closed again, no
    handle is kept) and once in ``open()``.
    """

    def __init__(
        self,
        make: Callable[[], gym.Env],
        obs_key: Key = K.PIXELS,
        obs_layout: ObsLayout = "auto",
        reward_privileged: bool = True,
        seed: int | None = None,
        can_park: bool = True,
        info_signals: Mapping[str, str] | None = None,
    ) -> None:
        self.make, self.obs_key, self.seed, self.can_park = make, as_key(obs_key), seed, can_park
        self.info_signals = dict(info_signals or {})
        probe = make()
        try:
            obs_space, act_space = probe.observation_space, probe.action_space
        finally:
            probe.close()
        if not isinstance(obs_space, gym.spaces.Box):
            raise TypeError(f"GymAdapter needs a Box observation space, got {obs_space!r}")
        self.layout = _pixel_layout(tuple(obs_space.shape), obs_layout)
        obs_spec = from_gymnasium(obs_space)
        assert isinstance(obs_spec, Leaf)
        shape = tuple(obs_spec.shape)
        if self.layout == "hw":
            shape = (1, *shape)
        elif self.layout == "hwc":
            shape = (shape[2], shape[0], shape[1])
        self._obs_dtype = obs_spec.dtype
        obs_leaf = Unbounded(shape, obs_spec.dtype, meta=Meta(provenance="pixel"))
        act = from_gymnasium(act_space)
        self._dict_action = isinstance(act, Composite)
        if isinstance(act, Categorical):
            self.action_spec = Composite(index=act)
        elif isinstance(act, Composite) and all(
            len(k) == 1 and isinstance(leaf, Categorical | MultiCategorical | Bounded) for k, leaf in act.leaves()
        ):
            self.action_spec = act
        else:
            raise TypeError(
                f"GymAdapter supports Discrete action spaces and flat Dict spaces of Discrete, MultiDiscrete and "
                f"bounded Box entries, got {act_space!r}"
            )
        self.record_spec = (
            Composite()
            .set(self.obs_key, obs_leaf)
            .set(K.REWARD, Unbounded(meta=Meta(provenance="framework", privileged=reward_privileged)))
            .set(K.TERMINATED, Binary())
            .set(K.TRUNCATED, Binary())
            .set(K.VALID, Binary())
            .set(K.IS_INIT, Binary())
            .set(K.MASK_VALID_ACTION, Binary())
        )
        for name in self.info_signals.values():
            self.record_spec = self.record_spec.set(
                (*K.SIGNALS, name), Unbounded(meta=Meta(provenance="framework", privileged=True))
            )
        self.env: gym.Env | None = None
        self._first_reset = True
        self._opens = 0

    def open(self) -> None:
        if self.env is None:
            self.env = self.make()
            self._first_reset = True  # a new env instance needs its own seed
            self._opens += 1

    def _obs(self, obs: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(obs)).to(self._obs_dtype)
        if self.layout == "hw":
            x = x[None]
        elif self.layout == "hwc":
            x = x.permute(2, 0, 1)
        return x.contiguous()

    def _record(
        self,
        obs: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        init: bool,
        info: Mapping[str, Any] | None = None,
    ) -> TensorDict:
        done = terminated or truncated
        rec = TensorDict(
            {
                self.obs_key: self._obs(obs),
                K.REWARD: torch.tensor(float(reward)),
                K.TERMINATED: torch.tensor(bool(terminated)),
                K.TRUNCATED: torch.tensor(bool(truncated)),
                K.VALID: torch.tensor(True),
                K.IS_INIT: torch.tensor(init),
                K.MASK_VALID_ACTION: torch.tensor(not done),
            },
            batch_size=[],
        )
        for key, name in self.info_signals.items():
            if info is None or key not in info:
                raise KeyError(f"the env's info has no {key!r} (info_signals)")
            rec.set((*K.SIGNALS, name), torch.tensor(float(info[key])))
        return rec.unsqueeze(0)

    def _env(self) -> gym.Env:
        if self.env is None:
            raise RuntimeError("GymAdapter.open() must be called before reset/step")
        return self.env

    def reset(self) -> TensorDict:
        seed = None if self.seed is None or not self._first_reset else self.seed + 1_000_003 * (self._opens - 1)
        self._first_reset = False
        obs, info = self._env().reset(seed=seed)
        return self._record(obs, 0.0, False, False, init=True, info=info)

    def _gym_action(self, action: TensorDict) -> Any:
        values = {}
        for k, leaf in self.action_spec.leaves():
            a = action.get((*K.ACTION, *k), None)
            if a is None:
                raise KeyError(f"action is missing {key_str((*K.ACTION, *k))}")
            a = a.detach().cpu().reshape(-1, *leaf.shape)[0]
            values[k[0]] = int(a) if isinstance(leaf, Categorical) and not leaf.shape else a.numpy()
        return values if self._dict_action else values["index"]

    def step(self, action: TensorDict) -> TensorDict:
        obs, reward, terminated, truncated, info = self._env().step(self._gym_action(action))
        return self._record(obs, float(reward), bool(terminated), bool(truncated), init=False, info=info)

    def park(self) -> None:
        pass  # a simulator idles for free

    def health(self) -> EnvHealth:
        return EnvHealth()

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
