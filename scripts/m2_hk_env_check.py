"""M2 live check of HKEnv on the real game: random-policy episodes in each clock mode.

    uv run --extra hk python scripts/m2_hk_env_check.py [--episodes 5] [--eval-episodes 2] [overrides...]

Reports decisions per second, reset times, faults, episode ends, reward per term, and whether the frame taken as
a step's observation really was the step's last one (no newer frame arrives afterwards while the game is held).
"""

from __future__ import annotations

import hollow_knight_rl_plus  # noqa: F401  first: sets OMP_WAIT_POLICY before torch loads

# isort: split

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
from tensordict import TensorDict

from hollow_knight_rl_plus import plugins
from hollow_knight_rl_plus.cli import compose
from hollow_knight_rl_plus.core import keys as K
from hollow_knight_rl_plus.runners.build import _make, _resolved, resolve_targets


def make_env(overrides):
    cfg = compose(overrides)
    from omegaconf import OmegaConf

    env_cfg = _resolved(OmegaConf.to_container(cfg, resolve=False), "env")
    resolve_targets({"env": env_cfg}, plugins.registry())
    return _make(env_cfg)


def episode(env, rng, late_checks):
    t0 = time.perf_counter()
    rec = env.reset()
    reset_s = time.perf_counter() - t0
    n_actions = env.action_spec["index"].n
    steps, t_steps, ret = 0, time.perf_counter(), 0.0
    pixels_changed = 0
    while True:
        a = int(torch.randint(n_actions, (1,), generator=rng))
        prev_px = rec[K.PIXELS]
        rec = env.step(TensorDict({("action", "index"): torch.tensor([a])}, batch_size=[1]))
        steps += 1
        ret += float(rec[K.REWARD])
        pixels_changed += int(not torch.equal(prev_px, rec[K.PIXELS]))
        if env.clock == "step_locked" and steps % 20 == 0:  # was it the step's last frame?
            idx = env._frame_index
            time.sleep(0.05)
            late_checks.append(env.capture.latest().index - idx)
        if not env.health().ok or rec[K.TERMINATED].any() or rec[K.TRUNCATED].any():
            break
    wall = time.perf_counter() - t_steps
    return {
        "clock": env.clock,
        "reset_s": round(reset_s, 2),
        "steps": steps,
        "decisions_per_s": round(steps / wall, 1),
        "return": round(ret, 3),
        "pixels_changed_frac": round(pixels_changed / steps, 3),
        "valid": env.health().ok,
        **{k: round(v, 3) for k, v in env.episode_info().items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=2)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    env = make_env(["env=hk", *args.overrides])
    rng = torch.Generator().manual_seed(0)
    out = {"episodes": [], "late_frames": []}
    path = Path("outputs/m2") / f"env_check-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    t_open = time.perf_counter()
    env.open()
    out["open_s"] = round(time.perf_counter() - t_open, 1)
    try:
        for mode, n in (("train", args.episodes), ("eval", args.eval_episodes)):
            env.set_mode(mode)
            for _ in range(n):
                ep = episode(env, rng, out["late_frames"])
                out["episodes"].append(ep)
                print(json.dumps(ep), flush=True)
        env.park()
        time.sleep(1.0)
    finally:
        out["stats"] = env.stats
        env.close()
        late = out["late_frames"]
        out["late_frame_checks"] = {"n": len(late), "with_newer_frame": sum(x > 0 for x in late)}
        eps = [e for e in out["episodes"] if e["clock"] == "step_locked"]
        if eps:
            out["step_locked_decisions_per_s_median"] = statistics.median(e["decisions_per_s"] for e in eps)
        path.write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k not in ("episodes", "late_frames")}, indent=2))
        print("written", path)


if __name__ == "__main__":
    main()
