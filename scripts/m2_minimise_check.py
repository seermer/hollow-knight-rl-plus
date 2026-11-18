"""Does play continue correctly while the game window is minimised, covered, or focused?

    uv run --extra hk python scripts/m2_minimise_check.py

Runs step-locked steps in phases: normal (behind other windows), minimised (without activating anything),
restored. Per phase: steps, faults, how many steps got a new captured frame showing the exact stepped frame,
and capture frames delivered.
"""

from __future__ import annotations

import ctypes
import json
import time

import torch
from m2_hk_env_check import make_env
from tensordict import TensorDict

SW_SHOWMINNOACTIVE = 7  # minimise without activating another window


def run_phase(env, n, rng):
    faults, exact, t0 = 0, 0, time.perf_counter()
    cap0 = env.capture.latest().index
    late0 = env.stats["marker_late"]
    for _ in range(n):
        a = int(torch.randint(env.action_spec["index"].n, (1,), generator=rng))
        before = env._frame_index
        rec = env.step(TensorDict({("action", "index"): torch.tensor([a])}, batch_size=[1]))
        if not env.health().ok:
            faults += 1
            print("  fault:", env.health().reason, flush=True)
            env.reset()
            continue
        exact += int(env._frame_index > before)
        if rec["terminated"].any() or rec["truncated"].any():
            env.reset()
    return {
        "steps": n,
        "faults": faults,
        "steps_with_new_exact_frame": exact,
        "marker_late": env.stats["marker_late"] - late0,
        "capture_frames": env.capture.latest().index - cap0,
        "decisions_per_s": round(n / (time.perf_counter() - t0), 1),
        "iconic": bool(ctypes.windll.user32.IsIconic(env.hwnd)),
    }


def main():
    env = make_env(["env=hk"])
    env.open()
    rng = torch.Generator().manual_seed(3)
    out = {}
    try:
        env.reset()
        out["normal"] = run_phase(env, 150, rng)
        ctypes.windll.user32.ShowWindow(env.hwnd, SW_SHOWMINNOACTIVE)
        time.sleep(0.5)
        out["minimised"] = run_phase(env, 150, rng)
        env._restore_window()
        time.sleep(0.5)
        out["restored"] = run_phase(env, 150, rng)
        out["stats"] = env.stats
    finally:
        env.close()
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
