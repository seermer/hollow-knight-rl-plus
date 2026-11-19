"""Does play continue correctly while the game window is minimised, covered, or focused?

    uv run --extra hk python scripts/m2_minimise_check.py

Runs step-locked steps in phases: normal (behind other windows), minimised (without activating anything),
restored. Per phase: steps, faults, how many steps got a new captured frame showing the exact stepped frame,
and capture frames delivered. Then resets while minimised: with mod frames the window is not restored for a
reset, so each reset must succeed and leave the window minimised.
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


def run_resets(env, episodes, rng, max_steps=3000):
    """Full episodes (reset, then play until the fight ends: death, win or the step limit) with the window
    minimised; ``ends`` counts how each ended."""
    out = {"episodes": episodes, "reset_failures0": env.stats["reset_failures"], "faults": 0, "steps": 0}
    still_iconic, reset_s = 0, []
    for _ in range(episodes):
        t0 = time.perf_counter()
        env.reset()
        reset_s.append(round(time.perf_counter() - t0, 2))
        still_iconic += int(bool(ctypes.windll.user32.IsIconic(env.hwnd)))
        for _ in range(max_steps):
            a = int(torch.randint(env.action_spec["index"].n, (1,), generator=rng))
            rec = env.step(TensorDict({("action", "index"): torch.tensor([a])}, batch_size=[1]))
            out["steps"] += 1
            if not env.health().ok:
                out["faults"] += 1
                print("  fault:", env.health().reason, flush=True)
                break
            if rec["terminated"].any() or rec["truncated"].any():
                end = "death" if bool(rec["events", "hero_died"].any()) else "other"
                out.setdefault("ends", {}).setdefault(end, 0)
                out["ends"][end] += 1
                break
    env.reset()  # the next phase starts on a live fight, not on the episode that just ended
    out["reset_failures"] = env.stats["reset_failures"] - out.pop("reset_failures0")
    out["reset_s"] = reset_s
    out["minimised_after_reset"] = still_iconic
    return out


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
        out["minimised_resets"] = run_resets(env, 3, rng)
        env._restore_window()
        time.sleep(0.5)
        out["restored"] = run_phase(env, 150, rng)
        out["stats"] = env.stats
    finally:
        env.close()
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
