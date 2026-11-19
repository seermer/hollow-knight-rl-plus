"""What screen capture costs HKEnv, to judge mod-side observations (00 §7, first open question).

    uv run --extra hk --with psutil python scripts/profile_capture.py [--episodes 2] [overrides...]

Random actions on the real game, game window behind other windows (the training setup). Sections:

1. ``step_locked`` episodes (the training clock) and 2. a ``realtime`` episode (the evaluation clock). For each:
   - time per step, split into phases:
     ``game`` (the ``time.step`` round trip: the game simulates and renders its frames),
     ``input`` (submit the input timeline, wait for its receipt),
     ``capture_wait`` (wait for the captured frame that shows the step's game frame),
     ``marker`` (read and blank the frame marker), ``obs`` (crop, gray, resize the full frame),
     ``signals`` (match snapshot, events, pressed inputs), ``rest`` (codec, record, reward; in realtime also the
     sleep that paces decisions);
   - latency: ``reply_to_frame`` (step_locked: from the mod's step reply, sent once the last frame was
     presented, to the frame reaching Python; negative when the frame was there first), ``frame_age_at_arrival`` and ``frame_age_at_use`` (from the end of the
     game frame, the mod's snapshot stamp, to the frame reaching Python / to ``step()`` returning it);
   - throughput: decisions/s, captured frames/s, bytes copied out of capture per second;
   - resources: CPU (cores) of this process (main thread and others), the game and ``dwm.exe`` (the compositor does
     part of the capture work), memory (RSS) and GPU use.
3. ``capture_ab``: the game stepped alone (no observations) with the capture session open, then closed: what capture
   costs the game and the system even when nobody reads the frames.
4. ``micro``: the observation pipeline on a full captured frame against a frame already at observation size (what
   the mod would hand over), and the capture thread's copy of one frame.

Writes ``outputs/profile/capture-<time>.json``.
"""

from __future__ import annotations

import hollow_knight_rl_plus  # noqa: F401  first: sets OMP_WAIT_POLICY before torch loads

# isort: split

import argparse
import contextlib
import ctypes
import json
import statistics
import subprocess
import threading
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from tensordict import TensorDict

from hollow_knight_rl_plus.core import keys as K

PHASES = ("game", "input", "capture_wait", "marker", "obs", "signals", "rest")


def stats(v, scale: float = 1e3, nd: int = 3) -> dict[str, float]:
    if not v:
        return {}
    a = np.asarray(v, dtype=float) * scale
    return {
        "mean": round(float(a.mean()), nd),
        "p50": round(float(np.percentile(a, 50)), nd),
        "p95": round(float(np.percentile(a, 95)), nd),
        "max": round(float(a.max()), nd),
    }


# ---- per-step timing --------------------------------------------------------------------------------------


class Profile:
    def __init__(self) -> None:
        self.cur: dict[str, float] | None = None
        self.last_snap: dict | None = None
        self.last_reply: dict | None = None
        self.obs_path: Path | None = None

    def add(self, phase: str, dt: float) -> None:
        if self.cur is not None:
            self.cur[phase] = self.cur.get(phase, 0.0) + dt

    def wrap(self, obj, name: str, phase, keep=None) -> None:
        """Time obj.name; ``phase`` is a name or a function of the call's arguments; ``keep`` sees the result."""
        fn = getattr(obj, name)

        def timed(*a, **kw):
            t0 = time.perf_counter()
            out = None
            try:
                out = fn(*a, **kw)
                return out
            finally:
                self.add(phase(*a, **kw) if callable(phase) else phase, time.perf_counter() - t0)
                if keep is not None and out is not None:
                    keep(out, *a, **kw)

        setattr(obj, name, timed)


def instrument(env, prof: Profile) -> None:
    def keep_reply(rep, msg, **kw):
        if msg.get("type") == "time.step":
            prof.last_reply = rep

    def keep_snap(snap, *a, **kw):
        prof.last_snap = snap

    prof.wrap(
        env.mod, "request", lambda msg, **kw: "game" if msg.get("type") == "time.step" else "other_mod", keep_reply
    )
    prof.wrap(env.sink, "submit", "input")
    prof.wrap(env.sink, "receipt", "input")
    prof.wrap(env.capture, "next_after", "capture_wait")
    prof.wrap(env, "_read_marker", "marker")
    prof.wrap(env, "obs", "obs")
    prof.wrap(env.feed, "at_frame", "signals", keep_snap)
    prof.wrap(env.feed, "before", "signals", keep_snap)
    for name in ("take_events", "pressed_between"):
        prof.wrap(env.feed, name, "signals")


# ---- resources --------------------------------------------------------------------------------------------


def window_pid(hwnd: int) -> int:
    pid = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def display_hz() -> int:
    class DEVMODEW(ctypes.Structure):
        _fields_ = [
            ("dmDeviceName", wintypes.WCHAR * 32),
            ("dmSpecVersion", wintypes.WORD),
            ("dmDriverVersion", wintypes.WORD),
            ("dmSize", wintypes.WORD),
            ("dmDriverExtra", wintypes.WORD),
            ("dmFields", wintypes.DWORD),
            ("_union", ctypes.c_byte * 16),
            ("dmColor", ctypes.c_short),
            ("dmDuplex", ctypes.c_short),
            ("dmYResolution", ctypes.c_short),
            ("dmTTOption", ctypes.c_short),
            ("dmCollate", ctypes.c_short),
            ("dmFormName", wintypes.WCHAR * 32),
            ("dmLogPixels", wintypes.WORD),
            ("dmBitsPerPel", wintypes.DWORD),
            ("dmPelsWidth", wintypes.DWORD),
            ("dmPelsHeight", wintypes.DWORD),
            ("dmDisplayFlags", wintypes.DWORD),
            ("dmDisplayFrequency", wintypes.DWORD),
        ]

    dm = DEVMODEW()
    dm.dmSize = ctypes.sizeof(DEVMODEW)
    ctypes.windll.user32.EnumDisplaySettingsW(None, -1, ctypes.byref(dm))  # ENUM_CURRENT_SETTINGS
    return int(dm.dmDisplayFrequency)


class Gpu:
    """nvidia-smi sampling every 200 ms (utilisation %, memory MiB), read in a thread."""

    def __init__(self) -> None:
        self.samples: list[tuple[float, float, float]] = []
        try:
            self.proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "200",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            with contextlib.suppress(ValueError):
                u, m = (float(x) for x in line.split(","))
                self.samples.append((time.perf_counter(), u, m))

    def between(self, t0: float, t1: float) -> dict:
        s = [(u, m) for t, u, m in self.samples if t0 <= t <= t1]
        if not s:
            return {}
        return {
            "util_pct_mean": round(statistics.fmean(u for u, _ in s), 1),
            "mem_mib_max": max(m for _, m in s),
        }

    def close(self) -> None:
        if self.proc is not None:
            self.proc.terminate()


class Usage:
    """CPU (cores) and memory of this process (main thread vs others), the game and dwm.exe over a section."""

    def __init__(self, game_pid: int, gpu: Gpu) -> None:
        self.me = psutil.Process()
        self.game = psutil.Process(game_pid)
        self.dwm = next((p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == "dwm.exe"), None)
        self.main_tid = threading.main_thread().native_id
        self.gpu = gpu

    @staticmethod
    def _cpu(p) -> float:
        if p is None:
            return float("nan")
        try:
            t = p.cpu_times()
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            return float("nan")
        return t.user + t.system

    def _threads(self) -> dict[int, float]:
        return {t.id: t.user_time + t.system_time for t in self.me.threads()}

    def start(self) -> None:
        self.t0 = time.perf_counter()
        self.c0 = {n: self._cpu(p) for n, p in (("python", self.me), ("game", self.game), ("dwm", self.dwm))}
        self.th0 = self._threads()

    def stop(self) -> dict:
        dt = time.perf_counter() - self.t0
        c1 = {n: self._cpu(p) for n, p in (("python", self.me), ("game", self.game), ("dwm", self.dwm))}
        th1 = self._threads()
        main = th1.get(self.main_tid, 0.0) - self.th0.get(self.main_tid, 0.0)
        others = sorted(
            ((v - self.th0.get(k, 0.0)) for k, v in th1.items() if k != self.main_tid),
            reverse=True,
        )
        out = {
            "seconds": round(dt, 2),
            "cpu_cores": {n: round((c1[n] - self.c0[n]) / dt, 3) for n in c1},
            "python_threads_cores": {
                "main": round(main / dt, 3),
                "busiest_other_threads": [round(v / dt, 3) for v in others[:3]],
            },
            "rss_mib": {
                "python": round(self.me.memory_info().rss / 2**20, 1),
                "game": round(self.game.memory_info().rss / 2**20, 1),
            },
            "logical_cpus": psutil.cpu_count(),
            "gpu": self.gpu.between(self.t0, self.t0 + dt),
        }
        return out


# ---- sections ---------------------------------------------------------------------------------------------


def run_episodes(env, prof: Profile, usage: Usage, rng, n: int) -> dict:
    steps: list[dict[str, float]] = []
    episodes = []
    frame_bytes = None
    usage.start()
    arrivals0 = len(env.capture.arrivals)
    t_section = time.perf_counter()
    t_reset_total = 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        env.reset()
        t_reset_total += time.perf_counter() - t0
        n_actions = env.action_spec["index"].n
        a0, k, t_first = len(env.capture.arrivals), 0, time.perf_counter()
        while True:
            a = int(torch.randint(n_actions, (1,), generator=rng))
            prof.cur, prof.last_snap, prof.last_reply = {}, None, None
            ts = time.perf_counter()
            rec = env.step(TensorDict({("action", "index"): torch.tensor([a])}, batch_size=[1]))
            t_done = time.perf_counter()
            cur, prof.cur = prof.cur, None
            cur["total"] = t_done - ts
            frame = env._last_frame
            if frame is not None and prof.last_snap is not None:
                frame_bytes = frame.pixels.nbytes
                cur["frame_age_at_arrival"] = frame.t_arrival - prof.last_snap["qpc"]
                cur["frame_age_at_use"] = t_done - prof.last_snap["qpc"]
                if prof.last_reply is not None:
                    cur["reply_to_frame"] = frame.t_arrival - prof.last_reply["qpc"]
            steps.append(cur)
            k += 1
            if k == 60 and prof.obs_path is not None and not prof.obs_path.exists():
                import cv2

                cv2.imwrite(str(prof.obs_path), rec[K.PIXELS][0, 0].numpy(), [cv2.IMWRITE_WEBP_QUALITY, 101])
            if not env.health().ok or rec[K.TERMINATED].any() or rec[K.TRUNCATED].any():
                break
        wall = time.perf_counter() - t_first
        episodes.append(
            {
                "steps": k,
                "decisions_per_s": round(k / wall, 1),
                "frames_per_decision": round((len(env.capture.arrivals) - a0) / k, 2),
                "valid": env.health().ok,
            }
        )
        print(json.dumps({"clock": env.clock, **episodes[-1]}), flush=True)
    res = usage.stop()
    section_s = time.perf_counter() - t_section
    n_frames = len(env.capture.arrivals) - arrivals0
    n_steps = len(steps)
    for s in steps:
        s["rest"] = s["total"] - sum(s.get(p, 0.0) for p in PHASES if p != "rest") - s.get("other_mod", 0.0)
    total = sum(s["total"] for s in steps)
    out = {
        "clock": env.clock,
        "episodes": episodes,
        "phases_ms": {
            p: {**stats([s.get(p, 0.0) for s in steps]), "share": round(sum(s.get(p, 0.0) for s in steps) / total, 3)}
            for p in (*PHASES, "total")
        },
        "latency_ms": {
            p: stats([s[p] for s in steps if p in s])
            for p in ("reply_to_frame", "frame_age_at_arrival", "frame_age_at_use")
        },
        "throughput": {
            "decisions_per_s_stepping": round(n_steps / total, 1),
            "decisions_per_s_with_resets": round(n_steps / section_s, 1),
            "reset_s_mean": round(t_reset_total / n, 2),
            "captured_frames_per_s": round(n_frames / section_s, 1),
            "frames_per_decision": round(n_frames / n_steps, 2),
            "captured_frame_bytes": frame_bytes,
            "obs_bytes": int(np.prod(env.record_spec[K.PIXELS].shape)),
            "capture_copy_mib_per_s": round(n_frames * (frame_bytes or 0) / section_s / 2**20, 1),
        },
        "resources": res,
    }
    return out


def capture_ab(env, usage: Usage, n: int) -> dict:
    """The game stepped alone with capture open, then closed. Inputs released; time.step only."""
    env.set_mode("train")
    env.reset()  # step_locked, in the fight
    out = {}
    for label in ("capture_open", "capture_closed"):
        if label == "capture_closed":
            env.capture.close()
            time.sleep(0.5)
        ts = []
        usage.start()
        for _ in range(n):
            t0 = time.perf_counter()
            env.mod.request({"type": "time.step", "frames": env.frames_per_step}, timeout=env.ack_timeout_s)
            ts.append(time.perf_counter() - t0)
        res = usage.stop()
        out[label] = {
            "steps": n,
            "time_step_ms": stats(ts),
            "game_frames_per_s": round(n * env.frames_per_step / sum(ts), 1),
            "resources": res,
        }
        print(json.dumps({label: out[label]["time_step_ms"]}), flush=True)
    return out


def micro(env, n: int = 300) -> dict:
    f = env.capture.latest().pixels
    h, w = env.obs.size if hasattr(env.obs, "size") else (90, 160)
    small = np.ascontiguousarray(np.zeros((h, w, 4), np.uint8))
    full_win = np.zeros((f.shape[0] + 40, f.shape[1] + 16, 4), np.uint8)  # a window frame with borders

    def bench(fn):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return stats(ts)

    return {
        "captured_frame_shape": list(f.shape),
        "obs_full_frame_ms": bench(lambda: env.obs(f.copy())),
        "obs_frame_at_obs_size_ms": bench(lambda: env.obs(small.copy())),
        "copy_full_frame_ms": bench(lambda: f.copy()),
        "capture_callback_copy_ms": bench(lambda: np.array(full_win[32 : 32 + f.shape[0], 8 : 8 + f.shape[1]])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2, help="step_locked episodes")
    ap.add_argument("--realtime-episodes", type=int, default=1)
    ap.add_argument("--ab-steps", type=int, default=300, help="0 = skip; only for WgcFrames")
    ap.add_argument("--tag", default="", help="added to the output file name")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    from m2_hk_env_check import make_env  # same folder

    env = make_env(["env=hk", *args.overrides])
    prof, rng = Profile(), torch.Generator().manual_seed(0)
    out: dict = {"display_hz": display_hz(), "logical_cpus": psutil.cpu_count()}
    tag = f"-{args.tag}" if args.tag else ""
    path = Path("outputs/profile") / f"capture-{datetime.now():%Y%m%d-%H%M%S}{tag}.json"
    out["frame_source"] = "mod" if env.frames.exact else "wgc"
    out["window"] = list(env.window_size)
    out["mod_frames"] = env.mod_options.get("frame_share")
    path.parent.mkdir(parents=True, exist_ok=True)
    gpu = Gpu()
    try:
        t0 = time.perf_counter()
        env.open()
        out["open_s"] = round(time.perf_counter() - t0, 1)
        env.capture.record_arrivals = True
        instrument(env, prof)
        prof.obs_path = path.with_suffix(".obs.webp")
        usage = Usage(window_pid(env.hwnd), gpu)
        usage.start()
        time.sleep(3.0)  # the game runs on its own (realtime, capped at fps) with capture open; nothing is read
        out["idle_realtime"] = usage.stop()
        env.set_mode("train")
        out["step_locked"] = run_episodes(env, prof, usage, rng, args.episodes)
        if args.realtime_episodes:
            env.set_mode("eval")
            out["realtime"] = run_episodes(env, prof, usage, rng, args.realtime_episodes)
        out["micro"] = micro(env)
        if not env.frames.exact and args.ab_steps:
            out["capture_ab"] = capture_ab(env, usage, args.ab_steps)
        if env.frames.exact:
            out["mod_frames_torn"] = env.capture.torn
    finally:
        with contextlib.suppress(Exception):
            out["stats"] = dict(env.stats)
        env.close()
        gpu.close()
        path.write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k not in ("step_locked", "realtime")}, indent=2))
        for sec in ("step_locked", "realtime"):
            if sec in out:
                print(sec, json.dumps({k: v for k, v in out[sec].items() if k != "episodes"}, indent=2))
        print("written", path)


if __name__ == "__main__":
    main()
