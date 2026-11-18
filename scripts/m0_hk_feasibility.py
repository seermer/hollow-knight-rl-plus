"""M0 feasibility checks on the real game (spec 02 §3.4, 08 §7), with the helper mod route.

Launches the game through the isolated BepInEx tree, then measures: focus and background running, covered and
minimised capture, input while unfocused, signal alignment and latency, step-locked stepping and render ->
capture latency, physics consistency across clock modes, the park (soft pause) state, and N consecutive resets.

    uv run --extra hk python scripts/m0_hk_feasibility.py [--resets 100] [--park-s 30] [--scene GG_Hornet_1]

Results are printed and written to outputs/m0/<timestamp>.json. Requires: Steam running, BepInEx 5 in the
game folder, the mod installed (python -m hollow_knight_rl_plus.envs.hk.install), and save slot 1 in the
isolated save folder holding a save with access to the Hall of Gods.
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from hollow_knight_rl_plus.envs.hk.capture import FrameTimeout, WgcFrameSource
from hollow_knight_rl_plus.envs.hk.hud import MaskCounter
from hollow_knight_rl_plus.envs.hk.install import Layout, find_game_dir
from hollow_knight_rl_plus.envs.hk.launcher import GameLauncher, log_tail
from hollow_knight_rl_plus.envs.hk.mod import ModConnection, ModError

ROLES = ["background", "input", "signals", "time", "reset"]
user32 = ctypes.WinDLL("user32")
SW_SHOWMINNOACTIVE, SW_SHOWNOACTIVATE = 7, 4


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def ms(x):
    return None if x is None else round(1000 * x, 2)


def summary(xs):
    return {
        "n": len(xs),
        "median_ms": ms(statistics.median(xs)) if xs else None,
        "p90_ms": ms(q(xs, 0.9)),
        "p99_ms": ms(q(xs, 0.99)),
        "max_ms": ms(max(xs)) if xs else None,
    }


class Session:
    def __init__(self, args):
        self.args = args
        self.layout = Layout(find_game_dir())
        self.launcher = GameLauncher(self.layout)
        self.mod = ModConnection(port=self.launcher.options.port)
        self.cap: WgcFrameSource | None = None
        self.sig = self.mod.subscribe("signals")
        self.ev = self.mod.subscribe("event")
        self.r: dict = {}

    def req(self, msg, timeout=10.0):
        return self.mod.request(msg, timeout=timeout)

    def boss(self, level=0):
        t = time.perf_counter()
        rep = self.req({"type": "reset.boss", "scene": self.args.scene, "level": level}, timeout=90)
        return rep, time.perf_counter() - t

    def snapshot(self):
        return self.req({"type": "signals.snapshot"})

    def timeline(self, events):
        return self.req({"type": "input.timeline", "events": [{"at": a, "input": i, "value": v} for a, i, v in events]})

    # ---- checks ---------------------------------------------------------------------------------------

    def launch(self):
        t0 = time.perf_counter()
        self.launcher.start()
        hello = self.mod.open(ROLES, {"mute": True, "realtime_fps": 60, "max_block_s": 2.0})
        t_hello = time.perf_counter() - t0
        hwnd = self.launcher.send_to_back()
        time.sleep(3)
        self.r["launch"] = {
            "hello_after_s": round(t_hello, 2),
            "game_version": hello["game_version"],
            "unity_version": hello["unity_version"],
            "focused_at_hello": hello["focused"],
            "focused_3s_later": self.req({"type": "query"})["focused"],
        }
        t1 = time.perf_counter()
        self.req({"type": "reset.load_save", "slot": 1}, timeout=150)
        self.r["launch"]["load_save_s"] = round(time.perf_counter() - t1, 2)
        self.cap = WgcFrameSource(hwnd)
        self.cap.record_arrivals = True
        self.cap.open()
        rep, dt = self.boss()
        self.r["launch"]["first_boss_reset_s"] = round(dt, 2)
        self.r["launch"]["bosses"] = rep["bosses"]
        self.req({"type": "signals.subscribe", "every": 1})

    def background_and_capture(self):
        self.sig.drain()
        self.cap.arrivals.clear()
        time.sleep(3.0)
        snaps, arr = self.sig.drain(), list(self.cap.arrivals)
        frames = [s["frame"] for s in snaps]
        f1 = self.cap.latest()
        time.sleep(0.5)
        f2 = self.cap.latest()
        changed = float(np.mean(np.abs(f1.pixels[..., :3].astype(np.int16) - f2.pixels[..., :3].astype(np.int16))))
        focused = self.req({"type": "query"})["focused"]
        res = {
            "focused": focused,
            "game_fps": round(len(snaps) / 3.0, 1),
            "signal_frame_gaps": sum(b - a != 1 for a, b in itertools.pairwise(frames)),
            "capture_fps_covered": round(len(arr) / 3.0, 1),
            "capture_size": list(f2.pixels.shape),
            "mean_abs_pixel_change_0p5s": round(changed, 2),
            "mod_to_python_latency": summary([s["rx"] - s["qpc"] for s in snaps]),
            "capture_timestamp_minus_arrival": summary([c - a for c, a in arr]),
        }
        # minimised: capture stops, the game must keep simulating, and the state must be detectable
        hwnd = self.cap.hwnd
        user32.ShowWindow(hwnd, SW_SHOWMINNOACTIVE)
        time.sleep(0.5)
        self.sig.drain()
        n0 = len(self.cap.arrivals)
        time.sleep(2.0)
        res["minimised"] = {
            "detected": self.cap.minimised(),
            "capture_frames_in_2s": len(self.cap.arrivals) - n0,
            "game_frames_in_2s": len(self.sig.drain()),
        }
        user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        self.launcher.send_to_back()
        time.sleep(1.0)
        res["minimised"]["focused_after_restore"] = self.req({"type": "query"})["focused"]
        self.r["background"] = res

    def input_unfocused(self):
        self.boss()
        time.sleep(0.3)
        s0 = self.snapshot()["hero"]
        t_send = time.perf_counter()
        ack = self.timeline([(0.0, "right", 1.0), (0.4, "right", 0.0)])
        time.sleep(0.8)
        s1 = self.snapshot()["hero"]
        self.timeline([(0.0, "jump", 1.0), (0.3, "jump", 0.0)])
        ys = []
        for _ in range(20):
            ys.append(self.snapshot()["hero"]["y"])
            time.sleep(0.02)
        snaps = [s for s in self.sig.drain() if s["frame"] >= ack["frame"]]
        moved = next((s["frame"] for s in snaps if abs(s["hero"]["x"] - s0["x"]) > 1e-3), None)
        self.r["input"] = {
            "focused": self.req({"type": "query"})["focused"],
            "dx_after_right_0p4s": round(s1["x"] - s0["x"], 3),
            "max_dy_after_jump": round(max(ys) - s1["y"], 3),
            "send_to_consume_ms": ms(ack["qpc"] - t_send),
            "consume_frame": ack["frame"],
            "frames_from_consume_to_movement": None if moved is None else moved - ack["frame"],
        }

    def step_locked(self):
        self.boss()
        rep = self.req({"type": "time.mode", "mode": "step_locked", "fps": 60})
        reached = [rep["reached"]]
        lat_arrival, lat_capture, extra_frames, game_dt = [], [], [], []
        last = self.cap.latest().index
        for _ in range(40):
            rep = self.req({"type": "time.step", "frames": 4})
            reached.append(rep["reached"])
            t_done = rep["qpc"]
            try:
                f = self.cap.next_after(last, timeout=0.5)
                lat_arrival.append(f.t_arrival - t_done)
                lat_capture.append(f.t_capture - t_done)
                last = f.index
            except FrameTimeout:
                lat_arrival.append(float("nan"))
            n = self.cap.latest().index
            time.sleep(0.1)  # blocked: no new frames should be presented
            extra_frames.append(self.cap.latest().index - n)
            last = self.cap.latest().index
        snaps = self.sig.drain()
        times = [s["time"] for s in snaps if s["frame"] > reached[0]]
        game_dt = [b - a for a, b in itertools.pairwise(times)]
        steps = [b - a for a, b in itertools.pairwise(reached)]
        # a long wait inside the gate turns into a soft pause, not a frozen window
        self.ev.drain()
        t0 = time.perf_counter()
        time.sleep(3.0)
        soft = [e for e in self.ev.drain() if e["name"] == "soft_pause"]
        self.req({"type": "time.mode", "mode": "realtime"})
        good = [x for x in lat_arrival if not math.isnan(x)]
        self.r["step_locked"] = {
            "frames_per_step": sorted(set(steps)),
            "game_dt_per_frame": sorted({round(x, 5) for x in game_dt})[:5],
            "stepped_to_capture_arrival": summary(good),
            "stepped_to_capture_timestamp": summary([x for x in lat_capture if not math.isnan(x)]),
            "steps_without_new_frame": len(lat_arrival) - len(good),
            "new_frames_while_blocked_max": max(extra_frames),
            "soft_pause_after_max_block": [round(e["qpc"] - t0, 2) for e in soft],
        }

    def physics(self):
        """The same scripted input in each clock mode; hero trajectory against game time."""
        seq = [
            (0.0, "right", 1.0),
            (0.25, "jump", 1.0),
            (0.45, "jump", 0.0),
            (0.6, "right", 0.0),
            (0.7, "left", 1.0),
            (0.9, "left", 0.0),
        ]
        probes = [0.2, 0.4, 0.6, 0.8, 1.0]
        out = {}
        for mode, opts in [("realtime", {}), ("step_locked", {"fps": 60}), ("accelerated", {"fps": 60, "scale": 3.0})]:
            runs = []
            for _ in range(3):
                self.boss()
                time.sleep(0.2)
                self.req({"type": "time.mode", "mode": mode, **opts})
                self.sig.drain()
                self.ev.drain()
                ack = self.timeline(seq)
                if mode == "step_locked":
                    for _ in range(80):
                        self.req({"type": "time.step", "frames": 1})
                else:
                    time.sleep(1.4 if mode == "realtime" else 0.6)
                snaps = [s for s in self.sig.drain() if s["frame"] >= ack["frame"]]
                t0, x0, y0 = snaps[0]["time"], snaps[0]["hero"]["x"], snaps[0]["hero"]["y"]
                traj = []
                for p in probes:
                    s = min(snaps, key=lambda s: abs(s["time"] - t0 - p))
                    traj.append((round(s["hero"]["x"] - x0, 3), round(s["hero"]["y"] - y0, 3)))
                hit = any(e["name"] == "hero_damaged" for e in self.ev.drain())
                runs.append({"traj": traj, "damaged": hit})
                self.req({"type": "time.mode", "mode": "realtime"})
            out[mode] = runs
        ref = [r["traj"] for r in out["realtime"] if not r["damaged"]]
        dev = {}
        for mode, runs in out.items():
            ds = (
                [
                    max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(r["traj"], ref[0]))
                    for r in runs
                    if not r["damaged"]
                ]
                if ref
                else []
            )
            dev[mode] = round(max(ds), 3) if ds else None
        self.r["physics"] = {"probes_s": probes, "runs": out, "max_abs_deviation_vs_realtime": dev}

    def park(self):
        self.boss()
        time.sleep(0.5)
        a = self.snapshot()
        self.req({"type": "time.pause"})
        n0 = self.cap.latest().index
        time.sleep(self.args.park_s)
        b = self.snapshot()
        frames_captured = self.cap.latest().index - n0
        self.req({"type": "time.resume"})
        time.sleep(1.0)
        c = self.snapshot()
        self.r["park"] = {
            "seconds": self.args.park_s,
            "game_time_advanced_s": round(b["time"] - a["time"], 4),
            "hero_unchanged": a["hero"]["hp"] == b["hero"]["hp"] and abs(a["hero"]["x"] - b["hero"]["x"]) < 0.05,
            "enemies_hp_unchanged": [e["hp"] for e in a["enemies"]] == [e["hp"] for e in b["enemies"]],
            "frames_captured_while_parked": frames_captured,
            "game_time_after_resume_1s": round(c["time"] - b["time"], 3),
        }

    def hud(self):
        """Pixel mask count against the mod's health, while the hero takes real hits."""
        self.boss()
        time.sleep(1.0)
        hp_max = self.snapshot()["hero"]["hp_max"]
        counter, t_cal = None, time.perf_counter()
        while counter is None:  # the masks animate in after the scene transition
            frame = self.cap.latest().pixels
            try:
                counter = MaskCounter.calibrate(frame, expected=hp_max)
            except ValueError:
                if time.perf_counter() - t_cal > 6:
                    import cv2

                    cv2.imwrite("outputs/m0/hud_calibration_failed.png", frame)
                    raise
                time.sleep(0.2)
        hud_ready_s = round(time.perf_counter() - t_cal + 1.0, 1)
        rng = random.Random(1)
        pairs, last_hit = [], -1.0
        self.ev.drain()
        deadline = time.perf_counter() + 60
        while time.perf_counter() < deadline:
            if any(e["name"] == "hero_damaged" for e in self.ev.drain()):
                last_hit = time.perf_counter()
            if time.perf_counter() - last_hit > 0.8:  # HUD animation settled
                s = self.snapshot()["hero"]
                if s["dead"]:
                    break
                pairs.append((s["hp"], counter.count(self.cap.latest().pixels)))
            key = rng.choice(["left", "right", "right", "jump", "attack"])
            self.timeline([(0.0, key, 1.0), (0.2, key, 0.0)])
            time.sleep(0.25)
            if pairs and pairs[-1][0] <= 1:
                break
        agree = sum(a == b for a, b in pairs)
        self.r["hud"] = {
            "masks_found": len(counter.centers),
            "hud_ready_after_reset_s": hud_ready_s,
            "samples": len(pairs),
            "agreement": round(agree / len(pairs), 3) if pairs else None,
            "hp_values_seen": sorted({a for a, _ in pairs}),
            "mismatches": [p for p in pairs if p[0] != p[1]][:10],
        }

    def resets(self):
        n, times, failures, deaths = self.args.resets, [], [], 0
        rng = random.Random(0)
        for i in range(n):
            try:
                if i % 10 == 9:  # every 10th episode ends with the hero's death
                    self.req({"type": "reset.hero_hp", "hp": 1})
                    self.ev.drain()
                    deadline = time.perf_counter() + 30
                    while time.perf_counter() < deadline and not any(e["name"] == "hero_died" for e in self.ev.drain()):
                        self.timeline([(0.0, rng.choice(["left", "right"]), 1.0), (0.3, "jump", 1.0)])
                        time.sleep(0.4)
                    deaths += 1
                else:  # a short random fight, then a reset mid-fight
                    for _ in range(rng.randint(1, 6)):
                        key = rng.choice(["left", "right", "jump", "attack", "dash"])
                        self.timeline([(0.0, key, 1.0), (0.15, key, 0.0)])
                        time.sleep(0.2)
                _, dt = self.boss()
                times.append(dt)
            except ModError as e:
                failures.append({"i": i, "error": str(e)})
                time.sleep(2)
        self.r["resets"] = {
            "n": n,
            "failures": failures,
            "deaths_tested": deaths,
            "seconds": summary(times) | {"unit": "ms"},
        }

    def close(self):
        if self.cap:
            self.cap.close()
        try:
            self.mod.close()
        finally:
            self.launcher.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resets", type=int, default=100)
    ap.add_argument("--park-s", type=float, default=30.0)
    ap.add_argument("--scene", default="GG_Hornet_1")
    ap.add_argument(
        "--only", nargs="*", default=None, help="subset of: background input step_locked physics park hud resets"
    )
    args = ap.parse_args()
    s = Session(args)
    out = Path("outputs/m0") / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        s.launch()
        for name in ["background", "input", "step_locked", "physics", "park", "hud", "resets"]:
            if args.only and name not in args.only:
                continue
            t = time.perf_counter()
            try:
                getattr(s, {"background": "background_and_capture", "input": "input_unfocused"}.get(name, name))()
            except Exception as e:  # noqa: BLE001 - keep going; record what failed
                s.r[name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"[{name}] {time.perf_counter() - t:.1f}s", json.dumps(s.r.get(name))[:2000], flush=True)
    finally:
        s.close()
        out.write_text(json.dumps(s.r, indent=2))
        print("written", out)
        print(log_tail(s.layout, 8))


if __name__ == "__main__":
    main()
