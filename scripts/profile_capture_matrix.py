"""Screen capture vs mod-side frames at several observation sizes: runs ``profile_capture.py`` once per
(observation size, frame path) and prints comparison tables (markdown). The game window stays at 1280x720 (the
training setup); observations are grayscale, as in ``env=hk``.

    uv run --extra hk --with psutil python scripts/profile_capture_matrix.py            # run all, then tables
    uv run --extra hk --with psutil python scripts/profile_capture_matrix.py --tables   # tables from existing runs

Frame paths:
- ``wgc``: Windows.Graphics.Capture of the game window; the full frame goes to Python, which shrinks it (M0 choice);
- ``mod_sync``: the mod shrinks the finished frame on the GPU to the observation size and reads it back at once;
- ``mod_async``: the same with an asynchronous readback;
- ``mod_full``: the mod reads back the full frame (sync) and Python shrinks it, like WGC frames. At an observation
  as large as the window nobody shrinks anything, so there it is the same run as ``mod_sync``.

Runs whose results already exist are skipped (``--rerun`` repeats them).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

OUT = Path("outputs/profile")
WINDOW = (1280, 720)
SIZES = [(160, 90), (320, 180), (640, 360), (1280, 720)]  # observation width x height; 160x90 is env=hk's
PATHS = {
    "wgc": ["env/frames=wgc"],
    "mod_sync": ["env.frames.readback=sync"],
    "mod_async": ["env.frames.readback=async"],
    "mod_full": ["env.frames.readback=sync", "env.frames.size=null"],
}


def tag(size, path) -> str:
    if path == "mod_full" and tuple(size) == WINDOW:  # full readback at full size: the mod_sync run
        path = "mod_sync"
    return f"obs-{size[0]}x{size[1]}-{path}"


def run_all(episodes: int, rerun: bool = False) -> None:
    """One game launch (its window opens in front once); every run attaches to it."""
    from hollow_knight_rl_plus.envs.hk.install import Layout, find_game_dir
    from hollow_knight_rl_plus.envs.hk.launcher import GameLauncher, LaunchOptions

    launcher = GameLauncher(Layout(find_game_dir()), LaunchOptions(width=WINDOW[0], height=WINDOW[1]))
    launcher.start()
    launcher.send_to_back(timeout=60.0)
    try:
        for size in SIZES:
            run_size(size, episodes, rerun)
    finally:
        launcher.stop()


def run_size(res, episodes: int, rerun: bool) -> None:
    for name, overrides in PATHS.items():
        if (name == "mod_full" and tuple(res) == WINDOW) or (not rerun and latest(tag(res, name))):
            continue
        cmd = [
            sys.executable,
            "scripts/profile_capture.py",
            "--episodes",
            str(episodes),
            "--realtime-episodes",
            "1",
            "--tag",
            tag(res, name),
            f"env.window=[{WINDOW[0]},{WINDOW[1]}]",
            f"env.obs.size=[{res[1]},{res[0]}]",
            "env.launch=false",
            *overrides,
        ]
        print(">>", tag(res, name), flush=True)
        r = subprocess.run(cmd, check=False, capture_output=True, text=True)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith(('{"clock"', "written"))]
        print("\n".join(lines) or r.stdout[-2000:] + r.stderr[-2000:], flush=True)


def latest(t: str) -> dict | None:
    files = sorted(OUT.glob(f"capture-*-{t}.json"))
    return json.loads(files[-1].read_text()) if files else None


def g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def fmt(v, nd=1):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


ROWS = [
    # (section, label, getter, digits)
    ("Speed (step-locked, training clock)", None, None, 0),
    (None, "Decisions/s (env alone)", lambda d: g(d, "step_locked", "throughput", "decisions_per_s_stepping"), 1),
    (None, "Step time, mean ms", lambda d: g(d, "step_locked", "phases_ms", "total", "mean"), 1),
    (None, "Step time, p95 ms", lambda d: g(d, "step_locked", "phases_ms", "total", "p95"), 1),
    (None, "· game runs its 4 frames, ms", lambda d: g(d, "step_locked", "phases_ms", "game", "mean"), 2),
    (None, "· waiting for the frame, ms", lambda d: g(d, "step_locked", "phases_ms", "capture_wait", "mean"), 2),
    (None, "· observation pipeline, ms", lambda d: g(d, "step_locked", "phases_ms", "obs", "mean"), 2),
    ("Latency (frame age: from the end of its game frame)", None, None, 0),
    (None, "Step-locked, at use, mean ms", lambda d: g(d, "step_locked", "latency_ms", "frame_age_at_use", "mean"), 1),
    (None, "Realtime, at use, mean ms", lambda d: g(d, "realtime", "latency_ms", "frame_age_at_use", "mean"), 1),
    (None, "Realtime, at use, p95 ms", lambda d: g(d, "realtime", "latency_ms", "frame_age_at_use", "p95"), 1),
    ("Data moved", None, None, 0),
    (
        None,
        "Bytes per frame to Python, KB",
        lambda d: (g(d, "step_locked", "throughput", "captured_frame_bytes") or 0) / 1e3,
        0,
    ),
    (
        None,
        "Copied per second (step-locked), MiB/s",
        lambda d: g(d, "step_locked", "throughput", "capture_copy_mib_per_s"),
        1,
    ),
    ("CPU, cores (step-locked)", None, None, 0),
    (None, "Python process", lambda d: g(d, "step_locked", "resources", "cpu_cores", "python"), 2),
    (None, "Game process", lambda d: g(d, "step_locked", "resources", "cpu_cores", "game"), 2),
    (None, "dwm.exe (compositor)", lambda d: g(d, "step_locked", "resources", "cpu_cores", "dwm"), 3),
    (None, "CPU per decision, ms (Python + game + dwm)", lambda d: cpu_per_decision(d), 2),
    ("CPU, cores (realtime, 15 decisions/s)", None, None, 0),
    (None, "Python + game + dwm", lambda d: sum_cpu(d, "realtime"), 2),
    ("Memory and GPU", None, None, 0),
    (None, "RSS Python / game, MiB", lambda d: rss(d), 0),
    (None, "GPU util, step-locked, %", lambda d: g(d, "step_locked", "resources", "gpu", "util_pct_mean"), 1),
    (None, "GPU util, realtime, %", lambda d: g(d, "realtime", "resources", "gpu", "util_pct_mean"), 1),
    (None, "GPU memory (whole GPU), MiB", lambda d: g(d, "step_locked", "resources", "gpu", "mem_mib_max"), 0),
]


def sum_cpu(d, sec):
    c = g(d, sec, "resources", "cpu_cores")
    return None if not c else sum(v for v in c.values() if not math.isnan(v))


def cpu_per_decision(d):
    c, r = sum_cpu(d, "step_locked"), g(d, "step_locked", "throughput", "decisions_per_s_with_resets")
    return None if c is None or not r else 1e3 * c / r


def rss(d):
    r = g(d, "step_locked", "resources", "rss_mib")
    return None if not r else f"{r['python']:.0f} / {r['game']:.0f}"


def tables() -> str:
    out = []
    for res in SIZES:
        runs = {name: latest(tag(res, name)) for name in PATHS}
        if not any(runs.values()):
            continue
        out.append(f"### Observation {res[0]}×{res[1]} gray\n")
        out.append("| | " + " | ".join(f"`{n}`" for n in PATHS) + " |")
        out.append("|---|" + "---|" * len(PATHS))
        for section, label, fn, nd in ROWS:
            if section is not None:
                out.append(f"| **{section}** |" + " |" * len(PATHS))
                continue
            vals = []
            for n in PATHS:
                d = runs[n]
                try:
                    vals.append(fmt(fn(d), nd) if d else "–")
                except (TypeError, KeyError):
                    vals.append("–")
            out.append(f"| {label} | " + " | ".join(vals) + " |")
        out.append("")
    # one compact cross-resolution table
    out.append("### All sizes: decisions/s (step-locked) / realtime frame age at use (ms)\n")
    out.append("| Observation | " + " | ".join(f"`{n}`" for n in PATHS) + " |")
    out.append("|---|" + "---|" * len(PATHS))
    for res in SIZES:
        cells = []
        for n in PATHS:
            d = latest(tag(res, n))
            if not d:
                cells.append("–")
                continue
            a = g(d, "step_locked", "throughput", "decisions_per_s_stepping")
            b = g(d, "realtime", "latency_ms", "frame_age_at_use", "mean")
            cells.append(f"{fmt(a)} / {fmt(b)}")
        out.append(f"| {res[0]}×{res[1]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true", help="only print tables from existing runs")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--rerun", action="store_true", help="repeat runs whose results exist")
    args = ap.parse_args()
    if not args.tables:
        todo = [(r, n) for r in SIZES for n in PATHS if args.rerun or not latest(tag(r, n))]
        if todo:
            run_all(args.episodes, args.rerun)
    text = tables()
    (OUT / "capture-matrix.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
