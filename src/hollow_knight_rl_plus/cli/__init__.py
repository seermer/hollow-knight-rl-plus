"""``hkrl [--plugins a,b] <command> ...`` (spec 09 §4).

Every experiment is a file: ``hkrl train --config experiments/x.yaml --name x``. The file names its bases in a
Hydra ``defaults`` list (a packaged bundle such as ``/experiment/hk_hornet``, preset choices such as
``override /algo: ppo``, tricks as ``/trick: [drq]``, or another file in its own folder by its name) and then sets
what it changes. The run goes to ``outputs/<name>``; there are no command-line overrides. Library use:
``compose(overrides)`` or ``compose_file(path)``, then ``train(cfg, out)``/``check(cfg)``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from hydra.errors import HydraException
from omegaconf import DictConfig, OmegaConf

from .. import plugins
from ..core.events import EventBus
from ..core.patches import PatchError
from ..core.pipeline import PipelineError
from ..core.registry import RegistryError
from ..runners.build import Build, BuildError, build_hooks, build_run
from ..runners.driver import ScheduleError
from ..runtime import acceptance

CONFIG_MODULE = "hollow_knight_rl_plus.conf"
CONFIG_NAME = "run"
#: where runs go: ``outputs/<name>``
OUTPUTS = Path("outputs")
#: the config group an experiment file and the files beside it are loaded into (09 §4)
FILE_GROUP = "experiments"

log = logging.getLogger("hkrl")

#: Errors that describe a bad config; the CLI prints them without a traceback.
CONFIG_ERRORS = (BuildError, PipelineError, PatchError, ScheduleError, RegistryError)


def _prepare(cfg: DictConfig) -> DictConfig:
    """Record loaded plugins in ``run.plugins`` (output only, 09 §3.1)."""
    if cfg.get("run", {}).get("plugins"):
        raise BuildError("run.plugins is output only; load plugins with `hkrl --plugins a,b` or HKRL_PLUGINS")
    out = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    assert isinstance(out, DictConfig)
    out.run.plugins = plugins.loaded()
    return out


def _searchpath() -> list[str]:
    extra = [d for d in plugins.registry().config_dirs if d != f"pkg://{CONFIG_MODULE}"]
    return [f"hydra.searchpath=[{','.join(extra)}]"] if extra else []


def compose(overrides: Sequence[str] = ()) -> DictConfig:
    """Compose the run config from Hydra overrides (library use: notebooks, tests)."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_module

    plugins.registry()
    with initialize_config_module(CONFIG_MODULE, version_base="1.3"):
        return hydra_compose(CONFIG_NAME, overrides=[*overrides, *_searchpath()])


def compose_file(path: str | Path, overrides: Sequence[str] = ()) -> DictConfig:
    """Compose the run config of an experiment file (09 §4). Every ``.yaml`` beside it is loaded too, so a file
    can name a sibling as its base (``- base_name`` in its defaults list); all of them apply at the top level."""
    from hydra.core.config_store import ConfigStore

    path = Path(path)
    if not path.is_file():
        raise BuildError(f"no experiment file {path}")
    store = ConfigStore.instance()
    for f in sorted(path.parent.glob("*.yaml")):
        store.store(group=FILE_GROUP, name=f.stem, node=OmegaConf.load(f), package="_global_")
    return compose([f"+{FILE_GROUP}={path.stem}", *overrides])


def summary(build: Build) -> str:
    """What ``hkrl check`` prints: applied patches, resolved stage order, windows, acting path."""
    lines = []
    if build.patches:
        lines.append("applied patches:")
        lines += [f"  {p.trick}[{p.index}] {p.op} {p.path}" for p in build.patches]
    lines += build.algorithm.describe()
    actor = build.runner.collector.actor
    lines.append(
        f"actor: history W={actor.plan.history}, steps {[s.name for s in actor.plan.steps]}, "
        f"modules {list(actor.modules)}, selector {type(actor.selector).__name__}"
    )
    lines.append(f"schedule: {[p.name for p in build.schedule]}")
    lines.append(f"record keys: {len(build.record_spec.keys())}")
    return "\n".join(lines)


def check(cfg: DictConfig) -> Build:
    build = build_run(_prepare(cfg), plugins.registry(), device="cpu")
    print(summary(build))
    print("OK")
    return build


def train(cfg: DictConfig, output_dir: str | Path | None = None) -> dict:
    """Build and run the schedule. With a run directory, the composed config is frozen there as ``config.yaml``
    first (what ``resume`` and ``eval`` read), and the ``checkpoint`` hook saves into it (07 §4)."""
    cfg = _prepare(cfg)
    out = Path(output_dir) if output_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    return _run(cfg, out)


def resume(run_dir: str | Path) -> dict:
    """Continue a run from its newest checkpoint, with the run's frozen ``config.yaml``, in the same run
    directory: the schedule goes on where it stopped (07 §4). Only the newest has the replay, so only it resumes."""
    from ..runners.checkpoint import checkpoints

    out = Path(run_dir)
    cfg = _frozen(out)
    path = (checkpoints(out) or [None])[-1]
    if path is None:
        raise BuildError(f"{out} has no checkpoints to resume from")
    return _run(cfg, out, resume_from=path)


def evaluate(run_dir: str | Path, checkpoint: str | Path | None = None, output_dir: str | Path | None = None) -> dict:
    """Play the schedule's evaluation phases (``collect.mode: eval``) with a checkpoint's learner, without
    learning (09 §4). Results go to ``output_dir`` (default ``<run dir>/eval-<checkpoint>``)."""
    from ..runners.checkpoint import Checkpoint, checkpoints, load

    run = Path(run_dir)
    cfg = _frozen(run)
    path = Path(checkpoint) if checkpoint is not None else (checkpoints(run) or [None])[-1]
    if path is None:
        raise BuildError(f"{run} has no checkpoints to evaluate")
    out = Path(output_dir) if output_dir is not None else run / f"eval-{path.stem}"
    out.mkdir(parents=True, exist_ok=True)
    events = EventBus()
    build = build_run(cfg, plugins.registry(), events=events, output_dir=str(out))
    phases = [replace(p, learn=None) for p in build.schedule if p.collect is not None and p.collect.mode == "eval"]
    if not phases:
        raise BuildError("the schedule has no evaluation phase (collect.mode: eval)")
    load(build, path, replay=False)
    hooks = build_hooks(cfg, plugins.registry(), str(out), run=build)
    events.hooks.update({n: h for n, h in hooks.items() if not isinstance(h, Checkpoint)})  # nothing is learned
    report = build.runner.run(phases)
    result = {"checkpoint": str(path), "metrics": report.metrics, "wall_s": report.wall_s}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result


def _frozen(run_dir: Path) -> DictConfig:
    """A run's frozen config, with the plugin modules it was trained with loaded again."""
    path = run_dir / "config.yaml"
    if not path.exists():
        raise BuildError(f"{run_dir} has no config.yaml (written when `hkrl train` starts)")
    cfg = OmegaConf.load(path)
    assert isinstance(cfg, DictConfig)
    names = [p["name"] for p in cfg.run.get("plugins", []) or [] if p.get("source") == "module"]
    plugins.load([n for n in names if n != "builtin"])
    cfg.run.plugins = plugins.loaded()
    return cfg


def _run(cfg: DictConfig, out: Path | None, resume_from: Path | None = None) -> dict:
    events = EventBus()
    build = build_run(cfg, plugins.registry(), events=events, output_dir=str(out) if out else None)
    if resume_from is not None:
        from ..runners.checkpoint import load

        load(build, resume_from)
        c = build.runner.counters
        log.info("resuming %s: phase %s, env steps %d, updates %s", resume_from, c.phase, c.env_steps, c.updates)
    events.hooks.update(build_hooks(cfg, plugins.registry(), str(out) if out else None, run=build))
    from ..runtime.tensorboard import TensorBoardLogger

    for hook in events.hooks.values():
        if isinstance(hook, TensorBoardLogger) and hook.log_dir is not None:
            log.info("live dashboard: tensorboard --logdir %s", hook.log_dir.parent.parent.parent)
    log.info("\n%s", summary(build))
    report = build.runner.run(build.schedule, resume=resume_from is not None)
    result: dict = {"metrics": report.metrics, "wall_s": report.wall_s}
    checks = (cfg.get("acceptance") or {}).get("checks") or {}
    if checks:
        results = acceptance.evaluate(report.metrics, OmegaConf.to_container(checks, resolve=True))
        result["acceptance"] = {"passed": all(r["passed"] for r in results), "checks": results}
        log.info("acceptance:\n%s", acceptance.table(results))
    if out is not None:
        (out / "result.json").write_text(json.dumps(result, indent=2))
        (out / "resolved.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(build.config)))
    return result


def record(cfg: DictConfig, output_dir: str | Path) -> dict:
    """Record ``record.episodes`` demonstrations with the env in human input mode (03 §6)."""
    from ..data.episodes import EpisodeFileSink
    from ..runners.build import build_env, run_meta
    from ..runners.recorder import DemoRecorder

    cfg = _prepare(cfg)
    opts = OmegaConf.to_container(cfg.get("record") or {}, resolve=True)
    assert isinstance(opts, dict)
    env = build_env(cfg, plugins.registry(), input_mode="human")
    # only what episode metadata reads: the model is never built here, so its env-derived fields stay unresolved
    resolved = {k: OmegaConf.to_container(cfg[k], resolve=True) for k in ("env", "run") if k in cfg}
    sink = EpisodeFileSink(
        output_dir=str(output_dir),
        keep_tags=("demo", "eval"),
        max_disk_gb=float(opts.get("max_disk_gb", 50.0)),
        keep_last=10_000,
        run_meta={**run_meta(resolved, str(output_dir)), "recorded_by": "human"},
    )
    tags = tuple(opts.get("tags") or ("demo",))
    log.info("recording %s demonstrations: play the fight in the game window", opts.get("episodes", 5))
    report = DemoRecorder(env, [sink], episodes=int(opts.get("episodes", 5)), tags=tags).run()
    log.info("%s; episode files in %s", report.summary(), Path(output_dir) / "episodes")
    return {"episodes": len(report.episodes), "steps": report.steps, "unrepresentable": report.unrepresentable}


def _list() -> None:
    reg = plugins.registry()
    for group in reg.groups():
        print(f"{group}:")
        for e in reg.in_group(group):
            provides = f"  provides {['/'.join(k) for k in e.provides]}" if e.provides else ""
            print(f"  {e.name:22s} {e.path}{provides}")
    for group, names in config_options(reg.config_dirs).items():
        print(f"{group} (config):")
        for name in names:
            print(f"  {name}")


def config_options(config_dirs: Sequence[str]) -> dict[str, list[str]]:
    """Presets and tricks by config group (``algo``, ``env``, ``trick``, …) across the config directories
    (``pkg://`` and ``file://``), as ``hkrl list`` prints them."""
    from importlib.resources import files

    out: dict[str, set[str]] = {}
    for d in config_dirs:
        if d.startswith("pkg://"):
            root: Any = files(d.removeprefix("pkg://"))
        else:
            root = Path(d.removeprefix("file://"))
        for group in root.iterdir():
            if group.is_dir() and not group.name.startswith(("_", ".")):
                names = {f.name.removesuffix(".yaml") for f in group.iterdir() if f.name.endswith(".yaml")}
                out.setdefault(group.name, set()).update(names)
    return {g: sorted(n) for g, n in sorted(out.items())}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hkrl", description="Hollow Knight RL: one experiment file per run.")
    parser.add_argument("--plugins", default="", help="comma-separated plugin modules to load (09 §3.1)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    for name, text, named in [
        ("train", "build and run a schedule into outputs/<name>", True),
        ("check", "compose, patch and validate an experiment without running it", False),
        ("record", "record demonstrations: you play, episodes go to outputs/<name>/episodes (03 §6)", True),
    ]:
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", required=True, help="the experiment file")
        if named:
            p.add_argument("--name", required=True, help="the run's name: its folder outputs/<name>")
    p = sub.add_parser("resume", help="continue a run from its newest checkpoint")
    p.add_argument("name", help="the run's name (outputs/<name>)")
    p = sub.add_parser("eval", help="play the evaluation phases with a checkpoint, no learning")
    p.add_argument("name", help="the run's name (outputs/<name>)")
    p.add_argument("checkpoint", nargs="?", help="a checkpoint file (default: the newest)")
    sub.add_parser("list", help="list registered components, presets and tricks")
    return parser


def _new_run_dir(name: str) -> Path:
    out = OUTPUTS / name
    if out.exists():
        raise BuildError(f"{out} already exists: pick another --name, or continue it with `hkrl resume {name}`")
    out.mkdir(parents=True)
    return out


def _run_dir(name: str) -> Path:
    out = OUTPUTS / name
    if not out.is_dir():
        raise BuildError(f"no run {out}")
    return out


def _logging(out: Path | None) -> None:
    """Console, plus ``<run dir>/hkrl.log`` (appended to on resume and eval)."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if out is not None:
        handlers.append(logging.FileHandler(out / "hkrl.log", encoding="utf-8"))
    fmt = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers, force=True)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    plugins.load([m for m in args.plugins.split(",") if m])
    if args.command == "list":
        _list()
        return
    try:
        if args.command == "check":
            _logging(None)
            check(compose_file(args.config))
            return
        if args.command in ("train", "record"):
            cfg = compose_file(args.config)  # a broken file fails before the run directory is made
            out = _new_run_dir(args.name)
            _logging(out)
            result = train(cfg, out) if args.command == "train" else record(cfg, out)
        else:
            out = _run_dir(args.name)
            _logging(out)
            result = resume(out) if args.command == "resume" else evaluate(out, args.checkpoint)
    except (*CONFIG_ERRORS, HydraException) as e:  # a bad config or experiment file: no traceback
        sys.exit(f"error: {e}")
    print(json.dumps(result.get("metrics", result), indent=2))
