"""``hkrl [--plugins a,b] <command> [hydra overrides…]`` (spec 09 §4).

Each command is a ``@hydra.main`` app over the same config tree. ``main`` consumes its own flags and the
command name, rewrites ``sys.argv`` to ``[prog, *overrides]`` and calls the app, which keeps Hydra's run
directories, logging and ``--multirun``. Library use: ``compose(overrides)`` then ``train(cfg)``/``check(cfg)``.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import hydra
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
USAGE = """usage: hkrl [--plugins a,b] <command> [overrides...]

commands:
  train   build and run a schedule
  check   compose, patch and validate a config without running it
  record  record demonstrations: you play, episodes go to <run dir>/episodes (03 §6)
  resume  resume <run dir>: continue a run from its newest checkpoint
  eval    eval <run dir> [checkpoint]: play the evaluation phases with a checkpoint, no learning
  list    list registered components, presets and tricks
"""

log = logging.getLogger("hkrl")

#: Errors that describe a bad config; the CLI prints them without a traceback.
CONFIG_ERRORS = (BuildError, PipelineError, PatchError, ScheduleError, RegistryError)


def _guarded(fn):
    def run(cfg: DictConfig) -> None:
        try:
            fn(cfg)
        except CONFIG_ERRORS as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)

    run.__name__ = fn.__name__
    return run


def _prepare(cfg: DictConfig) -> DictConfig:
    """Record loaded plugins in ``run.plugins`` (output only, 09 §3.1)."""
    if cfg.get("run", {}).get("plugins"):
        raise BuildError("run.plugins is output only; load plugins with `hkrl --plugins a,b` or HKRL_PLUGINS")
    out = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    assert isinstance(out, DictConfig)
    out.run.plugins = plugins.loaded()
    return out


def compose(overrides: Sequence[str] = ()) -> DictConfig:
    """Compose the run config without a Hydra run directory (notebooks, tests)."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_module

    plugins.registry()
    extra = [d for d in plugins.registry().config_dirs if d != f"pkg://{CONFIG_MODULE}"]
    overrides = [*overrides, *([f"hydra.searchpath=[{','.join(extra)}]"] if extra else [])]
    with initialize_config_module(CONFIG_MODULE, version_base="1.3"):
        return hydra_compose(CONFIG_NAME, overrides=list(overrides))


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


@hydra.main(config_path=f"pkg://{CONFIG_MODULE}", config_name=CONFIG_NAME, version_base="1.3")
@_guarded
def _train_app(cfg: DictConfig) -> None:
    from hydra.core.hydra_config import HydraConfig

    result = train(cfg, HydraConfig.get().runtime.output_dir)
    print(json.dumps(result["metrics"], indent=2))


@hydra.main(config_path=f"pkg://{CONFIG_MODULE}", config_name=CONFIG_NAME, version_base="1.3")
@_guarded
def _check_app(cfg: DictConfig) -> None:
    check(cfg)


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


@hydra.main(config_path=f"pkg://{CONFIG_MODULE}", config_name=CONFIG_NAME, version_base="1.3")
@_guarded
def _record_app(cfg: DictConfig) -> None:
    from hydra.core.hydra_config import HydraConfig

    print(json.dumps(record(cfg, HydraConfig.get().runtime.output_dir), indent=2))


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


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--plugins"]:
        if len(args) < 2:
            sys.exit("--plugins needs a comma-separated list of modules")
        plugins.load([m for m in args[1].split(",") if m])
        args = args[2:]
    if not args or args[0] in ("-h", "--help"):
        print(USAGE)
        return
    command, *overrides = args
    if command == "list":
        _list()
        return
    if command in ("resume", "eval"):
        if not 1 <= len(overrides) <= (1 if command == "resume" else 2):
            sys.exit(f"usage: hkrl {command} <run dir>" + ("" if command == "resume" else " [checkpoint]"))
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
        try:
            result = (resume if command == "resume" else evaluate)(*overrides)
        except CONFIG_ERRORS as e:
            sys.exit(f"error: {e}")
        print(json.dumps(result["metrics"], indent=2))
        return
    apps = {"train": _train_app, "check": _check_app, "record": _record_app}
    if command not in apps:
        sys.exit(f"unknown command {command!r}\n\n{USAGE}")
    extra = [d for d in plugins.registry().config_dirs if d != f"pkg://{CONFIG_MODULE}"]
    if extra:
        overrides.append(f"hydra.searchpath=[{','.join(extra)}]")
    sys.argv = [f"hkrl {command}", *overrides]
    apps[command]()
