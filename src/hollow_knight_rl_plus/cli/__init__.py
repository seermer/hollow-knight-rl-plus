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
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from .. import plugins
from ..core.events import EventBus
from ..core.patches import PatchError
from ..core.pipeline import PipelineError
from ..core.registry import RegistryError
from ..runners.build import Build, BuildError, build_run
from ..runners.driver import ScheduleError
from ..runtime import acceptance
from ..runtime.logging import MetricsLogger

CONFIG_MODULE = "hollow_knight_rl_plus.conf"
CONFIG_NAME = "run"
USAGE = """usage: hkrl [--plugins a,b] <command> [overrides...]

commands:
  train   build and run a schedule
  check   compose, patch and validate a config without running it
  record  record demonstrations: you play, episodes go to <run dir>/episodes (03 §6)
  list    list registered components by group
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
    for name, runner in build.algorithm.runners.items():
        plan = runner.plan
        lay = plan.layout
        lines.append(
            f"program {name}: window T={lay.window} (past={lay.past}, trained={lay.trained}, future={lay.future})"
        )
        for stage in plan.stage_order:
            steps = plan.stages.get(stage)
            if steps is None:
                lines.append(f"  {stage}: {type(runner.program.optimize).__name__}")
            else:
                lines.append(f"  {stage}: " + ", ".join(f"{s.name} ({type(s).__name__})" for s in steps))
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
    cfg = _prepare(cfg)
    out = Path(output_dir) if output_dir is not None else None
    every = float(cfg.run.get("log_every_s", 30))
    hooks: dict = {"log": MetricsLogger(out / "metrics.csv" if out else None, every_s=every, echo=log.info)}
    if out is not None and cfg.run.get("tensorboard", True):
        try:
            from ..runtime.tensorboard import TensorBoardLogger

            hooks["tensorboard"] = TensorBoardLogger(out / "tb")
            log.info("live dashboard: tensorboard --logdir %s", out.parent.parent)
        except ImportError:
            log.warning("tensorboard is not installed (uv sync --extra tb); no live dashboard")
    events = EventBus(hooks)
    build = build_run(cfg, plugins.registry(), events=events, output_dir=str(out) if out else None)
    log.info("\n%s", summary(build))
    report = build.runner.run(build.schedule)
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
    apps = {"train": _train_app, "check": _check_app, "record": _record_app}
    if command not in apps:
        sys.exit(f"unknown command {command!r}\n\n{USAGE}")
    extra = [d for d in plugins.registry().config_dirs if d != f"pkg://{CONFIG_MODULE}"]
    if extra:
        overrides.append(f"hydra.searchpath=[{','.join(extra)}]")
    sys.argv = [f"hkrl {command}", *overrides]
    apps[command]()
