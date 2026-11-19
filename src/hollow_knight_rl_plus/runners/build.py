"""Build a run from a composed config (spec 07 §2).

Steps 3-8 of the build sequence: schema patches, schema description, the remaining patches, target
resolution and field checks, construction, validation. Components are reached through the registry
(by name or import path), never imported here, so this module follows the import rules of 09 §1.1.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from ..agent.model import Model, keyed
from ..core import keys as K
from ..core.counters import Counters
from ..core.data import Buffer
from ..core.events import EventBus
from ..core.learning import StageKind
from ..core.patches import (
    AppliedPatch,
    PatchContext,
    apply_tricks,
    check_applied,
    expand_program_copies,
    schema_subtrees,
)
from ..core.pipeline import StepEntry
from ..core.registry import Registry, import_path
from ..core.specs import Composite
from ..data.replay import ReplayBuffer
from .async_driver import Spawn
from .collector import CollectTarget, record_spec
from .driver import SyncDriver
from .runner import Runner
from .schedule import CollectSpec, LearnSpec, Phase

log = logging.getLogger(__name__)

#: Slot path → registry group; the first matching pattern wins (most specific first). ``#`` = list index.
SLOT_GROUPS: tuple[tuple[str, str], ...] = (
    ("env", "env"),
    ("model.modules.*", "module"),
    ("algo.algorithm", "algorithm"),
    ("algo.programs.*.source", "data_source"),
    ("algo.programs.*.loop", "update_loop"),
    ("algo.programs.*.stages.optimize", "optimize_rule"),
    ("algo.programs.*.stages.optimize.optimizer", "optimizer"),
    ("algo.programs.*.stages.optimize.grad_transforms.*", "grad_transform"),
    ("algo.programs.*.stages.optimize.lr_scale", "scalar_schedule"),
    ("algo.programs.*.stages.*.*", "step"),
    ("hooks.*", "hook"),
    ("env.codec", "action_codec"),
    ("env.frames", "frames"),
    ("env.obs", "obs_pipeline"),
    ("env.reward.*", "reward_term"),
    ("env.termination.*", "termination_rule"),
    ("model.dist", "action_distribution"),
    ("driver", "driver"),
    ("actor.selector", "action_selector"),
    ("schedule.phases.#.collect.selector", "action_selector"),
    ("buffer", "buffer"),
    ("buffer.sampler", "sampler"),
    ("sinks.*", "step_sink"),
)
#: Reserved entry fields stripped before instantiation (07 §1).
STEP_FIELDS = ("_after_", "_before_", "_order_", "_enabled_when_", "acting")
MODULE_FIELDS = ("in_keys", "out_keys")
HYDRA_FIELDS = ("_target_", "_partial_", "_convert_", "_recursive_", "_args_")


class BuildError(ValueError):
    """A config that cannot be built; the message names the config path."""


@dataclass
class Build:
    config: dict  # resolved and patched
    runner: Runner
    schedule: list[Phase]
    algorithm: Any
    record_spec: Composite
    patches: list[AppliedPatch] = field(default_factory=list)


# --- config paths ---------------------------------------------------------------


def _glob(pattern: str, parts: list[str]) -> bool:
    pat = pattern.split(".")
    return len(pat) == len(parts) and all(
        p == "*" and not x.isdigit() or p == "#" and x.isdigit() or p == x for p, x in zip(pat, parts, strict=True)
    )


def slot_group(parts: list[str]) -> str | None:
    for pattern, group in SLOT_GROUPS:
        if _glob(pattern, parts):
            return group
    return None


def _walk(node: Any, parts: list[str]):
    yield parts, node
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, [*parts, str(k)])
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, [*parts, str(i)])


def resolve_targets(cfg: dict, registry: Registry) -> None:
    """Replace every short ``_target_`` with its import path and check fields against the signature."""
    for parts, node in list(_walk(cfg, [])):
        if parts[:1] == ["trick"] or not isinstance(node, dict) or "_target_" not in node:
            continue  # trick nodes hold patch definitions (data), applied already
        where = ".".join(parts) or "<root>"
        group = slot_group(parts)
        try:
            obj = registry.resolve(str(node["_target_"]), group)
        except LookupError as e:
            raise BuildError(f"{where}: {e}") from e
        node["_target_"] = f"{obj.__module__}.{obj.__qualname__}"
        reserved = set(HYDRA_FIELDS)
        if group == "step":
            reserved |= set(STEP_FIELDS)
        if group == "module":
            reserved |= set(MODULE_FIELDS)
        if group == "buffer":
            reserved |= {"exclude"}  # read by the builder (the stored spec), not the buffer
        _check_fields(obj, {k for k in node if k not in reserved}, where)


def _check_fields(obj: Callable[..., Any], fields: set[str], where: str) -> None:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return
    unknown = sorted(fields - set(sig.parameters))
    if unknown:
        raise BuildError(f"{where}: {obj.__qualname__} has no field(s) {unknown}; fields: {list(sig.parameters)}")


def _make(node: Any, **inject: Any) -> Any:
    """Instantiate a resolved node; ``inject`` fills constructor arguments the config does not set and the
    target accepts (others are skipped, so e.g. a sink that does not take ``buffer`` is not given one)."""
    node = {k: v for k, v in node.items() if k not in STEP_FIELDS + MODULE_FIELDS}
    if inject:
        try:
            params = inspect.signature(import_path(node["_target_"])).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            inject = {k: v for k, v in inject.items() if k in params and k not in node}
    if not inject:
        return instantiate(node, _convert_="all")
    # injected objects bypass Hydra, which would convert dataclass instances into configs
    return instantiate({**node, "_partial_": True}, _convert_="all")(**inject)


# --- the build ------------------------------------------------------------------


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _resolved(cfg: dict, path: str) -> Any:
    """Resolve interpolations of one subtree against the whole config."""
    node = OmegaConf.select(OmegaConf.create(cfg), path)
    return (
        OmegaConf.to_container(node, resolve=True) if isinstance(node, DictConfig) or OmegaConf.is_list(node) else node
    )


def build_run(
    cfg: DictConfig | dict,
    registry: Registry,
    *,
    device: str | None = None,
    events: EventBus | None = None,
    output_dir: str | None = None,
) -> Build:
    raw = cfg if isinstance(cfg, dict) else OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(raw, dict)
    d: dict = copy.deepcopy(raw)
    run = _resolved(d, "run") or {}
    torch.manual_seed(int(run.get("seed", 0)))
    expand_program_copies(d)  # tricks must see copied programs' steps (09 §5)
    tricks = d.get("trick") or {}
    ctx = PatchContext(tricks=list(tricks), tags=list(run.get("tags", [])))

    # 3. schema-defining patches (config conditions only)
    applied = apply_tricks(d, tricks, ctx, pass_no=1, fn_resolver=registry.resolve)

    # 4. schemas: the env's record spec; selectors' behaviour keys; each program's source spec
    env_cfg = _resolved(d, "env")
    resolve_targets({"env": env_cfg}, registry)
    env = _make(env_cfg)
    num_actions = [leaf.n for _, leaf in env.action_spec.leaves() if hasattr(leaf, "n")]
    d["env_info"] = {
        "num_actions": num_actions[0] if len(num_actions) == 1 else None,
        # per action field: n for a categorical field, else its element count (hybrid presets size heads by it)
        "action_sizes": {
            K.key_str(k): leaf.n if hasattr(leaf, "n") else int(torch.Size(leaf.shape).numel())
            for k, leaf in env.action_spec.leaves()
        },
    }
    selector_nodes = {"actor": _resolved(d, "actor.selector")}
    for i, phase in enumerate(d.get("schedule", {}).get("phases", []) or []):
        if (phase.get("collect") or {}).get("selector"):
            selector_nodes[f"phase{i}"] = _resolved(d, f"schedule.phases.{i}.collect.selector")
    policy = _build_policy(_resolved(d, "model.dist"), registry)
    selectors = {}
    for name, node in selector_nodes.items():
        resolve_targets({"actor": {"selector": node}}, registry)
        selectors[name] = _make(node, **policy)
        if not selectors[name].compatible(env.action_spec):
            where = "actor.selector" if name == "actor" else f"schedule.phases.{name[5:]}.collect.selector"
            fields = ", ".join(f"action/{K.key_str(k)}: {leaf!r}" for k, leaf in env.action_spec.leaves())
            raise BuildError(
                f"{where}: {type(selectors[name]).__name__} cannot act on this env's action ({fields}). Value-based "
                "selectors and the default policy read one categorical field (action/index); an action with "
                "other fields needs a policy that covers them (model.dist, e.g. algo=ppo_hybrid)"
            )
    spec = record_spec(env.record_spec, env.action_spec, selectors.values())
    # recurrent state the actor carries is stored with every record (04 §1.1); read from the model config
    model_node = _resolved(d, "model") or {}
    resolve_targets({"model": model_node}, registry)
    state = _build_model(model_node)
    state = state.state_spec(state.acting)
    spec = spec.merge(state)
    stored = replay_spec(spec, _resolved(d, "buffer") or {})
    source_specs = {}
    for pname in d.get("algo", {}).get("programs", {}) or {}:
        src = _resolved(d, f"algo.programs.{pname}.source")
        describe = getattr(registry.resolve(src["_target_"], "data_source"), "describe", None)
        if describe is None:
            raise BuildError(f"algo.programs.{pname}.source: {src['_target_']} has no describe() (07 §2)")
        source_specs[pname] = describe(src, stored, source_specs)

    # 5. remaining patches, every condition available; they may not change what step 4 described
    ctx.env_spec, ctx.source_specs = env.record_spec, source_specs
    schemas = schema_subtrees(d)
    applied += apply_tricks(d, tricks, ctx, pass_no=2, fn_resolver=registry.resolve)
    for warning in check_applied(tricks, applied):
        log.warning(warning)
    after = schema_subtrees(d)
    changed = sorted(k for k in schemas.keys() | after.keys() if schemas.get(k) != after.get(k))
    if changed:
        raise BuildError(
            f"trick patches changed schema-defining paths {changed} after their schemas were described; "
            "patch them at their own paths so they apply in pass 1 (07 §2)"
        )

    # 6. resolve interpolations and targets; check fields
    resolved = OmegaConf.to_container(OmegaConf.create(d), resolve=True)
    assert isinstance(resolved, dict)
    resolved["env"] = env_cfg
    resolved.setdefault("algo", {}).setdefault("algorithm", {"_target_": "PipelineAlgorithm"})
    resolve_targets(resolved, registry)
    for parts, node in _walk(resolved, []):
        if isinstance(node, dict) and slot_group(parts) == "step" and node.get("_enabled_when_") is not None:
            raise BuildError(f"{'.'.join(parts)}: _enabled_when_ is not implemented yet")

    # 7. construct
    dev = _device(device or run.get("device", "auto"))
    counters = Counters()
    model = _build_model(resolved.get("model", {}))
    if model.state_spec(model.acting) != state:
        raise BuildError(
            "model: a pass-2 patch changed the recurrent state of acting modules after the record spec was "
            "described; patch model.modules in pass 1 (config conditions only, 07 §2)"
        )
    buffer = _build_buffer(resolved.get("buffer", {}), stored, seed=run.get("seed"))
    meta = run_meta(resolved, output_dir)
    sinks = {
        n: _make(node, buffer=buffer, output_dir=output_dir, run_meta=meta)
        for n, node in (resolved.get("sinks") or {}).items()
        if node is not None
    }
    programs = {
        pname: _build_program(pname, pnode, buffer, registry, policy, model)
        for pname, pnode in (resolved.get("algo", {}).get("programs") or {}).items()
    }
    for pname, program in programs.items():  # 07 §2 step 7: construction must match the description
        if program.source.spec != source_specs.get(pname):
            raise BuildError(
                f"algo.programs.{pname}.source: the constructed spec differs from describe(); "
                "the source's describe() is wrong"
            )
    algorithm = _make(resolved["algo"]["algorithm"], programs=programs, device=dev, providers=registry.providers)

    # 8. validate: key graph, specs, privilege, stage order; then the acting path
    algorithm.build(model, counters)
    allow_privileged = bool(run.get("allow_privileged_acting", False))
    check_codec_privilege(env, allow_privileged)
    actor = resolved.get("actor", {})
    driver = _make(
        resolved.get("driver") or {"_target_": f"{SyncDriver.__module__}.SyncDriver"},
        counters=counters,
        events=events,
        spawn=Spawn(copy.deepcopy(raw), registry, str(dev)),
        publish_every=int(actor.get("publish_every", 1)),
    )
    runner = Runner(
        env,
        algorithm,
        counters,
        spec,
        selectors["actor"],
        sinks,
        actor_device=_device(actor.get("device", "cpu")) if device is None else device,
        allow_privileged_acting=allow_privileged,
        events=events,
        seed=run.get("seed"),
        publish_every=int(actor.get("publish_every", 1)),
        phase_selectors=[s for n, s in selectors.items() if n != "actor"],
        recurrent_on_sync=str(actor.get("recurrent_on_sync", "defer")),
        driver=driver,
    )
    schedule = _build_schedule(
        resolved.get("schedule", {}), selectors, programs=set(resolved.get("algo", {}).get("programs") or {})
    )
    runner.driver.health_every_s = float(run.get("health_every_s", 60.0))
    runner.driver.validate(schedule, env.can_park)
    return Build(resolved, runner, schedule, algorithm, spec, applied)


def build_env(cfg: DictConfig | dict, registry: Registry, **overrides: Any) -> Any:
    """Only the env of a run config (e.g. for ``hkrl record``), with ``overrides`` set on its node."""
    raw = cfg if isinstance(cfg, dict) else OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(raw, dict)
    node = _resolved(copy.deepcopy(raw), "env")
    if not isinstance(node, dict):
        raise BuildError("env: missing")
    node.update(overrides)
    resolve_targets({"env": node}, registry)
    return _make(node)


def _build_model(node: Mapping) -> Model:
    blocks = {}
    for name, m in (node.get("modules") or {}).items():
        if m is None:
            continue
        if "in_keys" not in m or "out_keys" not in m:
            raise BuildError(f"model.modules.{name}: needs in_keys and out_keys")
        blocks[name] = keyed(_make(m), m["in_keys"], m["out_keys"])
    try:
        return Model(blocks, acting=node.get("acting", []))
    except ValueError as e:
        raise BuildError(f"model: {e}") from e


def build_hooks(cfg: DictConfig | dict, registry: Registry, output_dir: str | None, run: Build | None = None) -> dict:
    """The event hooks of ``hooks.<name>`` (06 §6), in config order. A hook's constructor may take ``output_dir``
    (the run directory, None in library use) and ``run`` (the built run, read-only: what a checkpoint reads); both
    are passed when the config does not set them, and each hook decides what to do without a directory (the
    logger prints only, the dashboard and checkpoints stay off). A hook whose optional dependency is missing is
    skipped with a warning."""
    raw = cfg.get("hooks")
    nodes = (OmegaConf.to_container(raw, resolve=True) if isinstance(raw, DictConfig) else raw) or {}
    if not isinstance(nodes, dict):
        raise BuildError(f"hooks must be a mapping of name -> hook, got {type(nodes).__name__}")
    resolve_targets({"hooks": nodes}, registry)
    hooks = {}
    for name, node in nodes.items():
        if node is None:
            continue
        try:
            hooks[name] = _make(node, output_dir=output_dir, run=run)
        except ImportError as e:
            log.warning("hooks.%s skipped: %s", name, e)
    return hooks


def check_codec_privilege(env: Any, allow_privileged: bool) -> None:
    """The codec's ``decode()`` steers inputs with what it reads, so its ``requires_signals`` are on the acting path
    (01 §5 step 6): privileged ones need ``run.allow_privileged_acting``."""
    reads = [K.as_key(k) for k in getattr(getattr(env, "codec", None), "requires_signals", ())]
    secret = [K.key_str(k) for k in reads if k in env.record_spec and env.record_spec[k].meta.privileged]
    if secret and not allow_privileged:
        raise BuildError(
            f"env.codec reads privileged signals {secret}; set run.allow_privileged_acting to permit "
            "(oracle baselines, debugging)"
        )


def replay_spec(spec: Composite, node: Mapping) -> Composite:
    """Replay stores the record spec minus ``buffer.exclude`` (default ``[extra]``: debug data)."""
    for k in node.get("exclude", ["extra"]) or []:
        if K.as_key(k) in spec:
            spec = spec.delete(k)
    return spec


def _build_buffer(node: Mapping, spec: Composite, seed: int | None) -> Buffer:
    """``buffer._target_`` (default ``ReplayBuffer``; any ``Buffer``, core/data.py) with the stored record spec, the
    run's seed and the built ``sampler`` passed in when it takes them."""
    node = {k: v for k, v in node.items() if k != "exclude"}
    node.setdefault("_target_", f"{ReplayBuffer.__module__}.{ReplayBuffer.__qualname__}")
    inject: dict[str, Any] = {"spec": spec, "seed": seed}
    sampler = node.pop("sampler", None)
    if sampler:
        inject["sampler"] = _make(sampler)
    try:
        return _make(node, **inject)
    except ValueError as e:
        raise BuildError(f"buffer: {e}") from e


def _build_policy(node: Any, registry: Registry) -> dict[str, Any]:
    """``model.dist`` (04 §2), passed as ``dist`` to every selector and step that takes one and does not set its
    own; empty without one (steps then read one categorical field from their logits)."""
    if not node:
        return {}
    resolve_targets({"model": {"dist": node}}, registry)
    return {"dist": _make(node)}


def _build_program(pname: str, node: Mapping, buffer: Any, registry: Registry, policy: Mapping[str, Any], model: Model):
    where = f"algo.programs.{pname}"
    stages: dict[str, dict[str, StepEntry | None]] = {}
    optimize = None
    for stage, entries in (node.get("stages") or {}).items():
        if stage == "optimize":
            optimize = _make(entries)
            continue
        stages[stage] = {}
        for name, e in (entries or {}).items():
            if e is None:
                stages[stage][name] = None
                continue
            step = _make(e, **policy)
            step.acting = bool(e.get("acting", False))
            step._build_config = {k: v for k, v in e.items() if k not in ("_after_", "_before_", "_order_")}
            stages[stage][name] = StepEntry(
                step,
                after=tuple(e.get("_after_", ())),
                before=tuple(e.get("_before_", ())),
                order=int(e.get("_order_", 0)),
            )
    if optimize is None:
        raise BuildError(f"{where}.stages.optimize: missing optimize rule")
    program_cls = registry.resolve("Program", "program")
    return program_cls(
        source=_build_source(node["source"], buffer, model=model, **policy),
        stages=stages,
        optimize=optimize,
        loop=_make(node["loop"]),
        stage_order=node.get("stage_order"),
        stage_kinds={k: StageKind(**v) for k, v in (node.get("stage_kinds") or {}).items()},
        supports=tuple(node.get("supports", ())),
        trained=int(node.get("trained", 1)),
    )


def _build_source(node: Mapping, buffer: Any, **extra: Any) -> Any:
    """A program's data source. Sources that combine others (``sources: {name: {_target_: ...}}``, e.g.
    ``MixtureSource``) get their parts built first; every source may take the run's buffer and its stored record
    spec (``record_spec``, e.g. for a dataset to load episodes into)."""
    node = dict(node)
    parts = node.get("sources")
    if isinstance(parts, Mapping) and parts and all(isinstance(p, Mapping) and "_target_" in p for p in parts.values()):
        node.pop("sources")
        return _make(node, sources={n: _build_source(p, buffer, **extra) for n, p in parts.items()})
    return _make(node, buffer=buffer, record_spec=buffer.spec, **extra)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def run_meta(resolved: Mapping, output_dir: str | None) -> dict:
    """What episode files record about the run that wrote them (03 §4 ``meta.json``): env and game or scenario,
    seed, code version and a hash of the resolved config, so datasets can filter and trace episodes."""
    env = resolved.get("env") or {}
    scenario = env.get("scenario")
    blob = json.dumps(resolved, sort_keys=True, default=str).encode()
    return {
        "output_dir": output_dir,
        "env": env.get("_target_"),
        "game": env.get("game"),
        "scenario": dict(scenario) if isinstance(scenario, Mapping) else scenario,
        "seed": (resolved.get("run") or {}).get("seed"),
        "git_commit": _git_commit(),
        "config_hash": hashlib.sha256(blob).hexdigest()[:16],
    }


def _build_schedule(node: Mapping, selectors: Mapping[str, Any], programs: set[str]) -> list[Phase]:
    """The phases; fields every driver shares (trigger, mode, program names) are checked here."""
    phases = []
    for i, p in enumerate(node.get("phases") or []):
        try:
            phases.append(_build_phase(i, p, selectors, programs))
        except (ValueError, TypeError) as e:
            raise BuildError(f"schedule.phases[{i}] ({p.get('name')}): {e}") from None
    return phases


def _build_phase(i: int, p: Mapping, selectors: Mapping[str, Any], programs: set[str]) -> Phase:
    collect = learn = None
    if p.get("collect") is not None:
        c = dict(p["collect"])
        c.pop("selector", None)
        target = CollectTarget(**c.pop("target", {"episodes": 1}))
        collect = CollectSpec(selector=selectors.get(f"phase{i}"), target=target, tags=tuple(c.pop("tags", ())), **c)
    if p.get("learn") is not None:
        learn = LearnSpec(**p["learn"])
        unknown = sorted(set(learn.programs) - programs) if learn.programs != "all" else []
        if unknown:
            raise ValueError(f"learn.programs {unknown} are not programs of algo.programs {sorted(programs)}")
    return Phase(p["name"], p["until"], collect, learn, tuple(p.get("on_enter") or ()))
