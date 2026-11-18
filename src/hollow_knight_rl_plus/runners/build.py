"""Build a run from a composed config (spec 07 §2).

Steps 3-8 of the build sequence: schema patches, schema description, the remaining patches, target
resolution and field checks, construction, validation. Components are reached through the registry
(by name or import path), never imported here, so this module follows the import rules of 09 §1.1.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from ..agent.model import Model, keyed
from ..core import keys as K
from ..core.counters import Counters
from ..core.events import EventBus
from ..core.learning import StageKind
from ..core.patches import AppliedPatch, PatchContext, apply_tricks, schema_subtrees
from ..core.pipeline import StepEntry
from ..core.registry import Registry, import_path
from ..core.specs import Composite
from ..data.replay import ReplayBuffer
from .collector import CollectTarget, record_spec
from .runner import Runner
from .schedule import CollectSpec, LearnSpec, Phase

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
    ("algo.programs.*.stages.*.*", "step"),
    ("actor.selector", "action_selector"),
    ("schedule.phases.#.collect.selector", "action_selector"),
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
    tricks = d.get("trick") or {}
    ctx = PatchContext(tricks=list(tricks), tags=list(run.get("tags", [])))

    # 3. schema-defining patches (config conditions only)
    applied = apply_tricks(d, tricks, ctx, pass_no=1, fn_resolver=registry.resolve)

    # 4. schemas: the env's record spec; selectors' behaviour keys; each program's source spec
    env_cfg = _resolved(d, "env")
    resolve_targets({"env": env_cfg}, registry)
    env = _make(env_cfg)
    num_actions = [leaf.n for _, leaf in env.action_spec.leaves() if hasattr(leaf, "n")]
    d["env_info"] = {"num_actions": num_actions[0] if len(num_actions) == 1 else None}
    selector_nodes = {"actor": _resolved(d, "actor.selector")}
    for i, phase in enumerate(d.get("schedule", {}).get("phases", []) or []):
        if (phase.get("collect") or {}).get("selector"):
            selector_nodes[f"phase{i}"] = _resolved(d, f"schedule.phases.{i}.collect.selector")
    selectors = {}
    for name, node in selector_nodes.items():
        resolve_targets({"actor": {"selector": node}}, registry)
        selectors[name] = _make(node)
    spec = record_spec(env.record_spec, env.action_spec, selectors.values())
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
    buffer = _build_buffer(resolved.get("buffer", {}), stored, seed=run.get("seed"))
    sinks = {
        n: _make(node, buffer=buffer, output_dir=output_dir)
        for n, node in (resolved.get("sinks") or {}).items()
        if node is not None
    }
    programs = {
        pname: _build_program(pname, pnode, buffer, registry)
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
    actor = resolved.get("actor", {})
    runner = Runner(
        env,
        algorithm,
        counters,
        spec,
        selectors["actor"],
        sinks,
        actor_device=_device(actor.get("device", "cpu")) if device is None else device,
        allow_privileged_acting=bool(run.get("allow_privileged_acting", False)),
        events=events,
        seed=run.get("seed"),
        publish_every=int(actor.get("publish_every", 1)),
        phase_selectors=[s for n, s in selectors.items() if n != "actor"],
    )
    schedule = _build_schedule(resolved.get("schedule", {}), selectors)
    runner.driver.health_every_s = float(run.get("health_every_s", 60.0))
    runner.driver.validate(schedule, env.can_park)
    return Build(resolved, runner, schedule, algorithm, spec, applied)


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


def replay_spec(spec: Composite, node: Mapping) -> Composite:
    """Replay stores the record spec minus ``buffer.exclude`` (default ``[extra]``: debug data)."""
    for k in node.get("exclude", ["extra"]) or []:
        if K.as_key(k) in spec:
            spec = spec.delete(k)
    return spec


def _build_buffer(node: Mapping, spec: Composite, seed: int | None) -> ReplayBuffer:
    sampler = _make(node["sampler"]) if node.get("sampler") else None
    try:
        return ReplayBuffer(
            spec, int(node.get("capacity", 100_000)), storage=node.get("storage", "memory"), sampler=sampler, seed=seed
        )
    except ValueError as e:
        raise BuildError(f"buffer: {e}") from e


def _build_program(pname: str, node: Mapping, buffer: Any, registry: Registry):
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
            step = _make(e)
            step.acting = bool(e.get("acting", False))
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
        source=_make(node["source"], buffer=buffer),
        stages=stages,
        optimize=optimize,
        loop=_make(node["loop"]),
        stage_order=node.get("stage_order"),
        stage_kinds={k: StageKind(**v) for k, v in (node.get("stage_kinds") or {}).items()},
        supports=tuple(node.get("supports", ())),
        trained=int(node.get("trained", 1)),
    )


def _build_schedule(node: Mapping, selectors: Mapping[str, Any]) -> list[Phase]:
    phases = []
    for i, p in enumerate(node.get("phases") or []):
        collect = learn = None
        if p.get("collect") is not None:
            c = dict(p["collect"])
            c.pop("selector", None)
            target = CollectTarget(**c.pop("target", {"episodes": 1}))
            collect = CollectSpec(
                selector=selectors.get(f"phase{i}"), target=target, tags=tuple(c.pop("tags", ())), **c
            )
        if p.get("learn") is not None:
            learn = LearnSpec(**p["learn"])
        phases.append(Phase(p["name"], p["until"], collect, learn))
    return phases
