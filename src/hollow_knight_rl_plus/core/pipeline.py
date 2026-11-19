"""Stage ordering (spec 09 §6) and the build-time key validator (spec 01 §5).

``plan_program`` walks a program's stages in order, starting from the data source's spec:
it orders the steps of each stage, checks every requirement, collects output specs with
inherited privilege, and derives the window margins that size the source's samples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from . import keys as K
from .keys import NormKey, is_under, key_str
from .learning import BUILTIN_STAGES, OPTIMIZE, ModelInfo, StageKind, Step, WindowLayout
from .specs import Binary, Composite


class PipelineError(ValueError):
    """A program that cannot be built. The message names the stage, step and key."""


# --- Ordering --------------------------------------------------------------------


@dataclass
class StepEntry:
    """A step plus its ordering metadata (the reserved ``_after_``/``_before_``/``_order_`` fields)."""

    step: Step
    after: tuple[str, ...] = ()
    before: tuple[str, ...] = ()
    order: int = 0


def _related(a: NormKey, b: NormKey) -> bool:
    return is_under(a, b) or is_under(b, a)


def _per_writer(key: NormKey) -> bool:
    """Leaves under namespaces meant for one writer each (09 §6)."""
    return key[0] in ("loss", "metric") or is_under(key, K.MASK_LOSS)


def order_stage(
    stage: str, entries: Mapping[str, Step | StepEntry | None], model: ModelInfo | None = None
) -> list[Step]:
    """Resolve the order of one stage: data roles, then explicit constraints, then ``_order_``/name.

    Names the steps and, when ``model`` is given, binds them to it first (``Step.bind``).
    """
    items = {n: (e if isinstance(e, StepEntry) else StepEntry(e)) for n, e in entries.items() if e is not None}
    for name, e in items.items():
        e.step.name = name
        if model is not None:
            e.step.bind(model)
    names = sorted(items)
    edges: dict[str, set[str]] = {n: set() for n in names}
    explicit: dict[str, set[str]] = {n: set() for n in names}

    for n, e in items.items():
        for other in e.after:
            if other not in items:
                raise PipelineError(f"{stage}.{n}: _after_ names unknown step {other!r}")
            explicit[other].add(n)
        for other in e.before:
            if other not in items:
                raise PipelineError(f"{stage}.{n}: _before_ names unknown step {other!r}")
            explicit[n].add(other)
    for a in names:
        edges[a] |= explicit[a]

    def roles(n: str) -> tuple[set[NormKey], set[NormKey]]:
        s = items[n].step
        reads = set(s.requires) | set(s.optional)
        writes = {k for k in s.provides if not _per_writer(k)}
        return reads, writes

    role = {n: roles(n) for n in names}
    for a in names:
        ra, wa = role[a]
        for b in names:
            if a == b:
                continue
            rb, wb = role[b]
            for ka in wa:
                a_creates = ka not in ra
                for kb in wb | rb:
                    if not _related(ka, kb):
                        continue
                    b_writes = kb in wb
                    b_modifies = b_writes and kb in rb
                    if a_creates and b_writes and not b_modifies:
                        raise PipelineError(f"{stage}: {a} and {b} both create {key_str(ka)}; one of them must read it")
                    if a_creates:
                        edges[a].add(b)  # creator before modifiers and readers
                    elif not b_writes:
                        edges[a].add(b)  # modifier before readers
                    elif b_modifies and a < b:
                        _check_modifier_order(stage, a, b, ka, items, explicit)

    order = _toposort(stage, names, edges, items)
    return [items[n].step for n in order]


def _reachable(src: str, dst: str, graph: Mapping[str, set[str]]) -> bool:
    stack, seen = [src], set()
    while stack:
        n = stack.pop()
        if n == dst:
            return True
        if n not in seen:
            seen.add(n)
            stack.extend(graph[n])
    return False


def _check_modifier_order(
    stage: str, a: str, b: str, key: NormKey, items: Mapping[str, StepEntry], explicit: Mapping[str, set[str]]
) -> None:
    if _reachable(a, b, explicit) or _reachable(b, a, explicit) or items[a].order != items[b].order:
        return
    raise PipelineError(
        f"{stage}: ambiguous order of modifiers of {key_str(key)}: {a} and {b}; "
        f"add _after_/_before_ (or different _order_) to one of them"
    )


def _toposort(stage: str, names: list[str], edges: Mapping[str, set[str]], items: Mapping[str, StepEntry]) -> list[str]:
    indeg = {n: 0 for n in names}
    for a in names:
        for b in edges[a]:
            indeg[b] += 1
    ready = sorted((n for n in names if indeg[n] == 0), key=lambda n: (items[n].order, n))
    out: list[str] = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for b in edges[n]:
            indeg[b] -= 1
            if indeg[b] == 0:
                ready.append(b)
        ready.sort(key=lambda m: (items[m].order, m))
    if len(out) != len(names):
        stuck = sorted(set(names) - set(out))
        raise PipelineError(f"{stage}: ordering cycle among {stuck}")
    return out


# --- Validation ------------------------------------------------------------------


Margins = tuple[int, int]


@dataclass
class ProgramPlan:
    """The validated, ordered pipeline of one program."""

    stage_order: tuple[str, ...]
    stages: dict[str, list[Step]]  # ordered steps per stage (no entry for ``optimize``)
    kinds: dict[str, StageKind]
    spec_at: dict[str, Composite]  # available spec at the start of each stage
    final_spec: Composite
    layout: WindowLayout
    margins: dict[NormKey, Margins] = field(default_factory=dict)
    privileged_reads: dict[str, list[NormKey]] = field(default_factory=dict)  # "stage.step" -> privileged inputs

    def steps(self) -> list[tuple[str, Step]]:
        return [(stage, s) for stage in self.stage_order for s in self.stages.get(stage, [])]


def _add(a: Margins, b: Margins) -> Margins:
    return a[0] + b[0], a[1] + b[1]


def _max(a: Margins, b: Margins) -> Margins:
    return max(a[0], b[0]), max(a[1], b[1])


def _matching_leaves(spec: Composite, key: NormKey) -> list[NormKey]:
    sub = spec.get(key)
    if sub is None:
        return []
    if isinstance(sub, Composite):
        return [(*key, *k) for k, _ in sub.leaves()]
    return [key]


def plan_program(
    source_spec: Composite,
    stages: Mapping[str, Mapping[str, Step | StepEntry | None]],
    model: ModelInfo,
    *,
    trained: int = 1,
    stage_order: Sequence[str] | None = None,
    stage_kinds: Mapping[str, StageKind] | None = None,
    program: str = "main",
    providers: Callable[[NormKey], list[str]] | None = None,
) -> ProgramPlan:
    """``providers`` (e.g. ``Registry.providers``) lets missing-key errors name registered components
    that could provide the key (01 §5)."""
    order = tuple(stage_order or ("prepare", "forward", "targets", "losses", OPTIMIZE, "after"))
    kinds = {**BUILTIN_STAGES, **(stage_kinds or {})}
    for st in order:
        if st != OPTIMIZE and st not in kinds:
            raise PipelineError(f"{program}: stage {st!r} is neither built in nor declared in stage_kinds")
    for st in stages:
        if st not in order:
            raise PipelineError(f"{program}: stage {st!r} has steps but is not in stage_order {list(order)}")

    ordered = {st: order_stage(f"{program}.{st}", stages.get(st, {}), model) for st in order if st != OPTIMIZE}
    all_steps = [(st, s) for st in order if st != OPTIMIZE for s in ordered[st]]

    available = source_spec
    margins: dict[NormKey, Margins] = {k: (0, 0) for k, _ in source_spec.leaves()}
    spec_at: dict[str, Composite] = {}
    program_margin: Margins = (0, 0)
    privileged_reads: dict[str, list[NormKey]] = {}
    # behaviour consistency (05 §7.1): key -> the non-acting step that changed the observation it derives from
    altered: dict[NormKey, str] = {}

    for st in order:
        spec_at[st] = available
        if st == OPTIMIZE:
            if not any(True for _ in available.select(K.LOSS, strict=False).leaves()):
                raise PipelineError(f"{program}.optimize: no loss/* key is produced before the optimize rule")
            continue
        kind = kinds[st]
        for step in ordered[st]:
            where = f"{program}.{st}.{step.name} ({type(step).__name__})"
            # requirements: presence and constraints first, so reach_of() may rely on them
            matched: dict[NormKey, list[NormKey]] = {}
            for key, constraint in step.requires.items():
                leaves = _matching_leaves(available, key)
                if not leaves:
                    in_program = [f"{s2}.{x.name}" for s2, x in all_steps if any(_related(key, p) for p in x.provides)]
                    hint = f" Steps in this program that provide it: {in_program}." if in_program else ""
                    known = providers(key) if providers is not None else []
                    if known:
                        hint += f" Providers known in registry: {', '.join(known)}."
                    raise PipelineError(f"{where} requires {key_str(key)}; nothing before it provides it.{hint}")
                if constraint is not None:
                    res = available[key].compatible(constraint)
                    if not res:
                        raise PipelineError(
                            f"{where}: {key_str(key)} does not satisfy the requirement: " + "; ".join(res.reasons)
                        )
                matched[key] = leaves
            for key, constraint in step.optional.items():
                leaves = _matching_leaves(available, key)
                if not leaves:
                    continue  # absent optional input: the step works without it
                if constraint is not None and not (res := available[key].compatible(constraint)):
                    raise PipelineError(
                        f"{where}: optional {key_str(key)} is present but does not satisfy the requirement: "
                        + "; ".join(res.reasons)
                    )
                matched[key] = leaves
            in_margin: Margins = (0, 0)
            privileged = False
            for key, leaves in matched.items():
                try:
                    r = step.reach_of(key, available)
                except (ValueError, KeyError, TypeError) as e:
                    raise PipelineError(f"{where}: {e}") from e
                for leaf in leaves:
                    in_margin = _max(in_margin, _add(margins.get(leaf, (0, 0)), r))
                    if available[leaf].meta.privileged:
                        privileged = True
                        privileged_reads.setdefault(f"{st}.{step.name}", []).append(leaf)
            if kind.losses:
                program_margin = _max(program_margin, in_margin)
            read_leaves = [leaf for leaves in matched.values() for leaf in leaves]
            tainted = {leaf: altered[leaf] for leaf in read_leaves if leaf in altered}
            if tainted and any(is_under(k, K.BEHAVIOR) for k in read_leaves):
                by = sorted(set(tainted.values()))
                raise PipelineError(
                    f"{where} compares against what the actor computed (behavior/*), but reads "
                    f"{sorted(key_str(k) for k in tainted)}, which {by} changed after acting (05 §7.1): the actor "
                    "never saw that representation. Apply the change at acting time too, or write it to a separate "
                    "key that only other losses read"
                )
            # outputs
            try:
                out = step.describe(available, model)
            except PipelineError:
                raise
            except (ValueError, KeyError, TypeError, RuntimeError) as e:  # RuntimeError: a module cannot run
                raise PipelineError(f"{where}: {e}") from e
            for k, leaf in out.leaves():
                if not any(is_under(k, p) for p in step.provides):
                    raise PipelineError(f"{where}: describe() returned {key_str(k)}, which is not in provides")
                if k[0] == "loss" and not kind.losses:
                    raise PipelineError(f"{where} writes {key_str(k)} in stage {st!r}, which may not write losses")
                boundary = k in K.EPISODE_BOUNDARY
                priv = False if boundary else (leaf.meta.privileged or privileged)
                available = available.set(k, leaf.with_meta(privileged=priv))
                margins[k] = in_margin
                in_place = k in read_leaves
                if in_place and is_under(k, K.OBS) and not step.acting:
                    altered[k] = where
                elif tainted:
                    altered[k] = min(tainted.values())
                else:
                    altered.pop(k, None)
            for p in step.provides:
                if not _matching_leaves(out, p):
                    raise PipelineError(f"{where}: provides {key_str(p)} but describe() returned no spec for it")

    layout = WindowLayout(past=program_margin[0], trained=trained, future=program_margin[1])
    return ProgramPlan(
        stage_order=order,
        stages=ordered,
        kinds={st: kinds[st] for st in order if st != OPTIMIZE},
        spec_at=spec_at,
        final_spec=available,
        layout=layout,
        margins=margins,
        privileged_reads=privileged_reads,
    )


@dataclass
class ActingPlan:
    """The validated acting path (04 §4.1): ordered acting steps, history length, input specs."""

    steps: list[Step]
    history: int  # W = past + 1
    spec: Composite  # specs after the acting steps; acting modules read from it
    module_inputs: list[NormKey]
    selector_inputs: list[NormKey]  # record keys the selector reads (required and present optional ones)
    record_inputs: list[NormKey]  # what the actor's history keeps: keys read from records, in plan order
    step_outputs: list[NormKey]  # keys the acting steps create (computed each decision, not kept in records)


def plan_acting(
    record_spec: Composite,
    steps: Mapping[str, Step | StepEntry | None],
    model: ModelInfo,
    modules: Sequence[str],
    selector_requires: Sequence[NormKey] = (),
    selector_optional: Sequence[NormKey] = (),
    *,
    allow_privileged: bool = False,
) -> ActingPlan:
    """Validate the acting path: acting steps → acting modules → selector (01 §5 step 6).

    Acting steps may not read the future, and nothing on the path may read a privileged key,
    directly or through a derived key, unless ``allow_privileged`` (oracle baselines, debugging).
    """
    source = record_spec.set(K.MASK_OBSERVED, Binary())
    plan = plan_program(source, {"prepare": steps}, model, stage_order=("prepare",), program="actor")
    for step in plan.stages["prepare"]:
        reads = [*step.requires, *(k for k in step.optional if _matching_leaves(plan.final_spec, k))]
        ahead = [key_str(k) for k in reads if step.reach_of(k, plan.final_spec)[1] > 0]
        if ahead:
            raise PipelineError(
                f"actor.{step.name} ({type(step).__name__}) reads {ahead} ahead of the current record; "
                "acting steps must have lookahead 0"
            )
    inputs, outputs = model.io(modules)
    margin: Margins = (0, 0)
    for key in inputs:
        leaves = _matching_leaves(plan.final_spec, key)
        if not leaves:
            raise PipelineError(f"actor: acting modules {list(modules)} need {key_str(key)}; nothing provides it")
        for leaf in leaves:
            margin = _max(margin, plan.margins.get(leaf, (0, 0)))
    for key in (*selector_requires, *selector_optional):  # a selector may read what acting steps derive
        for leaf in _matching_leaves(plan.final_spec, key):
            margin = _max(margin, plan.margins.get(leaf, (0, 0)))
    if margin[1] > 0:
        raise PipelineError(f"actor: acting steps read {margin[1]} records ahead; acting steps must have lookahead 0")
    try:
        modules_spec = model.describe(modules, plan.final_spec)
    except (ValueError, KeyError, TypeError, RuntimeError) as e:
        raise PipelineError(f"actor: acting modules {list(modules)} cannot run on the acting inputs: {e}") from e
    present_optional = [k for k in selector_optional if _matching_leaves(plan.final_spec, k)]
    selector_keys = [*selector_requires, *present_optional]
    if not allow_privileged:
        bad = {where: [key_str(k) for k in ks] for where, ks in plan.privileged_reads.items()}
        after = plan.final_spec.merge(modules_spec) if not modules_spec.is_empty() else plan.final_spec
        for key in [*inputs, *selector_keys]:
            for leaf in _matching_leaves(after, key):
                if after[leaf].meta.privileged:
                    bad.setdefault("modules/selector", []).append(key_str(leaf))
        if bad:
            raise PipelineError(
                f"actor: the acting path reads privileged keys {bad}; set allow_privileged to permit "
                "(oracle baselines, debugging)"
            )
    missing = [key_str(k) for k in selector_requires if k not in outputs and not _matching_leaves(plan.final_spec, k)]
    if missing:
        raise PipelineError(f"actor: the selector needs {missing}; neither acting modules nor the record provide it")
    selector_inputs = [k for k in selector_keys if _matching_leaves(plan.final_spec, k)]
    return ActingPlan(
        steps=plan.stages["prepare"],
        history=margin[0] + 1,
        spec=plan.final_spec,
        module_inputs=list(inputs),
        selector_inputs=selector_inputs,
        record_inputs=_record_inputs(source, plan.stages["prepare"], [*inputs, *selector_inputs]),
        step_outputs=list(dict.fromkeys(k for s in plan.stages["prepare"] for k in s.provides)),
    )


def _record_inputs(source: Composite, steps: Sequence[Step], later: Sequence[NormKey]) -> list[NormKey]:
    """The keys the acting path reads from records: walking the steps in order, every read (required, or optional
    and in the record) that no earlier step created; then the modules' and selector's inputs likewise."""
    made: set[NormKey] = set()
    out: list[NormKey] = [K.IS_INIT]

    def take(key: NormKey) -> None:
        if not any(is_under(key, m) for m in made) and key not in out:
            out.append(key)

    for step in steps:
        for key in step.requires:
            take(key)
        for key in step.optional:
            if _matching_leaves(source, key):
                take(key)
        made |= set(step.provides)
    for key in later:
        take(key)
    return out
