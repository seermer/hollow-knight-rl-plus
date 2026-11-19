"""Trick patches (spec 09 §5): globbed config edits with per-match conditions, applied in two passes.

Configs are plain containers here (dicts and lists, as from ``OmegaConf.to_container``). A path is a
dotted string; ``*`` matches one level, ``**`` any number of levels.
"""

from __future__ import annotations

import copy
import fnmatch
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .keys import as_key

#: Paths whose patches define schemas; applied in pass 1 with config-only conditions (07 §2). Selectors are
#: schema-defining because the ``behavior/*`` keys they declare are part of the run's record spec.
SCHEMA_PATHS = (
    "env",
    "env.**",
    "algo.programs.*.source",
    "algo.programs.*.source.**",
    "actor.selector",
    "actor.selector.**",
    "schedule.phases.*.collect.selector",
    "schedule.phases.*.collect.selector.**",
)

CONFIG_CONDITIONS = frozenset({"program_supports", "slot_present", "tag", "trick_enabled"})
KEY_CONDITIONS = frozenset({"source_has_key", "env_has_key"})


class PatchError(ValueError):
    pass


@dataclass
class AppliedPatch:
    trick: str
    index: int
    op: str
    path: str


@dataclass
class PatchContext:
    """What ``when`` conditions may ask. Key conditions are available only in pass 2."""

    tricks: Sequence[str]
    tags: Sequence[str] = ()
    env_spec: Any = None  # Composite
    source_specs: Mapping[str, Any] = field(default_factory=dict)  # program -> Composite


def _split(path: str) -> list[str]:
    return [p for p in path.split(".") if p]


def _match(pattern: list[str], parts: list[str]) -> bool:
    if not pattern:
        return not parts
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(_match(rest, parts[i:]) for i in range(len(parts) + 1))
    return bool(parts) and fnmatch.fnmatchcase(parts[0], head) and _match(rest, parts[1:])


def iter_paths(node: Any, prefix: list[str] | None = None):
    """Every path in the config; list items are addressed by index (``schedule.phases.0``)."""
    prefix = prefix or []
    yield prefix
    if isinstance(node, dict):
        for k, v in node.items():
            yield from iter_paths(v, [*prefix, str(k)])
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from iter_paths(v, [*prefix, str(i)])


def _child(node: Any, part: str, path: Sequence[str]) -> Any:
    if isinstance(node, dict) and part in node:
        return node[part]
    if isinstance(node, list) and part.isdigit() and int(part) < len(node):
        return node[int(part)]
    raise KeyError(".".join(path))


def get_path(cfg: Any, parts: Sequence[str]) -> Any:
    node = cfg
    for p in parts:
        node = _child(node, p, parts)
    return node


def has_path(cfg: Any, parts: Sequence[str]) -> bool:
    try:
        get_path(cfg, parts)
    except KeyError:
        return False
    return True


def matches(cfg: Any, at: str) -> list[list[str]]:
    pattern = _split(at)
    if not any(ch in at for ch in "*?["):
        return [pattern]  # a literal path; set and merge may create it
    return [p for p in iter_paths(cfg) if _match(pattern, p)]


def schema_subtrees(cfg: Any) -> dict[str, Any]:
    """Copies of every schema-defining subtree, keyed by path. The builder compares them after pass 2:
    a pass-2 patch (a parent-path patch or an ``fn`` trick) that changes one is a build error (07 §2)."""
    out: dict[str, Any] = {}
    for parts in iter_paths(cfg):
        if parts and is_schema_path(parts) and not is_schema_path(parts[:-1]):
            out[".".join(parts)] = copy.deepcopy(get_path(cfg, parts))
    return out


def is_schema_path(parts: Sequence[str]) -> bool:
    return any(_match(_split(s), list(parts)) for s in SCHEMA_PATHS)


def _program_of(parts: Sequence[str]) -> str | None:
    if len(parts) >= 3 and parts[0] == "algo" and parts[1] == "programs":
        return parts[2]
    return None


def _merge(base: Any, update: Any) -> Any:
    if isinstance(base, dict) and isinstance(update, dict):
        out = dict(base)
        for k, v in update.items():
            out[k] = _merge(out.get(k), v) if k in out else copy.deepcopy(v)
        return out
    return copy.deepcopy(update)


def _set(cfg: dict, parts: Sequence[str], value: Any) -> None:
    node: Any = cfg
    for p in parts[:-1]:
        if isinstance(node, list):
            node = _child(node, p, parts)  # list items must exist
        else:
            node = node.setdefault(p, {})
        if not isinstance(node, (dict, list)):
            raise PatchError(f"cannot set {'.'.join(parts)}: {p!r} is not a mapping or list")
    last = parts[-1]
    if isinstance(node, list):
        if not last.isdigit() or int(last) >= len(node):
            raise PatchError(f"cannot set {'.'.join(parts)}: no list item {last!r}")
        node[int(last)] = value
    else:
        node[last] = value


def _evaluate(when: Mapping[str, Any], parts: Sequence[str], cfg: dict, ctx: PatchContext, pass_no: int) -> bool:
    program = _program_of(parts)
    for name, value in when.items():
        if name in KEY_CONDITIONS and pass_no == 1:
            raise PatchError(f"condition {name!r} is not available for schema-defining paths ({'.'.join(parts)})")
        if name == "source_has_key":
            spec = ctx.source_specs.get(program) if program else None
            if spec is None or as_key(value) not in spec:
                return False
        elif name == "env_has_key":
            if ctx.env_spec is None or as_key(value) not in ctx.env_spec:
                return False
        elif name == "program_supports":
            supports = (
                (cfg.get("algo", {}).get("programs", {}).get(program, {}) or {}).get("supports", []) if program else []
            )
            if value not in (supports or []):
                return False
        elif name == "slot_present":
            if not has_path(cfg, _split(value)):
                return False
        elif name == "tag":
            if value not in ctx.tags:
                return False
        elif name == "trick_enabled":
            if value not in ctx.tricks:
                return False
        else:
            raise PatchError(f"unknown condition {name!r}")
    return True


_PROGRAM_REF = re.compile(r"^\$\{(algo\.programs\.[^}]+)\}$")


def expand_program_copies(cfg: dict) -> None:
    """Write out every value under ``algo.programs`` that is only a reference to another part of
    ``algo.programs`` (``stages: ${algo.programs.main.stages}``), so tricks see a copied program's steps like any
    other's. Other interpolations are left for resolution."""
    programs = cfg.get("algo", {}).get("programs")
    if not isinstance(programs, dict):
        return
    for _ in range(16):  # a copy of a copy resolves in a few rounds
        changed = False
        for parts in list(iter_paths(programs, ["algo", "programs"])):
            if not has_path(cfg, parts):
                continue
            value = get_path(cfg, parts)
            m = _PROGRAM_REF.match(value) if isinstance(value, str) else None
            if m is not None:
                _set(cfg, parts, copy.deepcopy(get_path(cfg, _split(m.group(1)))))
                changed = True
        if not changed:
            return
    raise PatchError("algo.programs: references between programs do not resolve (a cycle?)")


def check_applied(tricks: Mapping[str, Mapping[str, Any]], applied: Sequence[AppliedPatch]) -> list[str]:
    """After both passes: an enabled trick that changed nothing is an error (a typo, the wrong algorithm, or no
    program it suits). Returns one warning per patch that matched nothing, which may be intended (a trick whose
    patches cover several kinds of program)."""
    done = {(a.trick, a.index) for a in applied}
    warnings = []
    for name, trick in tricks.items():
        patches = trick.get("patches", []) or []
        if not any(a.trick == name for a in applied):
            raise PatchError(
                f"trick {name!r} changed nothing: no patch matched a path whose conditions hold "
                "(see `hkrl check`; the trick may not suit this algorithm)"
            )
        for i, patch in enumerate(patches):
            if (name, i) not in done:
                warnings.append(f"trick {name!r} patch {i} (at {patch.get('at')!r}) matched nothing")
    return warnings


def apply_tricks(
    cfg: dict,
    tricks: Mapping[str, Mapping[str, Any]],
    ctx: PatchContext,
    pass_no: int,
    fn_resolver: Callable[[str], Callable[..., Any]] | None = None,
) -> list[AppliedPatch]:
    """Apply every trick's patches whose target is (pass 1) or is not (pass 2) a schema-defining path.

    Mutates ``cfg``; returns the applied patches in order.
    """
    names = list(tricks)
    if pass_no == 1:
        for name, trick in tricks.items():
            if not isinstance(trick, dict) or ("patches" not in trick and "fn" not in trick):
                raise PatchError(f"trick {name!r} has no patches; does its file start with '# @package trick.{name}'?")
            for req in trick.get("requires", []) or []:
                if req not in names:
                    raise PatchError(f"trick {name!r} requires trick {req!r}, which is not enabled")
            for other in trick.get("conflicts", []) or []:
                if other in names:
                    raise PatchError(f"tricks {name!r} and {other!r} conflict")
    applied: list[AppliedPatch] = []
    for name, trick in tricks.items():
        for i, patch in enumerate(trick.get("patches", []) or []):
            ops = [op for op in ("set", "merge", "delete") if op in patch]
            if len(ops) != 1 or "at" not in patch:
                raise PatchError(f"trick {name!r} patch {i}: needs 'at' and exactly one of set/merge/delete")
            op = ops[0]
            for parts in matches(cfg, patch["at"]):
                if parts[:1] == ["run"]:
                    raise PatchError(f"trick {name!r}: run.* is read before patches apply and cannot be patched")
                if is_schema_path(parts) != (pass_no == 1):
                    continue  # belongs to the other pass
                if not _evaluate(patch.get("when", {}) or {}, parts, cfg, ctx, pass_no):
                    continue
                if op == "delete":
                    parent = get_path(cfg, parts[:-1]) if parts and has_path(cfg, parts[:-1]) else None
                    if isinstance(parent, dict):
                        parent.pop(parts[-1], None)
                    elif isinstance(parent, list) and parts[-1].isdigit() and int(parts[-1]) < len(parent):
                        parent.pop(int(parts[-1]))
                elif op == "set":
                    _set(cfg, parts, copy.deepcopy(patch["set"]))
                else:
                    current = get_path(cfg, parts) if has_path(cfg, parts) else {}
                    _set(cfg, parts, _merge(current, patch["merge"]))
                applied.append(AppliedPatch(name, i, op, ".".join(parts)))
        if pass_no == 2 and trick.get("fn"):
            if fn_resolver is None:
                raise PatchError(f"trick {name!r} has fn but no resolver was given")
            fn_resolver(trick["fn"])(cfg, ctx)
            applied.append(AppliedPatch(name, -1, "fn", trick["fn"]))
    return applied
