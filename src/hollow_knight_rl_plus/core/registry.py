"""Component registry and plugin context (spec 09 §3).

Components are keyed by ``(group, name)``; a group is the slot's interface name in snake case
(``step``, ``module``, ``action_selector``, ...). Built-ins register through the same entry point as
plugins, and a later registration of the same ``(group, name)`` replaces the earlier one (logged).
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .keys import Key, NormKey, as_key

log = logging.getLogger(__name__)


@dataclass
class Entry:
    group: str
    name: str
    obj: Callable[..., Any]
    provides: tuple[NormKey, ...] = ()
    tags: tuple[str, ...] = ()
    source: str = "builtin"

    @property
    def path(self) -> str:
        return f"{self.obj.__module__}.{self.obj.__qualname__}"


class RegistryError(LookupError):
    pass


@dataclass
class Registry:
    entries: dict[tuple[str, str], Entry] = field(default_factory=dict)
    config_dirs: list[str] = field(default_factory=list)
    resolvers: dict[str, Callable[..., Any]] = field(default_factory=dict)

    def add(self, entry: Entry) -> None:
        key = (entry.group, entry.name)
        if key in self.entries and self.entries[key].obj is not entry.obj:
            log.info(
                "registry: %s/%s from %s replaces %s", entry.group, entry.name, entry.source, self.entries[key].source
            )
        self.entries[key] = entry

    def groups(self) -> list[str]:
        return sorted({g for g, _ in self.entries})

    def in_group(self, group: str) -> list[Entry]:
        return sorted((e for (g, _), e in self.entries.items() if g == group), key=lambda e: e.name)

    def resolve(self, target: str, group: str | None = None) -> Callable[..., Any]:
        """Resolve a ``_target_``: dotted import path, ``group/Name``, or a short name.

        A short name is looked up in ``group`` when given (the slot's group), else across all
        groups, where it must be unique (09 §3.3).
        """
        if "/" in target:
            g, name = target.split("/", 1)
            return self._get(g, name, target)
        if "." in target:
            return import_path(target)
        if group is not None:
            return self._get(group, target, target)
        hits = [e for (g, n), e in self.entries.items() if n == target]
        if len(hits) == 1:
            return hits[0].obj
        if not hits:
            raise RegistryError(f"unknown component {target!r}; use group/Name or a dotted import path")
        raise RegistryError(f"ambiguous component {target!r}: candidates {sorted(f'{e.group}/{e.name}' for e in hits)}")

    def _get(self, group: str, name: str, target: str) -> Callable[..., Any]:
        entry = self.entries.get((group, name))
        if entry is None:
            known = [e.name for e in self.in_group(group)]
            raise RegistryError(f"unknown {group} {target!r}; registered {group}s: {known}")
        return entry.obj

    def providers(self, key: Key) -> list[str]:
        """Registered components that declare they provide ``key`` (for error messages, 01 §5)."""
        k = as_key(key)
        return sorted(f"{e.group}/{e.name}" for e in self.entries.values() if k in e.provides)


def import_path(path: str) -> Callable[..., Any]:
    """``pkg.mod.Name`` or ``pkg.mod:Name`` → the object."""
    module, _, name = path.replace(":", ".").rpartition(".")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise RegistryError(f"cannot import {path!r}: {e}") from e


class PluginContext:
    """What a plugin's ``register(ctx)`` receives (09 §3)."""

    def __init__(self, registry: Registry, source: str) -> None:
        self.registry, self.source = registry, source

    def component(
        self,
        obj: Callable[..., Any],
        *,
        name: str | None = None,
        group: str,
        provides: Sequence[Key] = (),
        tags: Sequence[str] = (),
    ) -> None:
        self.registry.add(
            Entry(group, name or obj.__name__, obj, tuple(map(as_key, provides)), tuple(tags), self.source)
        )

    def config_dir(self, path: str) -> None:
        """A config search-path entry: ``pkg://my_plugin.conf`` or ``file://...``."""
        if path not in self.registry.config_dirs:
            self.registry.config_dirs.append(path)

    def resolver(self, name: str, fn: Callable[..., Any]) -> None:
        self.registry.resolvers[name] = fn
