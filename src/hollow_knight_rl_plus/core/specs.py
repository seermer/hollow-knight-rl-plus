"""The framework's spec classes (spec 01 §2).

Every producer declares what it writes with these classes. Metadata (``Meta``) is
part of every spec, so provenance and privilege travel with the key they describe.

Conventions:

- ``shape`` excludes batch dims. In a *required* spec (a constraint passed to
  ``compatible``) a dimension of ``-1`` matches any size; such specs cannot be
  sampled.
- ``a.compatible(b)`` asks "does provided spec ``a`` satisfy required spec ``b``?".
  Metadata is not part of compatibility; privilege is checked by the validator.
- Specs are immutable. ``Composite.set`` / ``merge`` / ``with_meta`` return new specs.
- ``to_dict`` / ``from_dict`` round-trip through plain JSON-able data. Subclasses
  register themselves for ``from_dict`` by class name, so plugin specs persist too.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, ClassVar

import torch
from tensordict import TensorDict
from torch import Tensor

from .keys import Key, NormKey, as_key, key_str

__all__ = [
    "Binary",
    "Bounded",
    "Categorical",
    "CompatResult",
    "Composite",
    "Conditional",
    "Leaf",
    "Meta",
    "MultiCategorical",
    "Spec",
    "Unbounded",
]


# --- Metadata --------------------------------------------------------------------


@dataclass(frozen=True)
class Meta:
    provenance: str = "framework"  # open set: mod, pixel, clock, input, derived, agent, framework, ...
    privileged: bool = False
    unit: str = ""
    description: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))

    def to_dict(self) -> dict:
        d: dict[str, Any] = {}
        default = _DEFAULT_META
        for name in ("provenance", "privileged", "unit", "description"):
            if getattr(self, name) != getattr(default, name):
                d[name] = getattr(self, name)
        if self.extra:
            d["extra"] = dict(self.extra)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> Meta:
        return cls(**dict(d or {}))


_DEFAULT_META = Meta()


@dataclass(frozen=True)
class CompatResult:
    ok: bool
    reasons: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok

    @staticmethod
    def of(reasons: list[str]) -> CompatResult:
        return CompatResult(not reasons, tuple(reasons))


# --- Helpers ---------------------------------------------------------------------

_SCALAR = torch.Size()  # immutable, safe as a dataclass default


def _size(shape: Any) -> torch.Size:
    if isinstance(shape, int):
        shape = (shape,)
    return torch.Size(shape)


def _dtype_str(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype(d: str | torch.dtype) -> torch.dtype:
    if isinstance(d, torch.dtype):
        return d
    out = getattr(torch, d.removeprefix("torch."), None)
    if not isinstance(out, torch.dtype):
        raise ValueError(f"unknown dtype {d!r}")  # noqa: TRY004 - a bad name, not a bad type
    return out


def _shape_matches(provided: tuple[int, ...], required: tuple[int, ...]) -> bool:
    return len(provided) == len(required) and all(r in (-1, p) for p, r in zip(provided, required))


def _batch(batch: Any) -> torch.Size:
    return torch.Size() if batch is None else _size(batch)


# --- Base classes ----------------------------------------------------------------


class Spec:
    """Base of leaves and composites. See module docstring for conventions."""

    _registry: ClassVar[dict[str, type[Spec]]] = {}
    meta: Meta
    shape: tuple[int, ...]  # a torch.Size at runtime

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        if not cls.__name__.startswith("_") and cls.__name__ != "Leaf":
            Spec._registry[cls.__name__] = cls

    # interface
    def zero(self, batch: Any = None, device: Any = None) -> Tensor | TensorDict:
        raise NotImplementedError

    def rand(
        self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None
    ) -> Tensor | TensorDict:
        raise NotImplementedError

    def contains(self, value: Any) -> bool:
        raise NotImplementedError

    def compatible(self, required: Spec) -> CompatResult:
        raise NotImplementedError

    def with_meta(self, **changes: Any) -> Spec:
        raise NotImplementedError

    def _fields_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def _from_fields(cls, d: dict) -> Spec:
        raise NotImplementedError

    # serialisation
    def to_dict(self) -> dict:
        d = {"type": type(self).__name__, **self._fields_dict()}
        meta = self.meta.to_dict()
        if meta:
            d["meta"] = meta
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Spec:
        d = dict(d)
        name = d.pop("type")
        try:
            sub = Spec._registry[name]
        except KeyError:
            raise ValueError(f"unknown spec type {name!r}; known: {sorted(Spec._registry)}") from None
        if cls is not Spec and not issubclass(sub, cls):
            raise TypeError(f"{name} is not a {cls.__name__}")
        d["meta"] = Meta.from_dict(d.get("meta"))
        return sub._from_fields(d)

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.to_dict() == other.to_dict()  # type: ignore[attr-defined]

    __hash__ = None  # type: ignore[assignment]


class Leaf(Spec):
    """A spec for one tensor."""

    dtype: torch.dtype

    def with_meta(self, **changes: Any) -> Leaf:
        return replace(self, meta=replace(self.meta, **changes))  # type: ignore[type-var]

    def _check_sampleable(self) -> None:
        if any(s < 0 for s in self.shape):
            raise ValueError(f"{self!r} has wildcard dims and is a constraint only; it cannot be sampled")

    def zero(self, batch: Any = None, device: Any = None) -> Tensor:
        self._check_sampleable()
        return torch.zeros(_batch(batch) + self.shape, dtype=self.dtype, device=device)

    def contains(self, value: Any) -> bool:
        if not isinstance(value, Tensor) or value.dtype != self.dtype or value.ndim < len(self.shape):
            return False
        if self.shape and tuple(value.shape[-len(self.shape) :]) != tuple(self.shape):
            return False
        return self._in_domain(value)

    def _in_domain(self, value: Tensor) -> bool:
        return True

    def compatible(self, required: Spec) -> CompatResult:
        if not isinstance(required, Leaf):
            return CompatResult.of([f"expected a {type(required).__name__}, got a tensor ({type(self).__name__})"])
        reasons: list[str] = []
        if not _shape_matches(self.shape, required.shape):
            reasons.append(f"shape {tuple(self.shape)} does not match required {tuple(required.shape)}")
        if self.dtype != required.dtype:
            reasons.append(f"dtype {_dtype_str(self.dtype)} does not match required {_dtype_str(required.dtype)}")
        if type(required) is not Unbounded and type(self) is not type(required):
            reasons.append(f"{type(self).__name__} cannot satisfy a required {type(required).__name__}")
        elif type(required) is not Unbounded:
            reasons.extend(self._domain_reasons(required))
        return CompatResult.of(reasons)

    def _domain_reasons(self, required: Leaf) -> list[str]:
        """Called with ``required`` of the same class; empty if self's domain is inside it."""
        return []

    def _base_fields(self) -> dict:
        return {"shape": list(self.shape), "dtype": _dtype_str(self.dtype)}

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v}" for k, v in self._fields_dict().items())
        return f"{type(self).__name__}({fields})"


# --- Leaves ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False, repr=False)
class Unbounded(Leaf):
    shape: tuple[int, ...] = _SCALAR
    dtype: torch.dtype = torch.float32
    meta: Meta = _DEFAULT_META

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _size(self.shape))
        object.__setattr__(self, "dtype", _dtype(self.dtype))

    def rand(self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None) -> Tensor:
        self._check_sampleable()
        if mask is not None:
            raise ValueError("Unbounded.rand does not take a mask")
        size = _batch(batch) + self.shape
        if self.dtype.is_floating_point:
            return torch.randn(size, generator=generator).to(self.dtype)
        if self.dtype == torch.bool:
            return torch.randint(0, 2, size, generator=generator).bool()
        info = torch.iinfo(self.dtype)
        lo, hi = max(info.min, -(2**15)), min(info.max, 2**15)
        return torch.randint(lo, hi, size, generator=generator, dtype=torch.int64).to(self.dtype)

    def _fields_dict(self) -> dict:
        return self._base_fields()

    @classmethod
    def _from_fields(cls, d: dict) -> Unbounded:
        return cls(**d)


@dataclass(frozen=True, eq=False, repr=False)
class Bounded(Leaf):
    """Box ``[low, high]``; ``low``/``high`` are scalars or tensors broadcastable to ``shape``."""

    shape: tuple[int, ...]
    low: Tensor | float
    high: Tensor | float
    dtype: torch.dtype = torch.float32
    meta: Meta = _DEFAULT_META

    def __post_init__(self) -> None:
        shape = _size(self.shape)
        dtype = _dtype(self.dtype)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", dtype)
        low = torch.as_tensor(self.low, dtype=torch.float64)
        high = torch.as_tensor(self.high, dtype=torch.float64)
        if not all(s >= 0 for s in shape):
            raise ValueError("Bounded does not support wildcard dims; require Unbounded instead")
        low, high = low.expand(shape).clone(), high.expand(shape).clone()
        if (low > high).any():
            raise ValueError(f"Bounded: low > high in {low} / {high}")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def rand(self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None) -> Tensor:
        if mask is not None:
            raise ValueError("Bounded.rand does not take a mask")
        size = _batch(batch) + self.shape
        low, high = self.bounds()
        if self.dtype.is_floating_point:
            u = torch.rand(size, generator=generator, dtype=torch.float64)
            return (low + u * (high - low)).to(self.dtype)
        u = torch.rand(size, generator=generator, dtype=torch.float64)
        return (low.ceil() + (u * (high.floor() - low.ceil() + 1)).floor()).clamp(max=high).to(self.dtype)

    def bounds(self) -> tuple[Tensor, Tensor]:
        """``(low, high)`` as float64 tensors of ``shape``."""
        return torch.as_tensor(self.low), torch.as_tensor(self.high)

    def _in_domain(self, value: Tensor) -> bool:
        low, high = self.bounds()
        v = value.to(torch.float64)
        return bool(((v >= low) & (v <= high)).all())

    def _domain_reasons(self, required: Leaf) -> list[str]:
        assert isinstance(required, Bounded)
        (low, high), (rlow, rhigh) = self.bounds(), required.bounds()
        if (low < rlow).any() or (high > rhigh).any():
            return ["bounds are not inside the required bounds"]
        return []

    def _fields_dict(self) -> dict:
        low, high = self.bounds()
        return {**self._base_fields(), "low": low.tolist(), "high": high.tolist()}

    @classmethod
    def _from_fields(cls, d: dict) -> Bounded:
        return cls(**d)


@dataclass(frozen=True, eq=False, repr=False)
class Categorical(Leaf):
    """Integer in ``[0, n)``. ``mask_key`` names the record key holding legal actions, if any."""

    n: int
    shape: tuple[int, ...] = _SCALAR
    dtype: torch.dtype = torch.int64
    mask_key: NormKey | None = None
    meta: Meta = _DEFAULT_META

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("Categorical needs n >= 1")
        object.__setattr__(self, "shape", _size(self.shape))
        object.__setattr__(self, "dtype", _dtype(self.dtype))
        if self.mask_key is not None:
            object.__setattr__(self, "mask_key", as_key(self.mask_key))

    def rand(self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None) -> Tensor:
        """Uniform over ``[0, n)``, or over the legal entries of ``mask`` (bool, ``[..., n]``)."""
        self._check_sampleable()
        size = _batch(batch) + self.shape
        if mask is None:
            return torch.randint(0, self.n, size, generator=generator).to(self.dtype)
        mask = mask.expand(*size, self.n)
        if not mask.any(-1).all():
            raise ValueError("Categorical.rand: a mask row has no legal action")
        probs = mask.to(torch.float64).reshape(-1, self.n)
        out = torch.multinomial(probs, 1, generator=generator).reshape(size)
        return out.to(self.dtype)

    def _in_domain(self, value: Tensor) -> bool:
        return bool(((value >= 0) & (value < self.n)).all())

    def _domain_reasons(self, required: Leaf) -> list[str]:
        assert isinstance(required, Categorical)
        return [] if self.n == required.n else [f"n={self.n} does not match required n={required.n}"]

    def _fields_dict(self) -> dict:
        d = {"n": self.n, **self._base_fields()}
        if self.mask_key is not None:
            d["mask_key"] = key_str(self.mask_key)
        return d

    @classmethod
    def _from_fields(cls, d: dict) -> Categorical:
        return cls(**d)


@dataclass(frozen=True, eq=False, repr=False)
class MultiCategorical(Leaf):
    """Factored discrete: entry ``i`` is an integer in ``[0, nvec[i])``; ``shape = (len(nvec),)``."""

    nvec: tuple[int, ...]
    dtype: torch.dtype = torch.int64
    meta: Meta = _DEFAULT_META
    shape: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        nvec = tuple(int(n) for n in self.nvec)
        if not nvec or min(nvec) < 1:
            raise ValueError("MultiCategorical needs a non-empty nvec with entries >= 1")
        object.__setattr__(self, "nvec", nvec)
        object.__setattr__(self, "shape", torch.Size([len(nvec)]))
        object.__setattr__(self, "dtype", _dtype(self.dtype))

    def rand(self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None) -> Tensor:
        if mask is not None:
            raise NotImplementedError("MultiCategorical.rand does not support masks yet")
        size = _batch(batch)
        cols = [torch.randint(0, n, size, generator=generator) for n in self.nvec]
        return torch.stack(cols, -1).to(self.dtype)

    def _in_domain(self, value: Tensor) -> bool:
        nvec = torch.tensor(self.nvec, device=value.device)
        return bool(((value >= 0) & (value < nvec)).all())

    def _domain_reasons(self, required: Leaf) -> list[str]:
        assert isinstance(required, MultiCategorical)
        return [] if self.nvec == required.nvec else [f"nvec={list(self.nvec)} does not match {list(required.nvec)}"]

    def _fields_dict(self) -> dict:
        return {"nvec": list(self.nvec), "dtype": _dtype_str(self.dtype)}

    @classmethod
    def _from_fields(cls, d: dict) -> MultiCategorical:
        return cls(**d)


@dataclass(frozen=True, eq=False, repr=False)
class Binary(Leaf):
    """Boolean flags and events."""

    shape: tuple[int, ...] = _SCALAR
    meta: Meta = _DEFAULT_META
    dtype: torch.dtype = field(init=False, default=torch.bool)

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _size(self.shape))

    def rand(self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None) -> Tensor:
        self._check_sampleable()
        if mask is not None:
            raise ValueError("Binary.rand does not take a mask")
        return torch.randint(0, 2, _batch(batch) + self.shape, generator=generator).bool()

    def _fields_dict(self) -> dict:
        return {"shape": list(self.shape)}

    @classmethod
    def _from_fields(cls, d: dict) -> Binary:
        return cls(**d)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class Conditional(Leaf):
    """A field that exists only for some values of a sibling field (01 §2), e.g. the duration that belongs to the
    chosen type of a hybrid action. ``selector`` names the sibling (a key relative to the enclosing composite);
    ``branches`` maps each selector value that has the field to the field's spec for it. Rows whose selector value
    has no branch leave the field unused (it holds zeros).

    The field is stored as one tensor, so every branch has the same shape and dtype. Inside a ``Composite``,
    ``rand`` draws each row from its selector's branch and ``contains`` checks each row against it; alone, a
    value is contained if each row fits some branch or is unused (zeros).

        Conditional(selector="type", branches={1: Bounded((), 0.05, 0.4), 3: Bounded((), 0.1, 0.6)})
    """

    selector: NormKey
    branches: Mapping[int, Leaf]
    meta: Meta = _DEFAULT_META
    shape: tuple[int, ...] = field(init=False, default=_SCALAR)
    dtype: torch.dtype = field(init=False, default=torch.float32)

    def __post_init__(self) -> None:
        object.__setattr__(self, "selector", as_key(self.selector))
        branches = {int(v): b for v, b in dict(self.branches).items()}
        if not branches:
            raise ValueError("Conditional needs at least one branch")
        for v, b in branches.items():
            if not isinstance(b, Leaf) or isinstance(b, Conditional):
                raise TypeError(f"Conditional branch {v}: expected a leaf spec, got {b!r}")
        first = next(iter(branches.values()))
        if any(tuple(b.shape) != tuple(first.shape) or b.dtype != first.dtype for b in branches.values()):
            raise ValueError("Conditional: every branch needs the same shape and dtype (the field is one tensor)")
        object.__setattr__(self, "branches", MappingProxyType(branches))
        object.__setattr__(self, "shape", first.shape)
        object.__setattr__(self, "dtype", first.dtype)

    def _rows(self, selector_values: Tensor, value: int) -> Tensor:
        rows = selector_values == value
        return rows.reshape(*rows.shape, *([1] * len(self.shape)))

    def rand(
        self,
        batch: Any = None,
        generator: torch.Generator | None = None,
        mask: Tensor | None = None,
        selector_values: Tensor | None = None,
    ) -> Tensor:
        """Each row from the branch of its selector value; without ``selector_values``, from the first branch."""
        if mask is not None:
            raise ValueError("Conditional.rand does not take a mask")
        b = _batch(batch)
        if selector_values is None:
            return next(iter(self.branches.values())).rand(b, generator)
        out = self.zero(b)
        for v, branch in self.branches.items():
            out = torch.where(self._rows(selector_values, v), branch.rand(b, generator), out)
        return out

    def contains(self, value: Any, selector_values: Tensor | None = None) -> bool:
        if not isinstance(value, Tensor) or value.dtype != self.dtype or value.ndim < len(self.shape):
            return False
        if self.shape and tuple(value.shape[-len(self.shape) :]) != tuple(self.shape):
            return False
        if selector_values is not None:
            return all(branch.contains(value[selector_values == v]) for v, branch in self.branches.items())
        rows = value.reshape(-1, *self.shape)
        return all(not r.any() or any(b.contains(r) for b in self.branches.values()) for r in rows)

    def _domain_reasons(self, required: Leaf) -> list[str]:
        assert isinstance(required, Conditional)
        if self.selector != required.selector:
            return [f"selector {key_str(self.selector)} differs from required {key_str(required.selector)}"]
        reasons = []
        for v, branch in self.branches.items():
            if v not in required.branches:
                reasons.append(f"branch {v} is not allowed by the requirement")
                continue
            reasons.extend(f"branch {v}: {r}" for r in branch.compatible(required.branches[v]).reasons)
        return reasons

    def _fields_dict(self) -> dict:
        return {"selector": key_str(self.selector), "branches": {str(v): b.to_dict() for v, b in self.branches.items()}}

    @classmethod
    def _from_fields(cls, d: dict) -> Conditional:
        branches = {int(v): Spec.from_dict(b) for v, b in d["branches"].items()}
        return cls(selector=d["selector"], branches=branches, meta=d["meta"])  # type: ignore[arg-type]


# --- Composite -------------------------------------------------------------------


class Composite(Spec):
    """Nested keys. Children are addressed by ``Key``; intermediate composites are implicit."""

    def __init__(
        self, children: Mapping[str, Spec | Mapping] | None = None, meta: Meta = _DEFAULT_META, **kw: Spec
    ) -> None:
        items: dict[str, Spec] = {}
        for name, spec in {**(children or {}), **kw}.items():
            if not isinstance(name, str) or not name or "/" in name:
                raise ValueError(f"Composite child names are single key parts, got {name!r}; use set() for paths")
            items[name] = spec if isinstance(spec, Spec) else Composite(spec)
        self._children: Mapping[str, Spec] = MappingProxyType(items)
        self.meta = meta

    shape: tuple[int, ...] = torch.Size()
    dtype = None

    # --- mapping -----------------------------------------------------------------
    def __contains__(self, key: object) -> bool:
        try:
            self[key]  # type: ignore[index]
        except KeyError:
            return False
        return True

    def __getitem__(self, key: Key) -> Spec:
        node: Spec = self
        for i, part in enumerate(as_key(key)):
            if not isinstance(node, Composite) or part not in node._children:
                raise KeyError(key_str(key))
            node = node._children[part]
        return node

    def get(self, key: Key, default: Spec | None = None) -> Spec | None:
        try:
            return self[key]
        except KeyError:
            return default

    def children(self) -> Mapping[str, Spec]:
        return self._children

    def leaves(self, prefix: NormKey = ()) -> Iterator[tuple[NormKey, Leaf]]:
        """All leaf keys (full paths) and specs, depth first in insertion order."""
        for name, spec in self._children.items():
            if isinstance(spec, Composite):
                yield from spec.leaves((*prefix, name))
            else:
                yield (*prefix, name), spec  # type: ignore[misc]

    def keys(self, leaves_only: bool = True) -> list[NormKey]:
        if leaves_only:
            return [k for k, _ in self.leaves()]
        out: list[NormKey] = []

        def walk(c: Composite, prefix: NormKey) -> None:
            for name, spec in c._children.items():
                out.append((*prefix, name))
                if isinstance(spec, Composite):
                    walk(spec, (*prefix, name))

        walk(self, ())
        return out

    def __len__(self) -> int:
        return len(self._children)

    def is_empty(self) -> bool:
        return not any(True for _ in self.leaves())

    # --- immutable updates -------------------------------------------------------
    def set(self, key: Key, spec: Spec) -> Composite:
        """A copy with ``spec`` at ``key``; missing intermediate composites are created."""
        head, *rest = as_key(key)
        children = dict(self._children)
        if rest:
            sub = children.get(head, Composite())
            if not isinstance(sub, Composite):
                raise KeyError(f"cannot set {key_str(key)}: {head!r} is a leaf")
            children[head] = sub.set(tuple(rest), spec)
        else:
            children[head] = spec
        return Composite(children, meta=self.meta)

    def delete(self, key: Key) -> Composite:
        head, *rest = as_key(key)
        if head not in self._children:
            raise KeyError(key_str(key))
        children = dict(self._children)
        if rest:
            sub = children[head]
            if not isinstance(sub, Composite):
                raise KeyError(key_str(key))
            children[head] = sub.delete(tuple(rest))
        else:
            del children[head]
        return Composite(children, meta=self.meta)

    def select(self, *keys: Key, strict: bool = True) -> Composite:
        out = Composite(meta=self.meta)
        for k in keys:
            if k in self:
                out = out.set(k, self[k])
            elif strict:
                raise KeyError(key_str(k))
        return out

    def merge(self, other: Composite) -> Composite:
        """Union of two composites. A key present in both must hold equal leaves."""
        out = self
        for k, spec in other.leaves():
            mine = self.get(k)
            if mine is None:
                out = out.set(k, spec)
            elif mine != spec:
                raise ValueError(f"merge conflict at {key_str(k)}: {mine!r} vs {spec!r}")
        return out

    def with_meta(self, **changes: Any) -> Composite:
        return Composite(self._children, meta=replace(self.meta, **changes))

    # --- tensors -----------------------------------------------------------------
    def zero(self, batch: Any = None, device: Any = None) -> TensorDict:
        b = _batch(batch)
        return TensorDict({n: s.zero(b, device) for n, s in self._children.items()}, batch_size=b, device=device)

    def rand(
        self, batch: Any = None, generator: torch.Generator | None = None, mask: Tensor | None = None
    ) -> TensorDict:
        if mask is not None:
            raise ValueError("Composite.rand takes no mask; sample masked leaves individually")
        b = _batch(batch)
        out = TensorDict({n: s.rand(b, generator) for n, s in self._children.items()}, batch_size=b)
        for n, s in self._children.items():  # conditional fields follow their sibling selector's values
            if isinstance(s, Conditional) and s.selector in self:
                out.set(n, s.rand(b, generator, selector_values=out.get(s.selector)))
        return out

    def contains(self, value: Any) -> bool:
        if not isinstance(value, TensorDict):
            return False
        for k, spec in self.leaves():
            v = value.get(k, None)
            if v is None:
                return False
            if isinstance(spec, Conditional):
                sel = value.get((*k[:-1], *spec.selector), None)
                if not spec.contains(v, selector_values=sel):
                    return False
            elif not spec.contains(v):
                return False
        return True

    def compatible(self, required: Spec) -> CompatResult:
        """Every leaf of ``required`` exists here with a compatible spec. Extra keys are fine."""
        if not isinstance(required, Composite):
            return CompatResult.of([f"expected a tensor ({type(required).__name__}), got a Composite"])
        reasons: list[str] = []
        for k, req in required.leaves():
            have = self.get(k)
            if have is None:
                reasons.append(f"{key_str(k)}: missing")
                continue
            res = have.compatible(req)
            reasons.extend(f"{key_str(k)}: {r}" for r in res.reasons)
        return CompatResult.of(reasons)

    # --- serialisation -----------------------------------------------------------
    def _fields_dict(self) -> dict:
        return {"children": {n: s.to_dict() for n, s in self._children.items()}}

    @classmethod
    def _from_fields(cls, d: dict) -> Composite:
        return cls({n: Spec.from_dict(c) for n, c in d.get("children", {}).items()}, meta=d["meta"])

    def __repr__(self) -> str:
        inner = ", ".join(f"{key_str(k)}: {s!r}" for k, s in self.leaves())
        return f"Composite({inner})"
