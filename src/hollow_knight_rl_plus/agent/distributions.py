"""Action distributions over policy-head outputs (spec 04 §2): what ``Sample`` and policy losses use.

Two layers:

- **Field distributions** (``CategoricalDist``, ``BetaDist``) work on plain tensors, one action field each.
- **Policies** (``CategoricalPolicy``, ``BetaPolicy``, ``CompositePolicy``) are the factories a config names
  (``model.dist``, or a step's ``dist``). They read ``pred/*`` keys from a batch and return an
  ``ActionDistribution`` over the ``action/*`` fields, which is all selectors and losses see: ``sample`` and
  ``mode`` return the action fields, ``log_prob`` and ``entropy`` are summed over fields. Nothing downstream
  assumes an integer action.

A conditional field (``CompositePolicy(conditional={"duration": "type"})``) has one distribution per value of
its selector field, stacked on the last batch dim: the duration that belongs to the chosen action type of a hybrid
action. Only the chosen branch counts in ``log_prob``; ``entropy`` is ``H(type) + Σ_k p(k) H(duration | k)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import torch
from tensordict import TensorDict
from torch import Tensor

from ..core import keys as K
from ..core.keys import Key, NormKey, as_key, key_str
from ..core.specs import Bounded, Categorical, Composite
from ..ops.masks import legal_only


class CategoricalDist:
    """A categorical distribution over the last dim of ``logits``, optionally restricted to legal actions.

    Illegal actions get the dtype's lowest logit rather than ``-inf``, so entropy and log-probabilities stay finite.
    """

    #: a sample holds the chosen branch only (a conditional categorical field is one integer)
    branch_value = False

    def __init__(self, logits: Tensor, legal: Tensor | None = None) -> None:
        if legal is not None:
            logits = legal_only(logits, legal, torch.finfo(logits.dtype).min)
        self.log_probs = logits.log_softmax(-1)

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        probs = self.log_probs.exp()
        flat = probs.reshape(-1, probs.shape[-1])
        if generator is not None:
            flat = flat.to(generator.device)
        out = torch.multinomial(flat, 1, generator=generator).squeeze(-1)
        return out.reshape(probs.shape[:-1]).to(probs.device)

    def mode(self) -> Tensor:
        return self.log_probs.argmax(-1)

    def log_prob(self, action: Tensor) -> Tensor:
        a = action.long()
        while a.ndim < self.log_probs.ndim - 1:  # one value scored under every branch of a conditional field
            a = a.unsqueeze(-1)
        a = a.expand(self.log_probs.shape[:-1])
        return self.log_probs.gather(-1, a[..., None]).squeeze(-1)

    def entropy(self) -> Tensor:
        return -(self.log_probs.exp() * self.log_probs).sum(-1)

    def probs(self) -> Tensor:
        return self.log_probs.exp()


class BetaDist:
    """A Beta distribution on ``[low, high]`` per element (Chou et al. 2017: bounded, exact log-probabilities and
    entropy, so PPO's ratio and entropy bonus need no squashing correction). Elements with ``low == high`` are
    fixed: they sample ``low`` and contribute nothing to ``log_prob`` or ``entropy``."""

    #: a sample holds a value for every branch (a ``Bounded(N)`` duration field has one per action type)
    branch_value = True
    EPS = 1e-6

    def __init__(self, alpha: Tensor, beta: Tensor, low: Tensor, high: Tensor) -> None:
        self.low, self.high = low.to(alpha), high.to(alpha)
        self.width = (self.high - self.low).expand_as(alpha)
        self.free = self.width > 0
        self.base = torch.distributions.Beta(alpha, beta)

    def _unit(self, x: Tensor) -> Tensor:
        z = (x.to(self.low) - self.low) / self.width.clamp(min=self.EPS)
        return z.clamp(self.EPS, 1 - self.EPS)

    def sample(self, generator: torch.Generator | None = None) -> Tensor:
        if generator is None:
            z = self.base.sample()
        else:  # torch.distributions has no generator argument: draw a seed from it, sample under that seed
            seed = int(torch.randint(0, 2**62, (), generator=generator))
            # manual_seed also seeds every CUDA device: fork those too, so acting leaves the learner's RNG alone
            cuda = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
            with torch.random.fork_rng(devices=cuda):
                torch.manual_seed(seed)
                z = self.base.sample()
        return torch.where(self.free, self.low + z * self.width, self.low.expand_as(z))

    def mode(self) -> Tensor:
        return torch.where(self.free, self.low + self.base.mean * self.width, self.low.expand_as(self.width))

    def log_prob(self, value: Tensor) -> Tensor:
        lp = self.base.log_prob(self._unit(value)) - self.width.clamp(min=self.EPS).log()
        return torch.where(self.free, lp, torch.zeros_like(lp))

    def entropy(self) -> Tensor:
        h = self.base.entropy() + self.width.clamp(min=self.EPS).log()
        return torch.where(self.free, h, torch.zeros_like(h))


class FieldDist(Protocol):
    branch_value: bool

    def sample(self, generator: torch.Generator | None = None) -> Tensor: ...
    def mode(self) -> Tensor: ...
    def log_prob(self, value: Tensor) -> Tensor: ...
    def entropy(self) -> Tensor: ...


class ActionDistribution:
    """A distribution over every ``action/*`` field of a policy (04 §2). ``fields`` maps field names (relative to
    ``action/``) to field distributions; ``conditional`` maps a field to the categorical field that picks its
    branch. Results have the batch's leading dims (``batch_dims``)."""

    def __init__(
        self, fields: Mapping[str, FieldDist], batch_dims: int, conditional: Mapping[str, str] | None = None
    ) -> None:
        self.fields, self.batch_dims, self.conditional = dict(fields), batch_dims, dict(conditional or {})
        self.order = [f for f in self.fields if f not in self.conditional] + list(self.conditional)

    def _reduce(self, name: str, x: Tensor, action: Mapping[str, Tensor]) -> Tensor:
        sel = self.conditional.get(name)
        if sel is not None:
            x = x.gather(-1, action[sel].long()[..., None]).squeeze(-1)
        return x.flatten(self.batch_dims).sum(-1) if x.ndim > self.batch_dims else x

    def _pick(self, name: str, value: Tensor, action: Mapping[str, Tensor]) -> Tensor:
        sel = self.conditional.get(name)
        if sel is None or self.fields[name].branch_value:
            return value
        return value.gather(-1, action[sel].long()[..., None]).squeeze(-1)

    def _draw(self, fn) -> TensorDict:
        out: dict[str, Tensor] = {}
        for name in self.order:
            out[name] = self._pick(name, fn(self.fields[name]), out)
        batch = next(iter(out.values())).shape[: self.batch_dims]
        return TensorDict(out, batch_size=batch)

    def sample(self, generator: torch.Generator | None = None) -> TensorDict:
        """``action/*`` fields (relative names) drawn from the policy."""
        return self._draw(lambda d: d.sample(generator))

    def mode(self) -> TensorDict:
        return self._draw(lambda d: d.mode())

    def field_log_probs(self, action: TensorDict | Mapping[str, Tensor]) -> TensorDict:
        a = {n: action[n] for n in self.fields}
        out = {n: self._reduce(n, self.fields[n].log_prob(a[n]), a) for n in self.order}
        return TensorDict(out, batch_size=next(iter(out.values())).shape)

    def log_prob(self, action: TensorDict | Mapping[str, Tensor]) -> Tensor:
        """Summed over fields → the batch's leading dims."""
        lps = self.field_log_probs(action)
        return torch.stack([lps[n] for n in self.order]).sum(0)

    def entropy(self) -> Tensor:
        total = None
        for name in self.order:
            h = self.fields[name].entropy()
            sel = self.conditional.get(name)
            if sel is not None:
                selector = self.fields[sel]
                assert isinstance(selector, CategoricalDist)
                h = (selector.probs() * h).sum(-1)  # E_k[H(field | k)]
            h = h.flatten(self.batch_dims).sum(-1) if h.ndim > self.batch_dims else h
            total = h if total is None else total + h
        assert total is not None
        return total


# --- policies: the configurable factories -------------------------------------------------------


class Policy:
    """Factory base. ``requires``: the ``pred/*`` (and mask) keys read; ``fields``: action fields produced.
    ``bind(action_spec)`` is called at build time (selector compatibility, step ``describe``); it checks the
    fields and keeps what the policy needs from the spec (e.g. bounds)."""

    requires: tuple[NormKey, ...] = ()
    optional: tuple[NormKey, ...] = ()
    fields: tuple[str, ...] = ()

    def bind(self, action_spec: Composite) -> None:
        raise NotImplementedError

    def check(self, available: Composite) -> None:
        """Build-time check against the keys available to a step: action fields and policy outputs."""
        sub = available.get(K.ACTION)
        if not isinstance(sub, Composite):
            raise KeyError(f"{type(self).__name__}: no action/* fields available")
        self.bind(sub)
        for k in self.requires:
            if k not in available:
                raise KeyError(f"{type(self).__name__}: {key_str(k)} is not available")

    def compatible(self, action_spec: Composite) -> bool:
        """Whether the policy produces exactly the spec's fields (an uncovered field would reach the env unset)."""
        try:
            self.bind(action_spec)
        except (KeyError, TypeError, ValueError):
            return False
        return {k for k, _ in action_spec.leaves()} <= {as_key(f) for f in self.fields}

    def field_dist(self, td: TensorDict) -> FieldDist:
        raise NotImplementedError

    def __call__(self, td: TensorDict) -> ActionDistribution:
        (name,) = self.fields
        return ActionDistribution({name: self.field_dist(td)}, td.batch_dims)

    @property
    def action_keys(self) -> tuple[NormKey, ...]:
        return tuple((*K.ACTION, *as_key(f)) for f in self.fields)


def _field(spec: Composite, name: str, cls: type, policy: str):
    leaf = spec.get(as_key(name))
    if leaf is None:
        raise KeyError(
            f"{policy}: the action spec has no field {name!r}; fields: {[key_str(k) for k in spec.keys(leaves_only=True)]}"
        )
    if not isinstance(leaf, cls):
        raise TypeError(f"{policy}: action/{name} must be {cls.__name__}, got {leaf!r}")
    return leaf


class CategoricalPolicy(Policy):
    """One categorical field from ``logits_key`` (``[..., n]``, or ``[..., branches, n]`` as a conditional
    field), over every action: a mask in the batch is ignored (``MaskedCategoricalPolicy`` applies one)."""

    def __init__(self, logits_key: Key = "pred/logits", field: str = "index"):
        self.logits_key = as_key(logits_key)
        self.fields = (field,)
        self.requires = (self.logits_key,)
        self.n: int | None = None

    def bind(self, action_spec: Composite) -> None:
        self.n = _field(action_spec, self.fields[0], Categorical, "CategoricalPolicy").n

    def check(self, available: Composite) -> None:
        super().check(available)
        logits = available[self.logits_key]
        if not logits.shape or logits.shape[-1] != self.n:
            raise ValueError(
                f"{key_str(self.logits_key)} has shape {tuple(logits.shape)}; expected [..., {self.n}] logits "
                f"for action/{self.fields[0]}"
            )

    def field_dist(self, td: TensorDict) -> CategoricalDist:
        return CategoricalDist(td.get(self.logits_key))


class MaskedCategoricalPolicy(CategoricalPolicy):
    """``CategoricalPolicy`` over legal actions only: ``mask_key`` (the env's ``mask/action``) must be present;
    illegal actions get no probability."""

    def __init__(self, logits_key: Key = "pred/logits", field: str = "index", mask_key: Key = "mask/action"):
        super().__init__(logits_key, field)
        self.mask_key = as_key(mask_key)
        self.requires = (self.logits_key, self.mask_key)

    def check(self, available: Composite) -> None:
        super().check(available)
        mask = available[self.mask_key]
        if not mask.shape or mask.shape[-1] != self.n:
            raise ValueError(f"{key_str(self.mask_key)} has shape {tuple(mask.shape)}; expected [..., {self.n}]")

    def field_dist(self, td: TensorDict) -> CategoricalDist:
        return CategoricalDist(td.get(self.logits_key), td.get(self.mask_key))


class BetaPolicy(Policy):
    """One bounded field from Beta parameters ``alpha_key`` and ``beta_key`` (both > 0, shaped like the field),
    scaled to the field's ``Bounded`` range."""

    def __init__(self, alpha_key: Key = "pred/alpha", beta_key: Key = "pred/beta", field: str = "duration"):
        self.alpha_key, self.beta_key = as_key(alpha_key), as_key(beta_key)
        self.fields = (field,)
        self.requires = (self.alpha_key, self.beta_key)
        self.bounds: tuple[Tensor, Tensor] | None = None
        self.shape: tuple[int, ...] = ()

    def bind(self, action_spec: Composite) -> None:
        leaf = _field(action_spec, self.fields[0], Bounded, "BetaPolicy")
        if not leaf.dtype.is_floating_point:
            raise TypeError(f"BetaPolicy: action/{self.fields[0]} must be a float Bounded field, got {leaf!r}")
        low, high = leaf.bounds()
        self.bounds, self.shape = (low.float(), high.float()), tuple(leaf.shape)

    def check(self, available: Composite) -> None:
        super().check(available)
        for k in self.requires:
            if tuple(available[k].shape) != self.shape:
                raise ValueError(
                    f"{key_str(k)} has shape {tuple(available[k].shape)}; expected {list(self.shape)} "
                    f"(one parameter per element of action/{self.fields[0]})"
                )

    def field_dist(self, td: TensorDict) -> BetaDist:
        if self.bounds is None:
            raise RuntimeError("BetaPolicy used before bind(); the builder binds it to the action spec")
        low, high = self.bounds
        alpha = td.get(self.alpha_key)
        return BetaDist(alpha, td.get(self.beta_key), low.to(alpha.device), high.to(alpha.device))


class CompositePolicy(Policy):
    """Several fields, each from its own single-field policy (04 §2, hybrid actions). ``conditional`` maps a
    field to the categorical field whose value selects its branch (its parameters carry one branch per value)::

        dist:
          _target_: CompositePolicy
          fields:
            type: {_target_: CategoricalPolicy, logits_key: pred/logits, field: type}
            duration: {_target_: BetaPolicy, field: duration}
          conditional: {duration: type}
    """

    def __init__(self, fields: Mapping[str, Policy], conditional: Mapping[str, str] | None = None) -> None:
        self.parts = dict(fields)
        for name, p in self.parts.items():
            if p.fields != (name,):
                raise ValueError(f"CompositePolicy: fields.{name} produces {list(p.fields)}; set its field: {name}")
        self.conditional = dict(conditional or {})
        for f, sel in self.conditional.items():
            if f not in self.parts or sel not in self.parts or sel in self.conditional:
                raise ValueError(f"CompositePolicy: conditional {f} -> {sel} must name two fields, not chained")
            if not isinstance(self.parts[sel], CategoricalPolicy):  # masked ones too
                raise TypeError(f"CompositePolicy: the selector field {sel!r} must use CategoricalPolicy")
        self.fields = tuple(self.parts)
        self.requires = tuple(dict.fromkeys(k for p in self.parts.values() for k in p.requires))
        self.optional = tuple(dict.fromkeys(k for p in self.parts.values() for k in p.optional))

    def bind(self, action_spec: Composite) -> None:
        for p in self.parts.values():
            p.bind(action_spec)
        missing = [key_str(k) for k in action_spec.keys(leaves_only=True) if k[0] not in self.parts]
        if missing:
            raise KeyError(f"CompositePolicy: action fields {missing} have no policy")

    def check(self, available: Composite) -> None:
        sub = available.get(K.ACTION)
        if not isinstance(sub, Composite):
            raise KeyError("CompositePolicy: no action/* fields available")
        self.bind(sub)
        for name, p in self.parts.items():
            p.check(available)
            sel = self.conditional.get(name)
            if sel is None:
                continue
            n = self.parts[sel].n  # type: ignore[attr-defined]
            bad = [key_str(k) for k in p.requires if tuple(available[k].shape[:1]) != (n,)]
            if bad:
                raise ValueError(
                    f"CompositePolicy: {bad} must lead with {n} branches, one per value of action/{sel}"
                    f" (conditional field {name!r})"
                )

    def __call__(self, td: TensorDict) -> ActionDistribution:
        return ActionDistribution({n: p.field_dist(td) for n, p in self.parts.items()}, td.batch_dims, self.conditional)


def default_policy(policy: Policy | None, logits_key: Key, action_key: Key) -> Policy:
    """The policy a step uses: the one given, else one categorical field from ``logits_key`` (the pre-M4
    behaviour of every policy step)."""
    if policy is not None:
        return policy
    key = as_key(action_key)
    if key[:1] != K.ACTION or len(key) != 2:
        raise ValueError(f"action_key must be action/<field>, got {key_str(key)}")
    return CategoricalPolicy(logits_key, field=key[1])
