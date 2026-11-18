"""The model: a named collection of keyed modules (spec 04 §1)."""

from __future__ import annotations

import copy
import fnmatch
from collections.abc import Iterator, Mapping, Sequence

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn

from ..core.keys import Key, as_key
from ..core.specs import Composite, Meta, Unbounded
from ..nn.layers import reset_noise, set_exploration


def keyed(module: nn.Module, in_keys: Sequence[Key], out_keys: Sequence[Key]) -> TensorDictModule:
    """Attach keys to a plain module (what config does with ``in_keys``/``out_keys``)."""
    return TensorDictModule(module, in_keys=[as_key(k) for k in in_keys], out_keys=[as_key(k) for k in out_keys])


class Model(nn.Module):
    """Keyed modules by name. ``acting`` lists the modules the actor runs, in order."""

    def __init__(self, blocks: Mapping[str, TensorDictModule], acting: Sequence[str] = ()) -> None:
        super().__init__()
        self.blocks = nn.ModuleDict(dict(blocks))
        unknown = [n for n in acting if n not in self.blocks]
        if unknown:
            raise ValueError(f"acting names unknown modules {unknown}")
        self.acting = tuple(acting)
        for name, block in self.blocks.items():
            shapes = getattr(block.module, "state_shapes", None)
            if shapes is None:
                continue
            ins, outs = set(map(as_key, block.in_keys)), set(map(as_key, block.out_keys))
            for s in shapes:
                if ("state", name, s) not in ins or ("next_state", name, s) not in outs:
                    raise ValueError(
                        f"recurrent module {name!r} must read state/{name}/{s} and write next_state/{name}/{s} "
                        f"(04 §1.1); its keys are in={sorted(ins)} out={sorted(outs)}"
                    )

    def recurrent(self, names: Sequence[str] | None = None) -> list[str]:
        """Modules (of ``names``, default all) that carry state between steps."""
        return [n for n in (names or list(self.blocks)) if hasattr(self._block(n).module, "state_shapes")]

    def state_spec(self, names: Sequence[str] | None = None) -> Composite:
        """``state/<module>/<name>`` specs of the recurrent modules (04 §1.1); empty for stateless models."""
        out = Composite()
        for n in self.recurrent(names):
            for s, shape in self._block(n).module.state_shapes.items():
                out = out.set(("state", n, s), Unbounded(tuple(shape), meta=Meta(provenance="agent")))
        return out

    def initial_state(self, batch_size: Sequence[int], names: Sequence[str] | None = None) -> TensorDict:
        """Zeros for every ``state/*`` key: the state at an episode start."""
        return self.state_spec(names).zero(tuple(batch_size))

    def _block(self, name: str) -> TensorDictModule:
        try:
            return self.blocks[name]  # pyright: ignore[reportReturnType]
        except KeyError:
            raise KeyError(f"model has no module {name!r}; modules: {list(self.blocks)}") from None

    def run(self, td: TensorDict, names: Sequence[str]) -> TensorDict:
        for n in names:
            td = self._block(n)(td)
        return td

    def select(self, pattern: str) -> Iterator[nn.Parameter]:
        """Parameters of modules whose name matches a glob (for optimizer groups)."""
        for name, block in self.blocks.items():
            if fnmatch.fnmatchcase(name, pattern):
                yield from block.parameters()

    def reset_noise(self, names: Sequence[str] | None = None) -> None:
        for n in names or list(self.blocks):
            reset_noise(self._block(n))

    def set_exploration(self, on: bool, names: Sequence[str] | None = None) -> None:
        for n in names or list(self.blocks):
            set_exploration(self._block(n), on)

    def io(self, names: Sequence[str]) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
        """Keys ``names`` read from outside (in order of first use) and keys they write."""
        produced: list[tuple[str, ...]] = []
        needed: list[tuple[str, ...]] = []
        for n in names:
            block = self._block(n)
            needed += [k for k in map(as_key, block.in_keys) if k not in produced and k not in needed]
            produced += [k for k in map(as_key, block.out_keys) if k not in produced]
        return needed, produced

    @torch.no_grad()
    def describe(self, names: Sequence[str], available: Composite) -> Composite:
        """Output specs of ``names`` run in order on inputs from ``available`` (a dry run, batch 1).

        The dry run also materialises lazy layers, so optimizers and target copies must be
        created after the pipeline is built.
        """
        needed, _ = self.io(names)
        missing = [k for k in needed if k not in available]
        if missing:
            raise KeyError(f"modules {list(names)} need {['/'.join(k) for k in missing]}")
        # lazy (uninitialised) parameters also carry the device the model was moved to
        device = next((t.device for t in (*self.parameters(), *self.buffers())), torch.device("cpu"))
        td = available.select(*needed).zero((1,), device=device)
        was_training = self.training
        self.eval()
        try:
            self.run(td, names)
        finally:
            self.train(was_training)
        out = Composite()
        for n in names:
            block = self._block(n)
            extras = getattr(block.module, "output_meta", ())
            for i, k in enumerate(map(as_key, block.out_keys)):
                v = td.get(k)
                extra = extras[i] if i < len(extras) else {}
                out = out.set(k, Unbounded(v.shape[1:], v.dtype, meta=Meta(provenance="agent", extra=extra)))
        return out


class TargetNetworks:
    """Frozen copies of model modules, created on first use (05 §3)."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.copies = nn.ModuleDict()

    def ensure(self, names: Sequence[str]) -> None:
        for n in names:
            if n not in self.copies:
                c = copy.deepcopy(self.model.blocks[n])
                c.requires_grad_(False)
                self.copies[n] = c

    def run(self, td: TensorDict, names: Sequence[str]) -> TensorDict:
        self.ensure(names)
        for n in names:
            td = self.copies[n](td)
        return td

    @torch.no_grad()
    def sync(self, names: Sequence[str] | None = None, tau: float = 1.0) -> None:
        """Hard copy (``tau = 1``) or Polyak average of online weights into the copies."""
        for n in names or list(self.copies):
            self.ensure([n])
            for t, s in zip(
                self.copies[n].state_dict().values(), self.model.blocks[n].state_dict().values(), strict=True
            ):
                if t.dtype.is_floating_point and tau != 1.0:
                    t.lerp_(s, tau)
                else:
                    t.copy_(s)

    def reset_noise(self, names: Sequence[str] | None = None) -> None:
        for n in names or list(self.copies):
            if n in self.copies:
                reset_noise(self.copies[n])

    def state_dict(self) -> dict:
        return self.copies.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.ensure(sorted({k.split(".")[0] for k in sd}))
        self.copies.load_state_dict(sd)
