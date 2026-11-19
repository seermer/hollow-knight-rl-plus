"""Action codecs: agent action ⇄ input timeline (spec 02 §4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch
from tensordict import TensorDict

from ...core.specs import Bounded, Categorical, Composite, Unbounded
from .inputs import LOGICAL_INPUTS, InputCapabilities, InputEvent, InputTimeline


class ActionCodec(Protocol):
    """Agent action ⇄ input timeline (02 §4). ``MacroDiscrete``, ``Parameterized`` and ``BinnedParameterized``
    implement it; plugins add more through the ``action_codec`` group.

    ``requires_signals``: the record keys (``signals/*``, ``events/*``, …) ``decode()`` and ``mask()`` receive; the
    env passes exactly these. ``mask_spec``: the leaves ``mask()`` returns, relative to ``mask/`` (e.g.
    ``action: Binary((N,))`` → ``mask/action``); empty when the codec has no mask, and ``mask()`` returns None.
    """

    action_spec: Composite
    requires_signals: tuple
    state_spec: Composite
    mask_spec: Composite
    noop: TensorDict
    required_capabilities: InputCapabilities

    def initial_state(self) -> TensorDict: ...
    def decode(
        self, action: TensorDict, signals: TensorDict, state: TensorDict, tick_s: float
    ) -> tuple[InputTimeline, TensorDict]: ...
    def encode(
        self, observed: InputTimeline, state: TensorDict, tick_s: float
    ) -> tuple[TensorDict | None, TensorDict]: ...
    def mask(self, signals: TensorDict, state: TensorDict) -> TensorDict | None: ...


def _parse(macro: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``"left+attack!"`` → held ``(left,)``, tapped ``(attack,)``. ``"noop"`` is empty."""
    if macro.strip() in ("", "noop"):
        return (), ()
    hold, tap = [], []
    for part in macro.split("+"):
        name = part.strip()
        is_tap = name.endswith("!")
        name = name.rstrip("!")
        if name not in LOGICAL_INPUTS:
            raise ValueError(f"macro {macro!r}: unknown input {name!r}; known: {list(LOGICAL_INPUTS)}")
        (tap if is_tap else hold).append(name)
    return tuple(hold), tuple(tap)


class MacroDiscrete:
    """``action/index: Categorical(N)`` over a table of macros, one per index.

    A macro names inputs joined by ``+``. A plain name is **held** for the whole tick; repeating the macro
    keeps it held without a gap (a timeline releases the previous one's inputs and presses its own on the same
    frame), so held jumps rise higher across ticks. A name ending in ``!`` is **tapped**: pressed at the start
    and released after ``tap_s`` (default: half a tick), so the next tick can press it again; games trigger
    attacks and dashes on the press, not while held. Index 0 must be ``noop``; it is the placeholder action.

        macros: [noop, left, right, jump, left+jump, right+jump, attack!, up+attack!, down+attack!, dash!]

    ``encode`` maps observed inputs (a person's, 03 §6) back to a macro. ``clean`` names rules applied first, to
    inputs whose extra keys change nothing the macros can express:

    - ``opposite_directions``: left and right both pressed in one tick (turning around within it) keep the one not
      held in the previous tick, i.e. the one just pressed; if that is unclear, both are dropped.
    - ``aim_without_use``: up or down with nothing that uses a direction (attack, cast, quick cast) is looking or
      aiming, so it is dropped (``down+left`` -> ``left``, ``down`` -> ``noop``).
    """

    requires_signals: tuple = ()
    state_spec = Composite()
    mask_spec = Composite()
    required_capabilities = InputCapabilities(background_safe=True, axes=False, min_event_spacing_s=0.0, ack="dispatch")

    CLEAN_RULES = ("opposite_directions", "aim_without_use")
    DIRECTION_USERS = frozenset({"attack", "cast", "quick_cast"})

    def __init__(
        self,
        macros: Sequence[str],
        tap_s: float | None = None,
        clean: Sequence[str] = ("opposite_directions", "aim_without_use"),
    ) -> None:
        unknown = [r for r in clean if r not in self.CLEAN_RULES]
        if unknown:
            raise ValueError(f"MacroDiscrete: unknown clean rules {unknown}; known: {list(self.CLEAN_RULES)}")
        self.clean_rules = tuple(clean)
        if not macros or _parse(macros[0]) != ((), ()):
            raise ValueError("MacroDiscrete: the first macro must be 'noop'")
        self.macros = list(macros)
        self.table = [_parse(m) for m in self.macros]
        self.tap_s = tap_s
        self.action_spec = Composite(index=Categorical(len(self.macros)))
        self.noop = self.action_spec.zero(torch.Size([]))

    def initial_state(self) -> TensorDict:
        return TensorDict({}, batch_size=[])

    def decode(
        self, action: TensorDict, signals: TensorDict, state: TensorDict, tick_s: float
    ) -> tuple[InputTimeline, TensorDict]:
        i = int(action.get("index").reshape(-1)[0])
        if not 0 <= i < len(self.table):
            raise ValueError(f"action index {i} outside [0, {len(self.table)})")
        hold, tap = self.table[i]
        release = self.tap_s if self.tap_s is not None else tick_s / 2
        events = [InputEvent(0.0, k, 1.0) for k in (*hold, *tap)]
        events += [InputEvent(release, k, 0.0) for k in tap]
        return InputTimeline(tuple(events)), state

    def mask(self, signals: TensorDict, state: TensorDict) -> TensorDict | None:
        return None

    def encode(self, observed: InputTimeline, state: TensorDict, tick_s: float) -> tuple[TensorDict | None, TensorDict]:
        """The macro whose inputs are exactly those pressed at some point of the observed tick (held or tapped
        alike: at decision rate the difference is not visible), after ``clean``; None if no macro has that set
        (03 §6: such rows are flagged, not guessed). ``state`` may hold ``previous``, the last tick's inputs."""
        pressed = {e.input for e in observed.events if e.value > 0}
        return self.encode_pressed(pressed), state

    def clean(self, pressed: set[str] | frozenset[str], previous: set[str] | frozenset[str] = frozenset()) -> set[str]:
        """Apply the ``clean`` rules to one tick's pressed inputs (``previous``: the tick before's)."""
        out = set(pressed)
        if "opposite_directions" in self.clean_rules and {"left", "right"} <= out:
            new = {"left", "right"} - set(previous)
            out -= {"left", "right"}
            if len(new) == 1:
                out |= new
        if "aim_without_use" in self.clean_rules and not out & self.DIRECTION_USERS:
            out -= {"up", "down"}
        return out

    def encode_pressed(
        self,
        pressed: set[str] | frozenset[str],
        previous: set[str] | frozenset[str] = frozenset(),
        tick_s: float | None = None,
    ) -> TensorDict | None:
        """The macro for one tick's pressed inputs after cleaning, or None if no macro has that set. ``tick_s``
        is unused here; codecs with durations read it."""
        cleaned = self.clean(pressed, previous)
        for i, (hold, tap) in enumerate(self.table):
            if set(hold) | set(tap) == cleaned:
                return TensorDict({"index": torch.tensor(i)}, batch_size=[])
        return None


_OPPOSITE = {"left": "right", "right": "left", "up": "down", "down": "up"}


class Parameterized:
    """A hybrid action (02 §4): ``action/type: Categorical(N)`` over a macro table as in ``MacroDiscrete``, and
    ``action/duration: Bounded((N,), low, high)``, how long the chosen macro's **held** inputs stay held, in
    seconds (a short hop or a full jump, a step or a walk). One duration per type; only the chosen one is used.
    Taps are unchanged. Types with nothing held have a fixed duration of 0 (``low = high = 0``), so a policy
    spends no probability on it.

    A hold longer than the tick goes on into the next ticks through the codec state (``held``: seconds left per
    logical input), whatever the next actions are, except that a new direction ends the opposite one; a new hold
    of the same input restarts it with the longer of the two times. ``low`` and ``high`` are scalars or one value
    per type.

        action_codec: {_target_: Parameterized, macros: [noop, left, right, jump, ...], low: 0.05, high: 0.6}
    """

    requires_signals: tuple = ()
    mask_spec = Composite()
    required_capabilities = MacroDiscrete.required_capabilities

    def __init__(
        self,
        macros: Sequence[str],
        low: float | Sequence[float] = 0.05,
        high: float | Sequence[float] = 0.6,
        tap_s: float | None = None,
        clean: Sequence[str] = ("opposite_directions", "aim_without_use"),
    ) -> None:
        self.macro = MacroDiscrete(macros, tap_s=tap_s, clean=clean)
        self.table, self.tap_s = self.macro.table, tap_s
        n = len(self.table)
        lo, hi = torch.as_tensor(low, dtype=torch.float64), torch.as_tensor(high, dtype=torch.float64)
        lo, hi = lo.expand(n).clone(), hi.expand(n).clone()
        if (lo < 0).any() or (lo > hi).any():
            raise ValueError(f"Parameterized: need 0 <= low <= high, got {lo.tolist()} / {hi.tolist()}")
        holds = torch.tensor([bool(hold) for hold, _ in self.table])
        self.low = torch.where(holds, lo, torch.zeros_like(lo))
        self.high = torch.where(holds, hi, torch.zeros_like(hi))
        self.action_spec = self._action_spec(n)
        self.state_spec = Composite(held=Unbounded((len(LOGICAL_INPUTS),), torch.float32))
        self.noop = self.action_spec.zero(torch.Size([]))

    def _action_spec(self, n: int) -> Composite:
        return Composite(type=Categorical(n), duration=Bounded((n,), self.low, self.high))

    def initial_state(self) -> TensorDict:
        return TensorDict({"held": torch.zeros(len(LOGICAL_INPUTS))}, batch_size=[])

    def mask(self, signals: TensorDict, state: TensorDict) -> TensorDict | None:
        return None

    def _type(self, action: TensorDict) -> int:
        i = int(action.get("type").reshape(-1)[0])
        if not 0 <= i < len(self.table):
            raise ValueError(f"action type {i} outside [0, {len(self.table)})")
        return i

    def _duration(self, action: TensorDict, i: int) -> float:
        d = float(action.get("duration").reshape(-1, len(self.table))[0, i])
        return min(max(d, float(self.low[i])), float(self.high[i]))

    def decode(
        self, action: TensorDict, signals: TensorDict, state: TensorDict, tick_s: float
    ) -> tuple[InputTimeline, TensorDict]:
        i = self._type(action)
        return self.timeline(i, self._duration(action, i), state, tick_s)

    def timeline(self, i: int, duration: float, state: TensorDict, tick_s: float) -> tuple[InputTimeline, TensorDict]:
        """Type ``i`` held for ``duration`` seconds, on top of the holds the state carries."""
        hold, tap = self.table[i]
        left = state.get("held")
        until = {name: float(left[k]) for k, name in enumerate(LOGICAL_INPUTS) if left[k] > 0}
        for name in hold:
            until.pop(_OPPOSITE.get(name, ""), None)
            until[name] = max(until.get(name, 0.0), duration)
        for name in tap:
            until.pop(name, None)  # a tap releases its input within the tick
        release = self.tap_s if self.tap_s is not None else tick_s / 2
        events = [InputEvent(0.0, k, 1.0) for k in (*until, *tap)]
        events += [InputEvent(t, k, 0.0) for k, t in until.items() if t < tick_s]
        events += [InputEvent(release, k, 0.0) for k in tap]
        events.sort(key=lambda e: e.at)
        carried = torch.tensor([max(until.get(name, 0.0) - tick_s, 0.0) for name in LOGICAL_INPUTS])
        return InputTimeline(tuple(events)), TensorDict({"held": carried}, batch_size=[])

    def encode(self, observed: InputTimeline, state: TensorDict, tick_s: float) -> tuple[TensorDict | None, TensorDict]:
        """The macro as ``MacroDiscrete.encode`` finds it; its duration is how long its inputs were down within the
        observed tick (a hold through the whole tick reads as the tick; the next tick's action continues it)."""
        pressed = {e.input for e in observed.events if e.value > 0}
        found = self.macro.encode_pressed(pressed)
        if found is None:
            return None, state
        down: dict[str, float] = {}
        spans: list[float] = []
        for e in sorted(observed.events, key=lambda e: e.at):
            if e.value > 0:
                down.setdefault(e.input, e.at)
            elif e.input in down:
                spans.append(e.at - down.pop(e.input))
        spans += [tick_s - at for at in down.values()]
        return self._action(int(found["index"]), max(spans, default=tick_s)), state

    def encode_pressed(
        self,
        pressed: set[str] | frozenset[str],
        previous: set[str] | frozenset[str] = frozenset(),
        tick_s: float | None = None,
    ) -> TensorDict | None:
        """Per-tick pressed sets (the demo recorder, 03 §6): the macro after cleaning, held for the whole tick."""
        if tick_s is None:
            raise ValueError("Parameterized.encode_pressed needs tick_s, the duration of a tick-long hold")
        found = self.macro.encode_pressed(pressed, previous)
        return None if found is None else self._action(int(found["index"]), tick_s)

    def _action(self, i: int, duration: float) -> TensorDict:
        d = torch.full((len(self.table),), float(duration), dtype=torch.float64).clamp(self.low, self.high)
        return TensorDict({"type": torch.tensor(i), "duration": d.float()}, batch_size=[])


class BinnedParameterized(Parameterized):
    """``Parameterized`` with durations from a fixed list (02 §4): ``action/type: Categorical(N)`` and
    ``action/duration_bin: Categorical(K)``, an index into ``durations`` (seconds, each clamped to the range of
    the chosen type). Every field is categorical, so a policy can use two categorical heads (or a conditional
    one)."""

    def __init__(
        self,
        macros: Sequence[str],
        durations: Sequence[float] = (0.1, 0.25, 0.5),
        tap_s: float | None = None,
        clean: Sequence[str] = ("opposite_directions", "aim_without_use"),
    ) -> None:
        if not durations or min(durations) < 0:
            raise ValueError("BinnedParameterized: durations must be a non-empty list of seconds >= 0")
        self.durations = [float(d) for d in durations]
        super().__init__(macros, low=min(self.durations), high=max(self.durations), tap_s=tap_s, clean=clean)

    def _action_spec(self, n: int) -> Composite:
        return Composite(type=Categorical(n), duration_bin=Categorical(len(self.durations)))

    def _duration(self, action: TensorDict, i: int) -> float:
        b = int(action.get("duration_bin").reshape(-1)[0])
        if not 0 <= b < len(self.durations):
            raise ValueError(f"duration bin {b} outside [0, {len(self.durations)})")
        return min(max(self.durations[b], float(self.low[i])), float(self.high[i]))

    def _action(self, i: int, duration: float) -> TensorDict:
        b = min(range(len(self.durations)), key=lambda j: abs(self.durations[j] - duration))
        return TensorDict({"type": torch.tensor(i), "duration_bin": torch.tensor(b)}, batch_size=[])
