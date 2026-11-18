"""Action codecs: agent action ⇄ input timeline (spec 02 §4)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict

from ...core.specs import Categorical, Composite
from .inputs import LOGICAL_INPUTS, InputCapabilities, InputEvent, InputTimeline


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
        self, pressed: set[str] | frozenset[str], previous: set[str] | frozenset[str] = frozenset()
    ) -> TensorDict | None:
        """The macro for one tick's pressed inputs after cleaning, or None if no macro has that set."""
        cleaned = self.clean(pressed, previous)
        for i, (hold, tap) in enumerate(self.table):
            if set(hold) | set(tap) == cleaned:
                return TensorDict({"index": torch.tensor(i)}, batch_size=[])
        return None
