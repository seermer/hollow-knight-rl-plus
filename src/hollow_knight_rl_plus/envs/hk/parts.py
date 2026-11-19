"""Mod-backed env parts: the input sink and the signal/event feed (spec 02 §3, §5.1; 08 §4)."""

from __future__ import annotations

import queue
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from ...core.specs import Binary, Composite, Meta, Unbounded
from ..base.inputs import InputCapabilities, InputReceipt, InputTimeline
from .mod import Message, ModConnection, ModError


class ModSocketSink:
    """Timelines go to the helper mod, which applies them through the game's own input layer; works unfocused
    and acknowledges the game frame that consumed each timeline (08 §4.1)."""

    capabilities = InputCapabilities(
        background_safe=True, axes=True, min_event_spacing_s=0.0, ack="consume", needs=("helper_mod",)
    )

    def __init__(self, mod: ModConnection) -> None:
        self.mod = mod
        self._sent: dict[int, float] = {}

    def open(self) -> None:
        pass

    def submit(self, timeline: InputTimeline) -> int:
        sid = self.mod.send({"type": "input.timeline", "events": timeline.to_wire()})
        self._sent[sid] = time.perf_counter()
        while len(self._sent) > 1024:  # receipts never asked for (e.g. after a fault)
            del self._sent[next(iter(self._sent))]
        return sid

    def receipt(self, id: int, timeout: float = 0.0) -> InputReceipt:
        t_sent = self._sent.get(id)
        try:
            rep = self.mod.reply(id, timeout) if timeout > 0 else self.mod.poll_reply(id)
        except ModError as e:
            self._sent.pop(id, None)
            return InputReceipt(id, "failed", t_sent, error=str(e))
        if rep is None:
            return InputReceipt(id, "dispatched", t_sent)
        self._sent.pop(id, None)
        status = rep.get("status", "failed")
        return InputReceipt(
            id,
            status if status in ("consumed", "failed", "superseded") else "failed",
            t_sent,
            rep.get("qpc") if status == "consumed" else None,
            rep.get("frame"),
            rep.get("error"),
        )

    def release_all(self) -> None:
        try:
            self.mod.send({"type": "input.release_all"}, expect_reply=False)
        except (ModError, OSError):
            pass  # the mod releases everything itself when the connection drops (08 §6)

    def close(self) -> None:
        self.release_all()


class ModFeed:
    """Signal snapshots (one per game frame) and events pushed by the mod, aligned by frame or by time.

    A snapshot stamped with frame F is the state that frame F renders. Events are kept until taken.
    """

    def __init__(self, mod: ModConnection, history: int = 600) -> None:
        self._sig = mod.subscribe("signals", maxlen=4096)
        self._ev = mod.subscribe("event", maxlen=16384)
        self.snaps: deque[Message] = deque(maxlen=history)
        self.events: list[Message] = []

    def _pull(self) -> None:
        self.snaps.extend(self._sig.drain())
        self.events.extend(self._ev.drain())

    def discard_before(self, frame: int) -> None:
        """Forget snapshots and events of frames before ``frame`` (e.g. those of the previous episode)."""
        self._pull()
        kept = [s for s in self.snaps if s["frame"] >= frame]
        self.snaps.clear()
        self.snaps.extend(kept)
        self.events = [e for e in self.events if e["frame"] >= frame]

    def at_frame(self, frame: int, timeout: float) -> Message:
        """The snapshot of ``frame`` (the mod sends one per frame). Only ``frame``'s own: pixels and signals must
        be one frame, so a later one instead raises ``ModError`` (the step faults)."""
        deadline = time.perf_counter() + timeout
        while True:
            self._pull()
            hits = [s for s in self.snaps if s["frame"] >= frame]
            if hits:
                same = [s for s in hits if s["frame"] == frame]
                if same:
                    return same[0]
                raise ModError(f"no signal snapshot for frame {frame}; the next is frame {hits[0]['frame']}")
            left = deadline - time.perf_counter()
            if left <= 0:
                raise ModError(f"no signal snapshot for frame {frame} within {timeout}s")
            try:
                self.snaps.append(self._sig.get(timeout=left))
            except queue.Empty:
                pass

    def before(self, t: float, timeout: float) -> Message:
        """The newest snapshot sent at or before ``t`` (perf_counter seconds)."""
        deadline = time.perf_counter() + timeout
        while True:
            self._pull()
            older = [s for s in self.snaps if s["qpc"] <= t]
            if older:
                return older[-1]
            if time.perf_counter() > deadline:
                raise ModError(f"no signal snapshot before t={t:.4f} within {timeout}s")
            time.sleep(0.002)

    def pressed_between(self, after_frame: int, upto_frame: int) -> set[str]:
        """Logical inputs the game read as pressed in any frame in ``(after_frame, upto_frame]`` (protocol 0.2.0
        ``input``): what was pressed during one tick, by the player or by the mod."""
        self._pull()
        out: set[str] = set()
        for s in self.snaps:
            if after_frame < s["frame"] <= upto_frame:
                out.update(s.get("input") or ())
        return out

    def take_events(self, upto_frame: int | None = None, upto_t: float | None = None) -> list[Message]:
        self._pull()
        keep, out = [], []
        for e in self.events:
            late = (upto_frame is not None and e["frame"] > upto_frame) or (upto_t is not None and e["qpc"] > upto_t)
            (keep if late else out).append(e)
        self.events = keep
        return out


# ---- what the env writes from the feed ----------------------------------------------------------------

HERO_FIELDS = ("hp", "hp_max", "hp_blue", "mp", "mp_reserve", "x", "y", "vx", "vy")
BOSS_FIELDS = ("hp", "hp_max", "hp_frac", "alive")
AMOUNT_EVENTS = ("hero_damage", "boss_damage")
FLAG_EVENTS = ("hero_died", "boss_killed")


def signals_spec() -> Composite:
    mod = Meta(provenance="mod", privileged=True)
    spec = Composite()
    for f in HERO_FIELDS:
        spec = spec.set(("signals", "hero", f), Unbounded((), torch.float32, meta=mod))
    for f in BOSS_FIELDS:
        spec = spec.set(("signals", "boss", f), Unbounded((), torch.float32, meta=mod))
    for f in AMOUNT_EVENTS:
        spec = spec.set(("events", f), Unbounded((), torch.float32, meta=mod))
    for f in FLAG_EVENTS:
        spec = spec.set(("events", f), Binary(meta=mod))
    return spec.set(("signals", "clock", "t"), Unbounded((), torch.float32, meta=Meta(provenance="clock", unit="s")))


@dataclass
class BossTracker:
    """The fight's bosses (from ``reset.ready``) and their health, from snapshots and events."""

    hp: dict[int, float] = field(default_factory=dict)
    hp_max: float = 0.0
    killed: bool = False

    @classmethod
    def from_ready(cls, bosses: list[dict]) -> BossTracker:
        hp = {int(b["id"]): float(b["hp"]) for b in bosses}
        return cls(hp, sum(hp.values()))

    @property
    def frac(self) -> float:
        return sum(self.hp.values()) / self.hp_max if self.hp_max > 0 else 0.0

    def update(self, snap: Message, events: list[Message]) -> dict[str, float]:
        """Values for this tick: ``signals/boss/*`` and ``events/boss_*``."""
        for e in snap.get("enemies") or []:
            if int(e["id"]) in self.hp:
                self.hp[int(e["id"])] = max(0.0, float(e["hp"]))
        damage = 0.0
        for e in events:
            eid = int(e.get("id", -1))
            if eid not in self.hp:
                continue
            if e["name"] == "enemy_hit":
                damage += float(e["damage"])
                self.hp[eid] = max(0.0, float(e["hp"]))
            elif e["name"] == "enemy_died":
                self.hp[eid] = 0.0
        alive = sum(h > 0 for h in self.hp.values())
        killed_now = bool(self.hp) and alive == 0 and not self.killed
        self.killed = self.killed or killed_now
        total = sum(self.hp.values())
        return {
            "hp": total,
            "hp_max": self.hp_max,
            "hp_frac": total / self.hp_max if self.hp_max > 0 else 0.0,
            "alive": float(alive),
            "boss_damage": damage,
            "boss_killed": float(killed_now),
        }


def hero_values(snap: Message) -> dict[str, float] | None:
    hero = snap.get("hero")
    return None if not hero else {f: float(hero.get(f, 0.0) or 0.0) for f in HERO_FIELDS}


def hero_events(events: list[Message]) -> dict[str, float]:
    dmg = sum(float(e.get("amount", 0)) for e in events if e["name"] == "hero_damaged")
    # Godhome fights never call HeroController.Die; a hit that leaves no health is the death (M2 finding)
    died = any(
        e["name"] == "hero_died"
        or (e["name"] == "hero_damaged" and float(e.get("hp", 1)) + float(e.get("hp_blue", 0)) <= 0)
        for e in events
    )
    return {"hero_damage": dmg, "hero_died": float(died)}
