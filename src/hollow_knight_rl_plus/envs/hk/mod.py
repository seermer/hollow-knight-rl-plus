"""Client side of the helper-mod protocol (08 §2-3; wire format in mods/HKRLBridge/protocol/PROTOCOL.md).

One ``ModConnection`` per env. Messages are length-prefixed JSON objects over loopback TCP. Requests carry an
``id``; the mod answers with ``re = id``. Messages without ``re`` (signal snapshots, events) are pushed to
topic streams. Every message from the mod carries the game frame counter (``frame``), the game's unscaled
time (``ut``) and a QueryPerformanceCounter timestamp in seconds (``qpc``), which is the same clock as
``time.perf_counter()`` on Windows, so mod messages, captured frames and Python events share one time base.
"""

from __future__ import annotations

import itertools
import json
import queue
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Self

PROTOCOL_VERSION = "0.4.0"
MAX_MESSAGE_BYTES = 16 << 20
MAX_UNCLAIMED = 4096  # replies kept for later claiming; older ones are dropped

Message = dict[str, Any]


class ModError(RuntimeError):
    """The mod answered a request with an error, or the connection failed."""


@dataclass
class ConnHealth:
    connected: bool
    heartbeat_age_s: float
    dropped: int
    error: str | None = None


@dataclass
class Stream:
    """Pushed messages of one topic, oldest first. Bounded: the oldest are dropped (and counted) when full."""

    maxlen: int = 100_000
    _q: deque[Message] = field(default_factory=deque)
    _cv: threading.Condition = field(default_factory=threading.Condition)
    dropped: int = 0

    def put(self, msg: Message) -> None:
        with self._cv:
            if len(self._q) >= self.maxlen:
                self._q.popleft()
                self.dropped += 1
            self._q.append(msg)
            self._cv.notify_all()

    def get(self, timeout: float | None = None) -> Message:
        with self._cv:
            if not self._cv.wait_for(lambda: self._q, timeout):
                raise queue.Empty
            return self._q.popleft()

    def drain(self) -> list[Message]:
        with self._cv:
            items = list(self._q)
            self._q.clear()
            return items

    def wait_for(self, pred, timeout: float) -> Message:
        """Pops messages until one satisfies ``pred``; the skipped ones are discarded."""
        deadline = time.perf_counter() + timeout
        while True:
            msg = self.get(timeout=max(0.0, deadline - time.perf_counter()))
            if pred(msg):
                return msg


class ModConnection:
    def __init__(self, host: str = "127.0.0.1", port: int = 47100, *, heartbeat_s: float = 1.0):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the helper mod protocol is loopback-only")
        self.host, self.port, self.heartbeat_s = host, port, heartbeat_s
        self._sock: socket.socket | None = None
        self._ids = itertools.count(1)
        self._send_lock = threading.Lock()
        self._replies: dict[int, Message] = {}  # unclaimed replies; the oldest go past MAX_UNCLAIMED
        self._unwanted: set[int] = set()  # ids whose reply nobody will claim (fire-and-forget, timed out)
        self._reply_cv = threading.Condition()
        self._streams: dict[str, Stream] = {}
        self._last_rx = 0.0
        self._error: str | None = None
        self._stop = threading.Event()
        self.hello: Message | None = None

    # ---- lifecycle ----------------------------------------------------------------------------------

    def connect(self, timeout: float = 60.0) -> None:
        """Waits for the mod's listener (the game may still be starting)."""
        deadline = time.perf_counter() + timeout
        while True:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2.0)
                break
            except OSError:
                if time.perf_counter() > deadline:
                    raise ModError(f"no helper mod listening on {self.host}:{self.port}") from None
                time.sleep(0.25)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        self._sock = sock
        self._stop.clear()
        self._last_rx = time.perf_counter()
        threading.Thread(target=self._read_loop, name="hkrl-mod-read", daemon=True).start()
        threading.Thread(target=self._heartbeat_loop, name="hkrl-mod-heartbeat", daemon=True).start()

    def open(self, roles: list[str], options: dict[str, Any] | None = None, timeout: float = 60.0) -> Message:
        """Connects and performs the handshake; fails if the mod does not enable every requested role."""
        if self._sock is None:
            self.connect(timeout)
        hello = self.request({"type": "hello", "protocol": PROTOCOL_VERSION, "roles": roles, "options": options or {}})
        missing = set(roles) - set(hello.get("roles", []))
        if missing:
            raise ModError(f"mod did not enable roles {sorted(missing)}")
        self.hello = hello
        return hello

    def close(self) -> None:
        if self._sock is None:
            return
        try:
            self.send({"type": "bye"})
        except OSError:
            pass
        self._stop.set()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()
        self._sock = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- messaging ----------------------------------------------------------------------------------

    def send(self, msg: Message, expect_reply: bool = True) -> int:
        """Fire-and-forget; returns the message id (replies, if any, can be awaited with ``reply``). With
        ``expect_reply`` false a reply is dropped when it arrives."""
        if self._sock is None:
            raise ModError("not connected")
        msg = dict(msg)
        msg.setdefault("id", next(self._ids))
        if not expect_reply:
            with self._reply_cv:
                self._unwanted.add(msg["id"])
        body = json.dumps(msg, separators=(",", ":")).encode()
        try:
            with self._send_lock:
                self._sock.sendall(struct.pack("<i", len(body)) + body)
        except OSError as e:  # the mod closed the connection
            self._error = self._error or f"{type(e).__name__}: {e}"
            raise ModError(f"send failed: {self._error}") from e
        return msg["id"]

    def reply(self, msg_id: int, timeout: float = 5.0) -> Message:
        with self._reply_cv:
            if not self._reply_cv.wait_for(lambda: msg_id in self._replies or self._error is not None, timeout):
                self._unwanted.add(msg_id)  # a late reply is dropped
                raise ModError(f"no reply to message {msg_id} within {timeout}s")
            if msg_id not in self._replies:
                raise ModError(self._error or "connection lost")
            rep = self._replies.pop(msg_id)
        if rep.get("type") == "error":
            raise ModError(rep.get("reason", "unknown error"))
        return rep

    def poll_reply(self, msg_id: int) -> Message | None:
        with self._reply_cv:
            return self._replies.pop(msg_id, None)

    def request(self, msg: Message, timeout: float = 5.0) -> Message:
        return self.reply(self.send(msg), timeout)

    def subscribe(self, topic: str, maxlen: int = 100_000) -> Stream:
        """Stream of pushed messages whose ``type`` is ``topic`` (e.g. "signals", "event")."""
        return self._streams.setdefault(topic, Stream(maxlen=maxlen))

    def health(self) -> ConnHealth:
        return ConnHealth(
            connected=self._sock is not None and self._error is None,
            heartbeat_age_s=time.perf_counter() - self._last_rx,
            dropped=sum(s.dropped for s in self._streams.values()),
            error=self._error,
        )

    # ---- threads ------------------------------------------------------------------------------------

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        assert self._sock is not None
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("mod closed the connection")
            buf += chunk
        return bytes(buf)

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                (n,) = struct.unpack("<i", self._read_exact(4))
                if not 0 <= n <= MAX_MESSAGE_BYTES:
                    raise ConnectionError(f"bad message length {n}")
                msg = json.loads(self._read_exact(n))
                msg["rx"] = time.perf_counter()
                self._last_rx = msg["rx"]
                if msg.get("type") == "pong":
                    continue
                if "re" in msg and msg["re"] is not None:
                    with self._reply_cv:
                        if msg["re"] in self._unwanted:
                            self._unwanted.discard(msg["re"])
                        else:
                            self._replies[msg["re"]] = msg
                            while len(self._replies) > MAX_UNCLAIMED:  # never claimed (e.g. receipts not awaited)
                                del self._replies[next(iter(self._replies))]
                            self._reply_cv.notify_all()
                stream = self._streams.get(msg.get("type", ""))
                if stream is not None:
                    stream.put(msg)
        except (OSError, ConnectionError, ValueError) as e:
            if not self._stop.is_set():
                self._error = f"{type(e).__name__}: {e}"
                with self._reply_cv:
                    self._reply_cv.notify_all()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                self.send({"type": "ping"})
            except (OSError, ModError):
                return
