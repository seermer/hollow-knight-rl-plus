"""ModConnection against a fake mod server speaking the wire protocol (mods/HKRLBridge/protocol/PROTOCOL.md)."""

import json
import socket
import struct
import threading
import time

import pytest

from hollow_knight_rl_plus.envs.hk.mod import ModConnection, ModError


class FakeMod:
    """Loopback server: answers hello/query/echo, pushes signals on request, errors on 'fail'."""

    def __init__(self):
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.received: list[dict] = []
        self.conn: socket.socket | None = None
        threading.Thread(target=self._serve, daemon=True).start()

    def _send(self, msg):
        body = json.dumps(msg).encode()
        self.conn.sendall(struct.pack("<i", len(body)) + body)

    def _recv(self):
        hdr = self.conn.recv(4, socket.MSG_WAITALL)
        if len(hdr) < 4:
            return None
        (n,) = struct.unpack("<i", hdr)
        return json.loads(self.conn.recv(n, socket.MSG_WAITALL))

    def _serve(self):
        self.conn, _ = self.srv.accept()
        try:
            self._loop()
        except OSError:  # a test closed the connection on purpose
            pass

    def _loop(self):
        stamp = {"frame": 7, "qpc": time.perf_counter(), "ut": 1.0}
        while (m := self._recv()) is not None:
            self.received.append(m)
            t = m["type"]
            if t == "ping":
                self._send({"type": "pong", "re": m["id"], **stamp})
            elif t == "hello":
                self._send({"type": "hello", "re": m["id"], "roles": [r for r in m["roles"] if r != "nope"], **stamp})
            elif t == "fail":
                self._send({"type": "error", "reason": "boom", "re": m["id"], **stamp})
            elif t == "burst":
                for i in range(m["n"]):
                    self._send({"type": "signals", "i": i, **stamp})
                self._send({"type": "event", "name": "hero_died", **stamp})
                self._send({"type": "burst", "re": m["id"], **stamp})
            elif t == "bye":
                break
            else:
                self._send({"type": t, "re": m["id"], "echo": m, **stamp})

    def close(self):
        self.srv.close()


@pytest.fixture
def fake():
    f = FakeMod()
    yield f
    f.close()


def test_handshake_requests_and_errors(fake):
    with ModConnection(port=fake.port) as mod:
        hello = mod.open(["input", "signals"], {"mute": True})
        assert hello["roles"] == ["input", "signals"]
        assert fake.received[0]["protocol"] and fake.received[0]["options"] == {"mute": True}
        rep = mod.request({"type": "query", "x": 1})
        assert rep["echo"]["x"] == 1 and rep["frame"] == 7 and "rx" in rep
        with pytest.raises(ModError, match="boom"):
            mod.request({"type": "fail"})


def test_missing_role_fails_the_handshake(fake):
    with ModConnection(port=fake.port) as mod, pytest.raises(ModError, match="nope"):
        mod.open(["input", "nope"])


def test_pushed_messages_go_to_topic_streams_in_order(fake):
    with ModConnection(port=fake.port) as mod:
        sig, ev = mod.subscribe("signals"), mod.subscribe("event")
        mod.open([])
        mod.request({"type": "burst", "n": 50})  # the reply comes after the pushes
        assert [m["i"] for m in sig.drain()] == list(range(50))
        assert ev.get(timeout=1)["name"] == "hero_died"


def test_stream_is_bounded_and_counts_drops(fake):
    with ModConnection(port=fake.port) as mod:
        sig = mod.subscribe("signals", maxlen=10)
        mod.open([])
        mod.request({"type": "burst", "n": 25})
        assert [m["i"] for m in sig.drain()] == list(range(15, 25))
        assert mod.health().dropped == 15


def test_heartbeat_pongs_are_not_kept(fake):
    with ModConnection(port=fake.port, heartbeat_s=0.02) as mod:
        mod.open([])
        time.sleep(0.2)
        assert any(m["type"] == "ping" for m in fake.received)
        assert not mod._replies  # pongs are consumed, not stored as unclaimed replies
        assert mod.health().connected and mod.health().heartbeat_age_s < 0.5


def test_connection_loss_fails_waiting_requests(fake):
    mod = ModConnection(port=fake.port)
    mod.open([])
    fake.conn.close()
    with pytest.raises(ModError):
        mod.request({"type": "query"}, timeout=2)
    assert not mod.health().connected


def test_loopback_only():
    with pytest.raises(ValueError):
        ModConnection(host="192.168.1.10")
