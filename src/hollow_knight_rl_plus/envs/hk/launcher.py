"""Start and stop the game for RL runs without touching the user's own setup.

- Doorstop is pointed at the isolated BepInEx tree (``install.Layout``), so only the helper mod loads.
- The game's settings live in the registry (Unity PlayerPrefs). Window size arguments and in-game changes
  would persist there and change the user's next normal launch, so the key is exported before launch and
  restored after the game exits. A leftover export from a crashed run is restored first.
- Saves are redirected by the mod itself (``HKRL_SAVE_DIR``).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from hollow_knight_rl_plus.envs.hk.install import Layout

REG_KEY = r"HKCU\Software\Team Cherry\Hollow Knight"
STEAM_APP_ID = "367520"
SW_SHOWNOACTIVATE = 4  # ask for the window to open without taking focus
_user32 = ctypes.WinDLL("user32", use_last_error=True)


@dataclass
class LaunchOptions:
    port: int = 47100
    width: int = 1280
    height: int = 720
    extra_args: tuple[str, ...] = ()


class GameLauncher:
    def __init__(self, layout: Layout, options: LaunchOptions | None = None):
        self.layout = layout
        self.options = options or LaunchOptions()
        self.proc: subprocess.Popen | None = None
        self._backup = layout.root / "registry_backup.reg"

    # ---- registry -----------------------------------------------------------------------------------

    def _backup_registry(self) -> None:
        if self._backup.exists():  # a previous run did not restore; its export is the user's real state
            self._restore_registry()
        subprocess.run(["reg", "export", REG_KEY, str(self._backup), "/y"], check=True, capture_output=True)

    def _restore_registry(self) -> None:
        if not self._backup.exists():
            return
        subprocess.run(["reg", "delete", REG_KEY, "/f"], capture_output=True, check=False)  # may not exist yet
        subprocess.run(["reg", "import", str(self._backup)], check=True, capture_output=True)
        self._backup.unlink()

    # ---- process ------------------------------------------------------------------------------------

    def start(self) -> subprocess.Popen:
        if self.proc is not None and self.proc.poll() is None:
            return self.proc
        if not self.layout.preloader.exists():
            raise FileNotFoundError(f"isolated BepInEx tree missing ({self.layout.preloader}); run the installer")
        self._backup_registry()
        o = self.options
        args = [
            str(self.layout.exe),
            "--doorstop-enabled", "true",
            "--doorstop-target-assembly", str(self.layout.preloader),
            "-screen-fullscreen", "0",
            "-screen-width", str(o.width),
            "-screen-height", str(o.height),
            *o.extra_args,
        ]  # fmt: skip
        env = {
            **os.environ,
            "HKRL_PORT": str(o.port),
            "HKRL_SAVE_DIR": str(self.layout.save_dir),
            # What the Steam client sets for games it starts; without it the game relaunches itself through
            # Steam and loses these arguments. The Steam client must be running (ownership is still checked).
            "SteamAppId": STEAM_APP_ID,
            "SteamGameId": STEAM_APP_ID,
        }
        si = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=SW_SHOWNOACTIVATE)
        self.proc = subprocess.Popen(args, cwd=self.layout.game_dir, env=env, startupinfo=si)
        return self.proc

    def stop(self, timeout: float = 15.0) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                hwnd = self.window()
                if hwnd:
                    _user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE: let the game shut down cleanly
                try:
                    self.proc.wait(timeout)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(5)
        finally:
            self.proc = None
            self._restore_registry()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ---- window -------------------------------------------------------------------------------------

    def window(self, timeout: float = 0.0) -> int | None:
        """Top-level Unity window of the game process, or None."""
        if self.proc is None:
            return None
        deadline = time.perf_counter() + timeout
        while True:
            hwnd = find_window(self.proc.pid)
            if hwnd or time.perf_counter() >= deadline:
                return hwnd
            time.sleep(0.2)

    def send_to_back(self, timeout: float = 30.0) -> int | None:
        """Moves the game window to the bottom of the z-order without activating it, so it does not cover the
        user's windows. Capture (WGC) still sees it; it must not be minimised."""
        hwnd = self.window(timeout)
        if hwnd:
            _user32.SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        return hwnd


HWND_BOTTOM, SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 1, 0x0001, 0x0002, 0x0010
_user32.SetWindowPos.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
]


def find_window(pid: int | None = None, title: str = "Hollow Knight") -> int | None:
    """The game's Unity window: of process ``pid``, or (``pid=None``) the first one titled ``title``."""
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        owner = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if pid is None:
            text = ctypes.create_unicode_buffer(128)
            _user32.GetWindowTextW(hwnd, text, 128)
            mine = text.value == title
        else:
            mine = owner.value == pid
        if mine and _user32.IsWindowVisible(hwnd):
            cls = ctypes.create_unicode_buffer(64)
            _user32.GetClassNameW(hwnd, cls, 64)
            if cls.value == "UnityWndClass":
                found.append(hwnd)
                return False
        return True

    _user32.EnumWindows(cb, 0)
    return found[0] if found else None


def restore_in_background(hwnd: int) -> None:
    """Un-minimises the window without activating it, then puts it at the bottom of the z-order."""
    if _user32.IsIconic(hwnd):
        _user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
    _user32.SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


def bring_to_front(hwnd: int) -> None:
    """Restores and activates the window, for a person who is about to play (demonstrations only: training never
    takes focus). Windows lets only the foreground thread hand focus over, so this joins its input queue briefly."""
    if _user32.IsIconic(hwnd):
        _user32.ShowWindow(hwnd, SW_RESTORE)
    fg = _user32.GetForegroundWindow()
    fg_thread = _user32.GetWindowThreadProcessId(fg, None) if fg else 0
    me = ctypes.windll.kernel32.GetCurrentThreadId()
    attached = bool(fg_thread and fg_thread != me and _user32.AttachThreadInput(me, fg_thread, True))
    try:
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            _user32.AttachThreadInput(me, fg_thread, False)


SW_RESTORE = 9


def log_tail(layout: Layout, n: int = 40) -> str:
    p: Path = layout.log
    return "\n".join(p.read_text("utf-8", errors="replace").splitlines()[-n:]) if p.exists() else "(no log)"
