"""Build the helper mod and lay out the isolated BepInEx tree that RL launches use.

RL launches never load the user's own BepInEx plugins (which may draw on screen) and never touch their
saves. They start the game with Doorstop pointed at a separate tree, ``<game>/HKRL/BepInEx``, holding a
copy of the installed BepInEx core plus only our plugin. Normal launches (Steam) are unaffected.

    python -m hollow_knight_rl_plus.envs.hk.install [--game-dir DIR]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import winreg
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
MOD_PROJECT = REPO / "mods" / "HKRLBridge"
STEAM_APP_DIR = "Hollow Knight"


@dataclass(frozen=True)
class Layout:
    game_dir: Path

    @property
    def exe(self) -> Path:
        return self.game_dir / "hollow_knight.exe"

    @property
    def root(self) -> Path:  # the isolated tree
        return self.game_dir / "HKRL" / "BepInEx"

    @property
    def preloader(self) -> Path:
        return self.root / "core" / "BepInEx.Preloader.dll"

    @property
    def plugin_dir(self) -> Path:
        return self.root / "plugins" / "HKRLBridge"

    @property
    def save_dir(self) -> Path:
        return self.root / "hkrl_saves"

    @property
    def log(self) -> Path:
        return self.root / "LogOutput.log"


def find_game_dir() -> Path:
    """The Steam install of Hollow Knight, from the registry and the Steam library list."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
        steam = Path(winreg.QueryValueEx(k, "SteamPath")[0])
    libraries = [steam]
    vdf = steam / "steamapps" / "libraryfolders.vdf"
    if vdf.exists():
        libraries += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text("utf-8"))]
    for lib in libraries:
        cand = lib / "steamapps" / "common" / STEAM_APP_DIR
        if (cand / "hollow_knight.exe").exists():
            return cand
    raise FileNotFoundError("Hollow Knight not found in any Steam library; pass --game-dir")


def find_dotnet() -> str:
    found = shutil.which("dotnet")
    default = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "dotnet" / "dotnet.exe"
    if found:
        return found
    if default.exists():
        return str(default)
    raise FileNotFoundError("the .NET SDK (dotnet) is needed to build the helper mod")


def build_mod(game_dir: Path) -> Path:
    cmd = [find_dotnet(), "build", str(MOD_PROJECT), "-c", "Release", "-v", "q", "-nologo", f"-p:HKGameDir={game_dir}"]
    subprocess.run(cmd, check=True, env={**os.environ, "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1"})
    dll = MOD_PROJECT / "bin" / "Release" / "netstandard2.1" / "HKRLBridge.dll"
    if not dll.exists():
        raise FileNotFoundError(dll)
    return dll


def install(game_dir: Path, *, build: bool = True) -> Layout:
    layout = Layout(game_dir)
    core = game_dir / "BepInEx" / "core"
    if not (core / "BepInEx.Preloader.dll").exists():
        raise FileNotFoundError(f"BepInEx 5 is not installed in {game_dir} (expected {core})")
    dll = build_mod(game_dir) if build else MOD_PROJECT / "bin" / "Release" / "netstandard2.1" / "HKRLBridge.dll"
    shutil.copytree(core, layout.root / "core", dirs_exist_ok=True)
    layout.plugin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dll, layout.plugin_dir / dll.name)
    layout.save_dir.mkdir(parents=True, exist_ok=True)
    return layout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game-dir", type=Path, default=None)
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args(argv)
    layout = install(args.game_dir or find_game_dir(), build=not args.no_build)
    print(f"installed {layout.plugin_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
