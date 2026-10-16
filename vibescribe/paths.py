"""Filesystem locations: bundled assets and the per-user data folder."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "VibeScribe"

# Assets ship inside the package, so this works from a source checkout, a pip
# install, and a PyInstaller build (which places modules under sys._MEIPASS).
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def asset(name: str) -> Path:
    return ASSETS_DIR / name


def app_data_dir() -> Path:
    """Per-user folder for settings and logs (created on demand)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        path = base / APP_NAME
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        path = base / APP_NAME.lower()
    path.mkdir(parents=True, exist_ok=True)
    return path
