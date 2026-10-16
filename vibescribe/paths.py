"""Filesystem locations: bundled assets and the per-user data folder."""

from __future__ import annotations

import os
import sys
from pathlib import Path, PureWindowsPath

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


def _store_python_appdata() -> Path | None:
    """Roaming AppData as seen from outside a Microsoft Store Python.

    Store Python runs as a packaged app, and Windows silently redirects its
    writes under %APPDATA% to %LOCALAPPDATA%\\Packages\\<family>\\LocalCache\\Roaming.
    Returns that real location, or None when not running on Store Python.
    """
    if sys.platform != "win32":
        return None
    install = PureWindowsPath(sys.base_prefix)
    if "WindowsApps" not in install.parts or "__" not in install.name:
        return None
    # e.g. PythonSoftwareFoundation.Python.3.12_3.12.2800.0_x64__qbz5n2kfra8p0
    name = install.name.split("_", 1)[0]
    publisher = install.name.rsplit("__", 1)[1]
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return local / "Packages" / f"{name}_{publisher}" / "LocalCache" / "Roaming"


def visible_app_data_dir() -> Path:
    """Where the data folder really is on disk, for showing to the user."""
    store_roaming = _store_python_appdata()
    if store_roaming is not None:
        return store_roaming / APP_NAME
    return app_data_dir()


def store_python_data_dirs() -> tuple[Path, ...]:
    """Data folders that Store Python versions of VibeScribe may have used."""
    if sys.platform != "win32":
        return ()
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    packages = local / "Packages"
    try:
        found = packages.glob("PythonSoftwareFoundation.Python.*")
        return tuple(p / "LocalCache" / "Roaming" / APP_NAME for p in found)
    except OSError:
        return ()
