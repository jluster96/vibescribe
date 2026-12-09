"""Start at login: a Run entry in the registry on Windows, a LaunchAgent on macOS.

The OS keeps the real state, not settings.json, so Settings asks here each
time it opens: the user may also have turned it off in Task Manager or in
System Settings. Other systems aren't supported yet, and Settings hides the
switch there.
"""

from __future__ import annotations

import logging
import plistlib
import sys
from pathlib import Path

log = logging.getLogger(__name__)

APP_NAME = "VibeScribe"
# Matches the app bundle's identifier in VibeScribe.spec.
BUNDLE_ID = "io.github.jluster96.vibescribe"

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
# Where Windows records that a Run entry was turned off in Task Manager.
APPROVED_KEY = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"


def is_supported(platform: str = sys.platform) -> bool:
    return platform in ("win32", "darwin")


def launch_command(
    frozen: bool | None = None,
    executable: str | None = None,
    platform: str = sys.platform,
    source: Path | None = None,
) -> list[str]:
    """How to start this copy of VibeScribe: the packaged app, or Python running the package.

    From source, the folder the package is in (``source``, this checkout) goes
    on the import path first: at login nothing starts in that folder, and the
    package may not be installed in that Python (pip with requirements.txt).
    """
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    executable = executable or sys.executable
    if frozen:
        return [executable]
    if platform == "win32":
        # pythonw has no console window; it sits next to python.exe.
        windowless = Path(executable).with_name("pythonw.exe")
        if windowless.is_file():
            executable = str(windowless)
    source = source or Path(__file__).resolve().parent.parent
    code = (
        f"import sys; sys.path.insert(0, {str(source)!r}); "
        "import runpy; runpy.run_module('vibescribe', run_name='__main__', alter_sys=True)"
    )
    return [executable, "-c", code]


def windows_command_line(args: list[str]) -> str:
    """The Run value: each part quoted, since paths often have spaces."""
    return " ".join(f'"{_escape(a)}"' if " " in a or '"' in a or not a else a for a in args)


def _escape(arg: str) -> str:
    """A double quote in a quoted Windows argument is written \\"."""
    return arg.replace('"', '\\"')


# --- Windows ------------------------------------------------------------------


def _winreg():  # noqa: ANN202 - the winreg module, replaceable in tests
    import winreg

    return winreg


def _read_value(key_path: str, name: str) -> object | None:
    winreg = _winreg()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


def _windows_enabled() -> bool:
    if _read_value(RUN_KEY, APP_NAME) is None:
        return False
    approved = _read_value(APPROVED_KEY, APP_NAME)
    # The first byte is 2 (or an even number) when allowed, 3 (odd) when turned off.
    return not (isinstance(approved, bytes) and approved and approved[0] & 1)


def _windows_set(enabled: bool, command: list[str]) -> None:
    winreg = _winreg()
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
        if enabled:
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, windows_command_line(command))
        else:
            try:
                winreg.DeleteValue(key, APP_NAME)
            except FileNotFoundError:
                pass
    # Forget a "Disabled" from Task Manager, so turning it on here works.
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, APPROVED_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, APP_NAME)
    except OSError:
        pass


# --- macOS --------------------------------------------------------------------


def launch_agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def plist_path(agents_dir: Path | None = None) -> Path:
    return (agents_dir or launch_agents_dir()) / f"{BUNDLE_ID}.plist"


def plist_bytes(command: list[str]) -> bytes:
    """A LaunchAgent that starts VibeScribe once when the user logs in."""
    return plistlib.dumps(
        {
            "Label": BUNDLE_ID,
            "ProgramArguments": command,
            "RunAtLoad": True,
            "ProcessType": "Interactive",
        }
    )


def _mac_set(enabled: bool, command: list[str], agents_dir: Path | None = None) -> None:
    path = plist_path(agents_dir)
    if enabled:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(plist_bytes(command))
    else:
        path.unlink(missing_ok=True)


def _mac_command(agents_dir: Path | None = None) -> list[str] | None:
    try:
        data = plistlib.loads(plist_path(agents_dir).read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError):
        return None
    args = data.get("ProgramArguments") if isinstance(data, dict) else None
    return args if isinstance(args, list) else None


# What macOS 13+ reports for a LaunchAgent (SMAppService.Status).
MAC_REQUIRES_APPROVAL = 2  # switched off in System Settings > General > Login Items


def _mac_login_item_status(path: Path) -> int | None:
    """macOS's own status for our LaunchAgent, or None where it can't be read
    (before macOS 13, or without PyObjC's ServiceManagement)."""
    try:
        import objc
        from Foundation import NSURL

        bundle = {}
        objc.loadBundle(
            "ServiceManagement",
            bundle,
            bundle_path="/System/Library/Frameworks/ServiceManagement.framework",
        )
        service = bundle.get("SMAppService")
        if service is None:
            return None
        return int(service.statusForLegacyURL_(NSURL.fileURLWithPath_(str(path))))
    except Exception:
        log.debug("Couldn't read the login item's status", exc_info=True)
        return None


def mac_enabled(has_agent: bool, status: int | None) -> bool:
    """Whether the LaunchAgent runs at login: it's there and not switched off in
    System Settings. (A new one may not be registered until the next login, so
    only "switched off" counts against it.)"""
    return has_agent and status != MAC_REQUIRES_APPROVAL


def open_login_items() -> None:
    """Open System Settings at Login Items (macOS), where a switched-off item is turned on."""
    import subprocess

    subprocess.Popen(["open", "x-apple.systempreferences:com.apple.LoginItems-Settings.extension"])


# --- either -------------------------------------------------------------------


def is_enabled(platform: str = sys.platform, agents_dir: Path | None = None) -> bool:
    """Whether VibeScribe starts at login now, as the OS has it."""
    try:
        if platform == "win32":
            return _windows_enabled()
        if platform == "darwin":
            if _mac_command(agents_dir) is None:
                return False
            return mac_enabled(True, _mac_login_item_status(plist_path(agents_dir)))
    except Exception:
        log.warning("Couldn't check whether VibeScribe starts at login", exc_info=True)
    return False


def set_enabled(
    enabled: bool,
    command: list[str] | None = None,
    platform: str = sys.platform,
    agents_dir: Path | None = None,
) -> None:
    """Start VibeScribe at login, or stop doing so. Raises OSError if the OS refuses."""
    command = command or launch_command(platform=platform)
    if platform == "win32":
        _windows_set(enabled, command)
    elif platform == "darwin":
        _mac_set(enabled, command, agents_dir)


def refresh(
    command: list[str] | None = None,
    platform: str = sys.platform,
    agents_dir: Path | None = None,
) -> bool:
    """If start at login is on but points at another copy of the app, point it at this one.

    The app may have moved since it was turned on (from Downloads to
    Applications, say). Called at startup. Returns whether it rewrote the entry.
    """
    command = command or launch_command(platform=platform)
    try:
        if platform == "win32":
            current = _read_value(RUN_KEY, APP_NAME)
            if current is None or current == windows_command_line(command):
                return False
            with _winreg().CreateKey(_winreg().HKEY_CURRENT_USER, RUN_KEY) as key:
                _winreg().SetValueEx(
                    key, APP_NAME, 0, _winreg().REG_SZ, windows_command_line(command)
                )
            return True
        if platform == "darwin":
            current = _mac_command(agents_dir)
            if current is None or current == command:
                return False
            _mac_set(True, command, agents_dir)
            return True
    except Exception:
        log.warning("Couldn't update the start at login entry", exc_info=True)
    return False
