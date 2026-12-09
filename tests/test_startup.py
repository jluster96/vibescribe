import plistlib
from pathlib import Path

import pytest

from vibescribe import startup


class FakeKey:
    def __init__(self, store, path):
        self.store, self.path = store, path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWinreg:
    """Just enough of winreg, over a dict of {key path: {name: value}}."""

    HKEY_CURRENT_USER = "HKCU"
    REG_SZ = 1
    KEY_SET_VALUE = 2

    def __init__(self):
        self.keys: dict[str, dict] = {}

    def OpenKey(self, _root, path, *_args):  # noqa: N802
        if path not in self.keys:
            raise FileNotFoundError(path)
        return FakeKey(self.keys, path)

    def CreateKey(self, _root, path):  # noqa: N802
        self.keys.setdefault(path, {})
        return FakeKey(self.keys, path)

    def QueryValueEx(self, key, name):  # noqa: N802
        if name not in self.keys[key.path]:
            raise FileNotFoundError(name)
        return self.keys[key.path][name], self.REG_SZ

    def SetValueEx(self, key, name, _reserved, _kind, value):  # noqa: N802
        self.keys[key.path][name] = value

    def DeleteValue(self, key, name):  # noqa: N802
        if name not in self.keys[key.path]:
            raise FileNotFoundError(name)
        del self.keys[key.path][name]


@pytest.fixture
def reg(monkeypatch):
    fake = FakeWinreg()
    monkeypatch.setattr(startup, "_winreg", lambda: fake)
    return fake


EXE = [r"C:\Program Files\VibeScribe\VibeScribe.exe"]


class TestWindows:
    def test_on_and_off(self, reg):
        assert not startup.is_enabled("win32")
        startup.set_enabled(True, EXE, platform="win32")
        assert startup.is_enabled("win32")
        value = reg.keys[startup.RUN_KEY]["VibeScribe"]
        assert value == r'"C:\Program Files\VibeScribe\VibeScribe.exe"'
        startup.set_enabled(False, EXE, platform="win32")
        assert not startup.is_enabled("win32")
        startup.set_enabled(False, EXE, platform="win32")  # already off: no error

    def test_turned_off_in_task_manager(self, reg):
        startup.set_enabled(True, EXE, platform="win32")
        reg.keys[startup.APPROVED_KEY] = {"VibeScribe": bytes([3]) + bytes(11)}
        assert not startup.is_enabled("win32")
        reg.keys[startup.APPROVED_KEY]["VibeScribe"] = bytes([2]) + bytes(11)
        assert startup.is_enabled("win32")
        # Turning it on here clears Task Manager's "Disabled".
        reg.keys[startup.APPROVED_KEY]["VibeScribe"] = bytes([3]) + bytes(11)
        startup.set_enabled(True, EXE, platform="win32")
        assert startup.is_enabled("win32")

    def test_refresh_points_at_this_copy(self, reg):
        assert not startup.refresh(EXE, platform="win32")  # off: left off
        assert startup.RUN_KEY not in reg.keys or not reg.keys[startup.RUN_KEY]
        startup.set_enabled(True, [r"C:\Users\me\Downloads\VibeScribe.exe"], platform="win32")
        assert startup.refresh(EXE, platform="win32")
        assert reg.keys[startup.RUN_KEY]["VibeScribe"] == startup.windows_command_line(EXE)
        assert not startup.refresh(EXE, platform="win32")  # already right


class TestMac:
    APP = ["/Applications/VibeScribe.app/Contents/MacOS/VibeScribe"]

    @pytest.fixture(autouse=True)
    def status(self, monkeypatch):
        """macOS's own status for the agent, None as before macOS 13."""
        state = {"status": None}
        monkeypatch.setattr(startup, "_mac_login_item_status", lambda path: state["status"])
        return state

    def test_switched_off_in_system_settings_reads_as_off(self, tmp_path, status):
        startup.set_enabled(True, self.APP, platform="darwin", agents_dir=tmp_path)
        status["status"] = startup.MAC_REQUIRES_APPROVAL
        assert not startup.is_enabled("darwin", tmp_path)
        for other in (0, 1, 3):  # not registered yet (until the next login), on, not found
            status["status"] = other
            assert startup.is_enabled("darwin", tmp_path)

    def test_on_and_off(self, tmp_path):
        agents = tmp_path / "LaunchAgents"
        assert not startup.is_enabled("darwin", agents)
        startup.set_enabled(True, self.APP, platform="darwin", agents_dir=agents)
        assert startup.is_enabled("darwin", agents)
        data = plistlib.loads(startup.plist_path(agents).read_bytes())
        assert data["Label"] == startup.BUNDLE_ID
        assert data["ProgramArguments"] == self.APP
        assert data["RunAtLoad"] is True
        startup.set_enabled(False, self.APP, platform="darwin", agents_dir=agents)
        assert not startup.is_enabled("darwin", agents)
        assert not startup.plist_path(agents).exists()

    def test_refresh_after_the_app_moved(self, tmp_path):
        old = ["/Users/me/Downloads/VibeScribe.app/Contents/MacOS/VibeScribe"]
        startup.set_enabled(True, old, platform="darwin", agents_dir=tmp_path)
        assert startup.refresh(self.APP, platform="darwin", agents_dir=tmp_path)
        data = plistlib.loads(startup.plist_path(tmp_path).read_bytes())
        assert data["ProgramArguments"] == self.APP

    def test_a_broken_plist_reads_as_off(self, tmp_path):
        startup.plist_path(tmp_path).write_bytes(b"not a plist")
        assert not startup.is_enabled("darwin", tmp_path)


def test_supported_platforms():
    assert startup.is_supported("win32")
    assert startup.is_supported("darwin")
    assert not startup.is_supported("linux")
    assert not startup.is_enabled("linux")


def test_launch_command(tmp_path):
    assert startup.launch_command(True, "/x/VibeScribe", "darwin") == ["/x/VibeScribe"]
    command = startup.launch_command(False, "/venv/bin/python", "darwin", Path("/src/vibe"))
    assert command[:2] == ["/venv/bin/python", "-c"]
    # The checkout goes on the import path: at login nothing starts in it.
    assert f"sys.path.insert(0, {str(Path('/src/vibe'))!r})" in command[2]
    python = tmp_path / "python.exe"
    (tmp_path / "pythonw.exe").write_bytes(b"")
    # From source on Windows: pythonw, so no console window opens at login.
    assert startup.launch_command(False, str(python), "win32")[0] == str(tmp_path / "pythonw.exe")


def test_from_source_it_starts_from_any_folder(tmp_path):
    # Run the command as login would: in another folder, with the package not
    # importable from there. It must get as far as importing VibeScribe.
    import subprocess
    import sys

    command = startup.launch_command(False, sys.executable, "linux")
    code = command[2].split("import runpy")[0] + "print(__import__('vibescribe').__name__)"
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.stdout.strip() == "vibescribe", done.stderr


def test_windows_command_line_quotes_paths_with_spaces():
    assert startup.windows_command_line([r"C:\a b\pythonw.exe", "-m", "vibescribe"]) == (
        r'"C:\a b\pythonw.exe" -m vibescribe'
    )
