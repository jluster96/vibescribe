import sys
from pathlib import Path

from vibescribe import paths

STORE_PREFIX = (
    r"C:\Program Files\WindowsApps"
    r"\PythonSoftwareFoundation.Python.3.12_3.12.2800.0_x64__qbz5n2kfra8p0"
)


def test_store_python_redirect_location(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "base_prefix", STORE_PREFIX)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    expected = (
        tmp_path
        / "Packages"
        / "PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0"
        / "LocalCache"
        / "Roaming"
    )
    assert paths._store_python_appdata() == expected


def test_regular_python_is_not_redirected(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "base_prefix", r"C:\Users\me\AppData\Roaming\uv\python\cpython-3.12")
    assert paths._store_python_appdata() is None


def test_finds_store_data_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    pkg = tmp_path / "Packages" / "PythonSoftwareFoundation.Python.3.12_abc"
    pkg.mkdir(parents=True)
    assert paths.store_python_data_dirs() == (pkg / "LocalCache" / "Roaming" / "VibeScribe",)
    assert isinstance(paths.store_python_data_dirs()[0], Path)
