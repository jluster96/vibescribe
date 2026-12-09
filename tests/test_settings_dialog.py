"""The parts of the Settings window that don't need a display."""

import pytest

pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")

from vibescribe.settings import Settings  # noqa: E402
from vibescribe.ui.settings_dialog import model_hint, model_status, section_ids  # noqa: E402


def test_sections_per_platform():
    assert section_ids(speakers=True) == ["general", "recording", "calls", "transcription", "model"]
    # Calls need the speakers, which can only be recorded on Windows for now.
    assert section_ids(speakers=False) == ["general", "recording", "transcription", "model"]


def test_model_hint():
    assert model_hint(Settings(model="base", use_gpu=True), gpu=True) == "base · GPU"
    assert model_hint(Settings(model="small"), gpu=True) == "small · CPU"
    assert model_hint(Settings(model="small", use_gpu=True), gpu=False) == "small"  # macOS
    assert model_hint(Settings(engine="cloud"), gpu=True) == "Cloud API"


def test_model_status():
    assert model_status(downloaded=True, selected=True, downloading=False) == "In use"
    assert model_status(downloaded=True, selected=False, downloading=False) == "Downloaded"
    assert model_status(downloaded=False, selected=False, downloading=False) == "Not downloaded"
    assert model_status(False, True, downloading=False) == "Downloads when used"
    assert model_status(False, True, downloading=True) == "Downloading…"
