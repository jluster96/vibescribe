"""The parts of the Settings window that don't need a display."""

import pytest

pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")

from vibescribe.settings import Settings  # noqa: E402
from vibescribe.ui.settings_dialog import (  # noqa: E402
    gpu_status,
    model_hint,
    model_status,
    section_ids,
)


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


def test_gpu_status():
    running = "Running on the GPU (float16)."
    thing = "NVIDIA's GPU libraries"
    assert gpu_status(running, downloading=None, note=None, thing=thing) == running
    assert gpu_status(running, downloading=0.404, note=None, thing=thing) == (
        "Downloading NVIDIA's GPU libraries… 40%"
    )
    assert gpu_status(running, 0.5, None, "the Apple Silicon engine") == (
        "Downloading the Apple Silicon engine… 50%"
    )
    no_gpu = "No NVIDIA GPU was found, so VibeScribe runs on the CPU."
    assert gpu_status("Running on the CPU.", downloading=None, note=no_gpu, thing=thing) == no_gpu
