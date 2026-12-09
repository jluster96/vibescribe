"""Where downloaded models are kept, and where to look for ones downloaded before."""

from __future__ import annotations

import os
from pathlib import Path

from vibescribe.paths import app_data_dir, store_python_data_dirs

# Keep Hugging Face quiet and private: no telemetry, and no progress bars,
# which crash when there's no console (pythonw / the packaged app).
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def models_dir() -> Path:
    path = app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_roots() -> list[Path]:
    """Folders to look in for already-downloaded models, preferred first.

    Includes folders a Microsoft Store Python run may have downloaded into, so
    switching Python installs doesn't mean downloading models again.
    """
    roots = [models_dir()]
    roots += [d / "models" for d in store_python_data_dirs() if (d / "models").is_dir()]
    return list(dict.fromkeys(roots))
