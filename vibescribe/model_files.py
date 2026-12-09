"""Where downloaded models are kept, and where to look for ones downloaded before."""

from __future__ import annotations

import os
import shutil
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


# --- downloaded Whisper models -------------------------------------------------
# faster-whisper downloads into the Hugging Face cache layout:
# <root>/models--<org>--<name>/snapshots/<revision>/model.bin, with the files
# themselves in blobs/ (on macOS and Linux the snapshot holds symlinks to them).


def cache_folder_name(repo: str) -> str:
    """The cache folder Hugging Face keeps a repo in: ``models--Systran--faster-whisper-base``."""
    return "models--" + repo.replace("/", "--")


def _is_complete(folder: Path) -> bool:
    """Whether a cache folder holds a whole model, not a download that stopped partway."""
    return any(folder.glob("snapshots/*/model.bin"))


def downloaded_folders(repo: str, roots: list[Path] | None = None) -> list[Path]:
    """Every complete copy of a model in the model folders, checked without loading it."""
    roots = model_roots() if roots is None else roots
    folders = (root / cache_folder_name(repo) for root in roots)
    return [f for f in folders if f.is_dir() and _is_complete(f)]


def folder_size(folder: Path) -> int:
    """Bytes on disk under ``folder``. Symlinks aren't followed, so a file isn't counted twice."""
    total = 0
    for dirpath, _dirs, files in os.walk(folder):
        for name in files:
            path = Path(dirpath) / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
    return total


def model_size(repo: str, roots: list[Path] | None = None) -> int:
    """Bytes the downloaded copies of a model take; 0 if it isn't downloaded."""
    return sum(folder_size(f) for f in downloaded_folders(repo, roots))


def delete_model(repo: str, roots: list[Path] | None = None) -> int:
    """Delete every downloaded copy of a model. Returns the bytes freed.

    Only that model's own cache folders are removed; the rest of the model
    folders (other models, the speaker model) are left alone.
    """
    roots = model_roots() if roots is None else roots
    freed = 0
    for root in roots:
        folder = root / cache_folder_name(repo)
        if folder.is_dir():
            size = folder_size(folder)
            shutil.rmtree(folder)
            freed += size
    return freed


def format_size(size: int) -> str:
    """``145 MB``, ``2.9 GB``: sizes for Settings, in decimal units like the download sizes."""
    mb = size / 1_000_000
    if mb >= 1000:
        return f"{mb / 1000:.1f} GB".replace(".0 GB", " GB")
    return f"{max(1, round(mb))} MB" if size else "0 MB"
