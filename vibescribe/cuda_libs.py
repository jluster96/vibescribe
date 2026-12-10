"""NVIDIA's CUDA libraries for running faster-whisper on the GPU (Windows).

VibeScribe doesn't include them. They're used from the first of these places
that has them:

1. a copy VibeScribe downloaded before, in the data folder (``PACK``);
2. NVIDIA's pip packages in this Python (``uv sync --extra cuda``);
3. a system-wide CUDA Toolkit, on ``PATH`` or under ``CUDA_PATH``.

Only cuBLAS is needed: CTranslate2 loads ``cublas64_12.dll`` and
``cublasLt64_12.dll`` to run Whisper, and none of cuDNN (the ``cudnn64_9.dll``
it ships only loads the rest of cuDNN when a model uses it, and Whisper
doesn't). Checked on an RTX 3050 with base and turbo, in float16, int8 and
float32, text and word timestamps.

Everything here only looks at files: it's cheap enough for the UI thread and
never loads CTranslate2.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from vibescribe import downloads

log = logging.getLogger(__name__)

# The DLLs CTranslate2 (CUDA 12 build) loads to run on the GPU.
REQUIRED = ("cublas64_12.dll", "cublasLt64_12.dll")

# NVIDIA's own wheel from PyPI, pinned. Keep it on CUDA 12, matching the
# bundled CTranslate2, and the same as the "cuda" extra in pyproject.toml.
PACK = downloads.Pack(
    name="cuda",
    version="cublas-12.9.2.10",
    label="NVIDIA's GPU libraries",
    wheels=(
        downloads.Wheel(
            url="https://files.pythonhosted.org/packages/20/e2/"
            "fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
            "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
            sha256="623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
            size=553_162_896,
        ),
    ),
    place=downloads.folder_place("nvidia/*/bin", REQUIRED),
    required=REQUIRED,
)
# On disk once unpacked: cublas64_12.dll and cublasLt64_12.dll.
INSTALLED_SIZE = 771_191_808

DOWNLOADED, PIP, SYSTEM = "downloaded", "pip", "system"


@dataclass(frozen=True)
class Found:
    source: str  # DOWNLOADED, PIP or SYSTEM
    folders: tuple[Path, ...]  # the folders holding REQUIRED


def managed() -> bool:
    """Whether VibeScribe finds (and offers to download) the libraries here: on Windows.

    Elsewhere (Linux, from source) CTranslate2 finds CUDA through the system's
    library path by itself, as it always has.
    """
    return sys.platform == "win32"


def pip_folders() -> list[Path]:
    """``site-packages/nvidia/<library>/bin``: where NVIDIA's wheels put their DLLs."""
    found = []
    for entry in sys.path:
        base = Path(entry) / "nvidia"
        if base.is_dir():
            found += [d for d in sorted(base.glob("*/bin")) if d.is_dir()]
    return found


def system_folders() -> list[Path]:
    """Folders on ``PATH``, and the CUDA Toolkit's ``bin``."""
    folders = [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    cuda = os.environ.get("CUDA_PATH")
    if cuda:
        folders.append(Path(cuda) / "bin")
    return folders


def _holding(folders: list[Path]) -> tuple[Path, ...] | None:
    """The folders that hold the required DLLs, or None if one of them is missing."""
    holding = []
    for name in REQUIRED:
        folder = next((f for f in folders if (f / name).is_file()), None)
        if folder is None:
            return None
        holding.append(folder)
    return tuple(dict.fromkeys(holding))


def find() -> Found | None:
    """Where the GPU libraries are, in the order the module docstring gives."""
    if not managed():
        return None
    downloaded = downloads.installed(PACK)
    candidates = (
        (DOWNLOADED, [downloaded] if downloaded else []),
        (PIP, pip_folders()),
        (SYSTEM, system_folders()),
    )
    for source, folders in candidates:
        holding = _holding(folders)
        if holding:
            return Found(source, holding)
    return None


# Handles from os.add_dll_directory, kept while the app runs: closing one takes
# its folder off the search path again.
_dll_dirs: dict[Path, object] = {}


def use(found: Found) -> None:
    """Let CTranslate2 load the libraries from ``found``.

    It loads cuBLAS by name when the model is first put on the GPU, which
    searches ``PATH``, so the folders go first on that as well as being DLL
    folders for this process.
    """
    for folder in found.folders:
        if folder in _dll_dirs:
            continue
        _dll_dirs[folder] = os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ.get('PATH', '')}"
        log.info("CUDA libraries (%s) from %s", found.source, folder)


def nvidia_driver() -> bool:
    """Whether NVIDIA's driver is installed, which means there's an NVIDIA GPU.

    Checked by its file rather than by asking CUDA, which would take a moment
    and load the driver into the app.
    """
    if sys.platform != "win32":
        return False
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return (system / "nvcuda.dll").is_file()
