"""whisper.cpp with Metal, for running speech on the Apple Silicon GPU (macOS, arm64).

faster-whisper has no GPU support on macOS (CTranslate2 has no Metal
backend), so the GPU switch on an Apple Silicon Mac uses whisper.cpp instead,
through the native module of the ``pywhispercpp`` wheel. VibeScribe doesn't
include it. It's used from the first of these places that has it:

1. ``pywhispercpp`` installed in this Python (``uv sync --extra metal``);
2. a copy VibeScribe downloaded before, in the data folder (``PACK``), which
   is put on ``sys.path``.

Only the native module (``_pywhispercpp``) and the libraries it loads are
used, not pywhispercpp's Python wrapper: the wrapper needs ``requests``,
``platformdirs`` and ``tqdm``, which the app doesn't otherwise bundle, and
writes to ``sys.stderr``, which is None in the packaged app. So the download is
one wheel of about 4 MB, for the Python the app runs on.

Everything here but ``use`` only looks at files: it's cheap enough for the UI
thread and never loads whisper.cpp.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import logging
import platform
import sys
from pathlib import Path

from vibescribe import downloads

log = logging.getLogger(__name__)

# The pinned pywhispercpp, the same as the "metal" extra in pyproject.toml.
# Its macOS arm64 wheels are built with Metal (libggml-metal), and its
# extension loads the libraries in pywhispercpp/.dylibs through @loader_path.
VERSION = "1.5.1"
_WHEELS = {
    (3, 10): (
        "9e/e2/e0fea516ad9ea9da0245ddc492ab1c586b4b317b31aad9422f926aeb78aa",
        "73fb97fec02769e63313240abe339f62c5616354cb0adcc79f991a9342de728b",
        4_177_475,
    ),
    (3, 11): (
        "39/b3/72672a83031668b4026b52fb0c0855b43ec0cf84444649d8bf3eef52ec89",
        "4a10b4f9c99123eb6515a98cc972f354d2455884af19856b82cd1c0d6ab2602f",
        4_179_002,
    ),
    (3, 12): (
        "b3/c1/09d261e4c71944ee51fb6001cc1f5c5667ebf1f4a46cc79b96397bf72b3b",
        "d929d69b9c9b960114eee2d7ee4a5ec4a3553bcace173c155d951f94f5c835c8",
        4_180_193,
    ),
    (3, 13): (
        "01/ec/e284dcd0f3e837e67d18a70ece751be19cc880d7b63d3932034713fbd941",
        "bb91f597d5f03f9a0acd97bc02c8e4aaf22e1499ed4439fb2456ea96ae1564c6",
        4_180_269,
    ),
}
# The libraries the extension loads, from the wheel's pywhispercpp/.dylibs.
DYLIBS = tuple(
    f"pywhispercpp/.dylibs/lib{name}.dylib"
    for name in (
        "whisper.1.8.5",
        "ggml.0.13.1",
        "ggml-base.0.13.1",
        "ggml-cpu.0.13.1",
        "ggml-blas.0.13.1",
        "ggml-metal.0.13.1",
    )
)
MODULE = "_pywhispercpp"


def _module_file(python: tuple[int, int]) -> str:
    return f"{MODULE}.cpython-{python[0]}{python[1]}-darwin.so"


def pack_for(python: tuple[int, int]) -> downloads.Pack | None:
    """The download for a Python version, or None if there's no wheel pinned for it."""
    pinned = _WHEELS.get(python)
    if pinned is None:
        return None
    path, sha256, size = pinned
    tag = f"cp{python[0]}{python[1]}"
    url = (
        f"https://files.pythonhosted.org/packages/{path}/"
        f"pywhispercpp-{VERSION}-{tag}-{tag}-macosx_11_0_arm64.whl"
    )
    required = (_module_file(python), *DYLIBS)

    def place(member: str) -> str | None:
        # Kept where the wheel has them, so the extension's @loader_path
        # references find the libraries.
        return member if member in required else None

    return downloads.Pack(
        name="whisper-cpp",
        version=f"pywhispercpp-{VERSION}-{tag}",
        label="the Apple Silicon engine",
        wheels=(downloads.Wheel(url=url, sha256=sha256, size=size),),
        place=place,
        required=required,
    )


PACK = pack_for(sys.version_info[:2])
# On disk once unpacked: the extension and its libraries.
INSTALLED_SIZE = 3_581_776

DOWNLOADED, PIP = "downloaded", "pip"


def supported() -> bool:
    """Whether this is an Apple Silicon Mac, running an arm64 Python (not under Rosetta)."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


# The downloaded folder once it's on sys.path, so it isn't mistaken for pip's copy.
_added: Path | None = None


def _installed_in_python() -> bool:
    """Whether this Python has the module itself, not counting the downloaded copy."""
    paths = [p for p in sys.path if _added is None or Path(p) != _added]
    return importlib.machinery.PathFinder.find_spec(MODULE, paths) is not None


def find() -> str | None:
    """Where whisper.cpp is (PIP or DOWNLOADED), in the order the module docstring gives."""
    if not supported():
        return None
    if _installed_in_python():
        return PIP
    if PACK is not None and downloads.installed(PACK) is not None:
        return DOWNLOADED
    return None


def use(source: str) -> None:
    """Make the module importable from ``source``: put the downloaded copy on ``sys.path``."""
    global _added
    if source != DOWNLOADED or PACK is None:
        return
    folder = PACK.folder
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
        importlib.invalidate_caches()
        log.info("whisper.cpp (downloaded) from %s", folder)
    _added = folder
