"""The GPU switch in Settings, and what turning it on needs on this computer.

There's one switch, whose meaning depends on the platform:

- Windows and Linux: faster-whisper on an NVIDIA GPU (``cuda_libs``), which
  on Windows needs NVIDIA's libraries, downloaded if they aren't there.
- An Apple Silicon Mac: whisper.cpp on the Mac's GPU (``apple_gpu``), which
  needs whisper.cpp itself, downloaded if it isn't there.
- An Intel Mac has no switch.

Either way the CPU stays the default, nothing is downloaded until the user
agrees, and anything that fails leaves the model running on the CPU.
Everything here only looks at files, so it's cheap enough for the UI thread.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass

from vibescribe import apple_gpu, cuda_libs, downloads, model_files
from vibescribe.engines import local_whisper, whisper_cpp


@dataclass(frozen=True)
class GpuOption:
    switch_label: str  # the switch in Settings
    thing: str  # what's downloaded, in a sentence: "NVIDIA's GPU libraries"
    short: str  # on buttons: "GPU libraries", "Apple Silicon engine"
    pack: downloads.Pack
    installed_size: int  # bytes on disk once unpacked
    # The engine's ``gpu_error`` when the GPU was asked for but the pack's
    # files weren't found anywhere: Settings then offers the download.
    missing_error: str
    # Whether it can run without a download (already downloaded, from pip, or the system).
    ready: Callable[[], bool]
    # Whether there's a GPU it could use: no point downloading anything otherwise.
    hardware: Callable[[], bool]
    no_hardware: str  # said under the switch when there isn't
    prompt: str  # what's asked before downloading; {download} and {on_disk} are sizes

    def download_prompt(self) -> str:
        return self.prompt.format(
            download=model_files.format_size(self.pack.download_size),
            on_disk=model_files.format_size(self.installed_size),
        )


NVIDIA = GpuOption(
    switch_label="Use NVIDIA GPU (much faster with larger models)",
    thing="NVIDIA's GPU libraries",
    short="GPU libraries",
    pack=cuda_libs.PACK,
    installed_size=cuda_libs.INSTALLED_SIZE,
    missing_error=local_whisper.NO_LIBRARIES,
    # Outside Windows, CTranslate2 finds CUDA by itself.
    ready=lambda: not cuda_libs.managed() or cuda_libs.find() is not None,
    hardware=lambda: cuda_libs.nvidia_driver(),
    no_hardware="No NVIDIA GPU was found, so VibeScribe runs on the CPU.",
    prompt=(
        "Download NVIDIA's GPU libraries?\n\n"
        "Running on the GPU needs NVIDIA's CUDA libraries: a one-time download of about "
        "{download} ({on_disk} on disk). They're saved in VibeScribe's data folder.\n\n"
        "VibeScribe keeps running on the CPU until the download is done."
    ),
)


def _apple() -> GpuOption | None:
    if apple_gpu.PACK is None:  # a Python without a pinned wheel
        return None
    return GpuOption(
        switch_label="Use the GPU (Apple Silicon)",
        thing="the Apple Silicon engine",
        short="Apple Silicon engine",
        pack=apple_gpu.PACK,
        installed_size=apple_gpu.INSTALLED_SIZE,
        missing_error=whisper_cpp.NO_RUNTIME,
        ready=lambda: apple_gpu.find() is not None,
        hardware=lambda: apple_gpu.supported(),
        no_hardware="This Mac has no Apple Silicon GPU, so VibeScribe runs on the CPU.",
        prompt=(
            "Download the Apple Silicon engine?\n\n"
            "Running on the GPU needs an extra speech engine: a one-time download of about "
            "{download}, saved in VibeScribe's data folder. Its models are separate from the "
            "CPU ones, so each model you pick is downloaded once for it too.\n\n"
            "VibeScribe keeps running on the CPU until the download is done."
        ),
    )


APPLE = _apple()


def current() -> GpuOption | None:
    """The GPU switch this computer gets, or None (an Intel Mac)."""
    if sys.platform == "darwin":
        return APPLE if apple_gpu.supported() else None
    return NVIDIA if local_whisper.gpu_supported() else None
