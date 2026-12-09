"""Whisper model and language choices offered in Settings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    """A Whisper model Settings offers."""

    name: str  # the faster-whisper model id, as saved in settings
    repo: str  # where faster-whisper downloads it from on Hugging Face
    description: str
    download_mb: int  # about how big the download is
    # About how much graphics memory it needs on the GPU, in GB as cards are sold
    # (1 GB = 1024 MiB): the peak with VibeScribe's settings (float16, beam size 5)
    # on an RTX 3050 laptop GPU, CUDA context included, for a 10-second dictation
    # and a 90-second recording with word timestamps.
    gpu_gb: float


# In the order Settings lists them, smallest first.
MODELS: dict[str, Model] = {
    m.name: m
    for m in (
        Model("tiny", "Systran/faster-whisper-tiny", "Fastest, least accurate", 75, 0.3),
        Model("base", "Systran/faster-whisper-base", "Fast, good for short dictation", 145, 0.4),
        Model("small", "Systran/faster-whisper-small", "Balanced", 480, 0.8),
        Model("medium", "Systran/faster-whisper-medium", "Accurate, slower on the CPU", 1500, 1.9),
        Model(
            "turbo",
            "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            "Near large-v3 accuracy, much faster",
            1600,
            1.9,
        ),
        Model("large-v3", "Systran/faster-whisper-large-v3", "Most accurate, slowest", 3000, 3.6),
    )
}

DEFAULT_MODEL = "base"

# code -> display name. "auto" lets Whisper detect the language.
LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "hi": "Hindi",
}

DEFAULT_LANGUAGE = "en"


def whisper_language(code: str) -> str | None:
    """Map a settings language code to the value faster-whisper expects."""
    return None if code == "auto" else code
