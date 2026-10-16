"""Whisper model and language choices offered in Settings."""

from __future__ import annotations

# name -> short description. Names are faster-whisper model identifiers.
# Sizes are approximate download sizes; models are cached after first use.
MODELS: dict[str, str] = {
    "tiny": "~75 MB · fastest, least accurate",
    "base": "~145 MB · fast, good for short dictation",
    "small": "~480 MB · balanced",
    "medium": "~1.5 GB · accurate, slower on CPU",
    "turbo": "~1.6 GB · near large-v3 accuracy, much faster",
    "large-v3": "~3 GB · most accurate, slowest",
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
