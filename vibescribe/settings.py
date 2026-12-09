"""User settings: defaults live here, each user's choices live in their data folder."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from vibescribe import engines
from vibescribe.cloud import DEFAULT_PROVIDER
from vibescribe.hotkeys import DEFAULT_HOTKEY, HotkeyError, format_hotkey, parse_hotkey
from vibescribe.models import DEFAULT_LANGUAGE, DEFAULT_MODEL, LANGUAGES, MODELS
from vibescribe.paths import app_data_dir

log = logging.getLogger(__name__)

SETTINGS_FILENAME = "settings.json"
# What a recording listens to: a microphone, what the speakers play, or both
# as a call, transcribed as turns of You (the mic) and Others (the speakers).
SOURCES = ("mic", "speaker", "call")
# Before the microphone and speaker were separate settings, one "device_name"
# held either, with this in front of an output device's name.
_LEGACY_SPEAKER_PREFIX = "System audio: "


@dataclass
class Settings:
    hotkey: str = DEFAULT_HOTKEY
    # Off: hold the hotkey while talking. On: also tap it to start and again to stop
    # (holding still records until it's let go).
    toggle_mode: bool = False
    # Experimental, tapped dictations only: type each chunk into the app while still talking.
    live_typing: bool = False
    auto_paste: bool = True
    model: str = DEFAULT_MODEL
    language: str = DEFAULT_LANGUAGE
    # Devices are saved by name rather than PortAudio index, because indices
    # shift when devices are plugged in or removed. None means the default.
    mic_device_name: str | None = None
    speaker_device_name: str | None = None
    # What the next recording uses: "mic", "speaker" or "call" (both).
    source: str = "mic"
    # Names, jargon or product terms that Whisper should spell correctly.
    vocabulary: str = ""
    # The speech engine's id (see engines.ENGINES): local by default, or the
    # bring-your-own-key cloud API.
    engine: str = engines.DEFAULT_ENGINE
    # Run the local engine on an NVIDIA GPU, falling back to the CPU.
    use_gpu: bool = False
    cloud_base_url: str = DEFAULT_PROVIDER.base_url
    cloud_model: str = DEFAULT_PROVIDER.model
    # Put back what was on the clipboard after auto-pasting a transcription.
    restore_clipboard: bool = True
    # Keep transcriptions in history.jsonl between sessions.
    save_history: bool = True
    # Call transcripts: tell the people on the other side apart (Speaker 1, 2...).
    call_speakers: bool = True
    # Where the floating waveform was dragged to; None means bottom center.
    overlay_x: int | None = None
    overlay_y: int | None = None

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        data = _migrate_device_name(data)
        known = {f.name for f in fields(cls)}
        settings = cls(**{k: v for k, v in data.items() if k in known})
        settings._validate()
        return settings

    def _validate(self) -> None:
        defaults = Settings()
        try:
            self.hotkey = format_hotkey(parse_hotkey(str(self.hotkey)))
        except HotkeyError:
            log.warning("Invalid saved hotkey %r; using default", self.hotkey)
            self.hotkey = defaults.hotkey
        if self.model not in MODELS:
            # "large" from older versions maps to its faster-whisper equivalent.
            self.model = "large-v3" if self.model == "large" else defaults.model
        if self.language not in LANGUAGES:
            self.language = defaults.language
        self.auto_paste = bool(self.auto_paste)
        self.toggle_mode = bool(self.toggle_mode)
        self.live_typing = bool(self.live_typing)
        self.restore_clipboard = bool(self.restore_clipboard)
        self.save_history = bool(self.save_history)
        self.call_speakers = bool(self.call_speakers)
        self.use_gpu = bool(self.use_gpu)
        if not _is_int(self.overlay_x) or not _is_int(self.overlay_y):
            self.overlay_x = self.overlay_y = None
        for name in ("mic_device_name", "speaker_device_name"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                setattr(self, name, None)
        if self.source not in SOURCES:
            self.source = defaults.source
        if not isinstance(self.vocabulary, str):
            self.vocabulary = ""
        self.engine = engines.migrate_id(self.engine)
        if self.engine not in {e.id for e in engines.available_engines()}:
            self.engine = defaults.engine
        if not isinstance(self.cloud_base_url, str) or not self.cloud_base_url.strip():
            self.cloud_base_url = defaults.cloud_base_url
        if not isinstance(self.cloud_model, str) or not self.cloud_model.strip():
            self.cloud_model = defaults.cloud_model


def _migrate_device_name(data: dict) -> dict:
    """Split the single ``device_name`` of older versions into mic or speaker."""
    if "device_name" not in data:
        return data
    data = dict(data)
    old = data.pop("device_name")
    if not isinstance(old, str) or not old:
        return data
    if old.startswith(_LEGACY_SPEAKER_PREFIX):
        data.setdefault("speaker_device_name", old[len(_LEGACY_SPEAKER_PREFIX) :] or None)
        data.setdefault("source", "speaker")
    else:
        data.setdefault("mic_device_name", old)
    return data


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def default_path() -> Path:
    return app_data_dir() / SETTINGS_FILENAME


def load(path: Path | None = None, legacy_paths: tuple[Path, ...] = ()) -> Settings:
    """Load settings, falling back to defaults on a missing or corrupt file.

    If the settings file doesn't exist yet but a settings.json from an older
    version is found in one of ``legacy_paths``, its values are carried over.
    """
    path = path or default_path()
    source = path
    if not path.exists():
        source = next((p for p in legacy_paths if p.is_file()), path)
    if not source.exists():
        return Settings()
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("settings file is not a JSON object")
    except (OSError, ValueError) as exc:
        log.warning("Could not read %s (%s); using defaults", source, exc)
        return Settings()
    settings = Settings.from_dict(data)
    if source != path:
        log.info("Migrated settings from %s", source)
        save(settings, path)
    return settings


def save(settings: Settings, path: Path | None = None) -> None:
    """Write settings atomically so a crash mid-write can't corrupt the file."""
    path = path or default_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".settings-", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(asdict(settings), f, indent=2)
        os.replace(tmp, path)
    except OSError:
        log.exception("Could not save settings to %s", path)
