"""Speech engines: each behind one interface (``Engine``), so the transcriber,
the worker thread and Settings never need to know which one is in use.

To add an engine, subclass ``Engine`` in a module here and list it in
``ENGINES``. An engine whose package is optional imports it inside
``available()`` and ``load()``, so a missing package hides the engine instead
of breaking startup.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from vibescribe.engines.base import Engine, EngineError, StatusCallback
from vibescribe.engines.cloud_api import CloudEngine
from vibescribe.engines.local_whisper import FasterWhisperEngine
from vibescribe.engines.whisper_cpp import WhisperCppEngine

if TYPE_CHECKING:
    from vibescribe.settings import Settings

__all__ = [
    "DEFAULT_ENGINE",
    "ENGINES",
    "CloudEngine",
    "Engine",
    "EngineCache",
    "EngineError",
    "FasterWhisperEngine",
    "StatusCallback",
    "WhisperCppEngine",
    "available_engines",
    "describe_model",
    "engine_class",
    "migrate_id",
]

log = logging.getLogger(__name__)

# In the order Settings lists them. The first is the default.
ENGINES: tuple[type[Engine], ...] = (FasterWhisperEngine, CloudEngine)
DEFAULT_ENGINE = FasterWhisperEngine.id
# Engines Settings doesn't list, picked in place of one that it does: the GPU
# switch on an Apple Silicon Mac runs Local with whisper.cpp (see engine_for).
# History keeps their ids, so they're named here to be described there.
VARIANTS: tuple[type[Engine], ...] = (WhisperCppEngine,)
# Ids that older versions saved.
_OLD_IDS = {"local": FasterWhisperEngine.id}


def migrate_id(engine_id: object) -> object:
    """An engine id as saved by any version, as this version names it."""
    return _OLD_IDS.get(engine_id, engine_id) if isinstance(engine_id, str) else engine_id


def engine_class(engine_id: str) -> type[Engine] | None:
    return next((e for e in ENGINES + VARIANTS if e.id == engine_id), None)


def engine_for(settings: Settings) -> type[Engine]:
    """The engine that runs for these settings."""
    kind = engine_class(settings.engine) or engine_class(DEFAULT_ENGINE)
    if kind is FasterWhisperEngine and settings.use_gpu and WhisperCppEngine.available():
        return WhisperCppEngine
    return kind


def available_engines() -> list[type[Engine]]:
    """The engines that can run here, for Settings."""
    out = []
    for engine in ENGINES:
        try:
            if engine.available():
                out.append(engine)
        except Exception:
            log.warning("Couldn't check whether %s is available", engine.id, exc_info=True)
    return out


def describe_model(engine_id: str, model: str) -> str:
    """How history shows a model: "base model" for a local one, "whisper-1" for the cloud."""
    engine = engine_class(engine_id)
    return engine.describe_model(model) if engine else model


class EngineCache:
    """The engine for the current settings, reusing one already made for them.

    One local engine and one of each other kind are kept, so switching to the
    cloud and back to Local doesn't load the local model again. Only one local
    model is kept loaded, on the GPU or the CPU, as each can be gigabytes.
    """

    def __init__(self) -> None:
        self._engines: dict[str, Engine] = {}

    def get(self, settings: Settings) -> Engine:
        kind = engine_for(settings)
        engine = kind.from_settings(settings)
        slot = "local" if kind.local else kind.id
        kept = self._engines.get(slot)
        if kept is not None and kept.key == engine.key:
            return kept
        self._engines[slot] = engine
        return engine

    def clear(self) -> None:
        """Forget the engines made, so the next ``get`` makes (and loads) a new one."""
        self._engines.clear()
