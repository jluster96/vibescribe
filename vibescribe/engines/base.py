"""What every speech engine offers the transcriber, the worker thread and Settings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from vibescribe import calls

if TYPE_CHECKING:
    from vibescribe.settings import Settings

StatusCallback = Callable[[str], None]


class EngineError(RuntimeError):
    """An engine couldn't load; the message is shown to the user."""


class Engine(ABC):
    """One speech engine with its settings, fixed when it's made.

    Changing the engine or its model in Settings makes a new engine object
    rather than changing this one, so a recording in progress keeps the engine
    it started with. All methods but ``available`` and ``from_settings`` run on
    the transcriber's worker thread.
    """

    id: ClassVar[str]  # stored in settings and history
    label: ClassVar[str]  # shown in Settings
    local: ClassVar[bool]  # runs on this computer: no audio leaves it

    def __init__(self) -> None:
        self.loaded = False
        # Why the last load failed, shown when a transcription is asked for.
        self.load_error: str | None = None

    @classmethod
    def available(cls) -> bool:
        """Whether this engine can run here. Cheap and without side effects."""
        return True

    @classmethod
    @abstractmethod
    def from_settings(cls, settings: Settings) -> Engine: ...

    @property
    @abstractmethod
    def key(self) -> tuple:
        """The settings this engine was made with; equal keys mean the same engine."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The model, as history keeps it."""

    @classmethod
    def describe_model(cls, model: str) -> str:
        """How history shows a model of this engine: "base model", "whisper-1"."""
        return model

    def describe(self) -> str:
        """This engine for the log, and the Settings dialog."""
        return self.describe_model(self.model_name)

    @property
    def device_used(self) -> str:
        """What the model ran on, for history: "GPU" or "CPU"; empty for the cloud."""
        return ""

    def load(self, on_status: StatusCallback) -> None:
        """Get ready to transcribe; may download. Raises EngineError with a message."""
        return  # nothing to do for an engine with nothing to load

    @abstractmethod
    def text(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        """The text of a dictation, or a chunk of one."""

    @abstractmethod
    def segments(
        self, audio: np.ndarray, prompt: str | None, language: str | None
    ) -> list[calls.Segment]:
        """Timestamped segments of one call track, with word times where available."""
