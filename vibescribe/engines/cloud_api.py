"""An OpenAI-compatible transcription API, with the user's own key (see ``cloud.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vibescribe import calls, cloud
from vibescribe.audio import SAMPLE_RATE
from vibescribe.engines.base import Engine

if TYPE_CHECKING:
    from vibescribe.settings import Settings


class CloudEngine(Engine):
    """Sends recordings to the API the user set up. Errors are ``cloud.CloudError``s,
    whose ``retryable`` says whether trying a chunk again may work."""

    id = "cloud"
    label = "Cloud API (your key)"
    local = False

    def __init__(
        self,
        base_url: str = cloud.DEFAULT_PROVIDER.base_url,
        model: str = cloud.DEFAULT_PROVIDER.model,
    ) -> None:
        super().__init__()
        self.base_url = base_url
        self.model = model

    @classmethod
    def from_settings(cls, settings: Settings) -> CloudEngine:
        return cls(settings.cloud_base_url, settings.cloud_model)

    @property
    def key(self) -> tuple:
        return (self.id, self.base_url, self.model)

    @property
    def model_name(self) -> str:
        return self.model

    def _api_key(self) -> str:
        # Looked up for each request: a key can be saved after the engine is made.
        key = cloud.get_api_key(self.base_url)
        if not key:
            raise cloud.CloudError("No API key set. Add one in Settings, or switch to Local.")
        return key

    def text(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        return cloud.transcribe(
            audio,
            base_url=self.base_url,
            model=self.model,
            api_key=self._api_key(),
            language=language,
            prompt=prompt,
        )

    def segments(
        self, audio: np.ndarray, prompt: str | None, language: str | None
    ) -> list[calls.Segment]:
        key = self._api_key()
        out = []
        # In pieces small enough to upload, with their times moved back into place.
        for a, b in calls.chunk_bounds(audio):
            offset = a / SAMPLE_RATE
            for s, e, t, words in cloud.transcribe_segments(
                audio[a:b],
                base_url=self.base_url,
                model=self.model,
                api_key=key,
                language=language,
                prompt=prompt,
            ):
                shifted = tuple((ws + offset, we + offset, wt) for ws, we, wt in words)
                out.append(calls.Segment(s + offset, e + offset, t, words=shifted))
        return out
