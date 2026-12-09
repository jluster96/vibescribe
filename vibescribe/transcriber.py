"""Speech-to-text on a single background worker.

All slow work (loading a model, transcribing, cloud requests) runs on one
worker thread, in order. The UI thread and the hotkey thread only enqueue
jobs, so neither ever blocks on Whisper.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from vibescribe import calls, cloud
from vibescribe.audio import SAMPLE_RATE
from vibescribe.models import whisper_language
from vibescribe.paths import app_data_dir, store_python_data_dirs

log = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class Request:
    """Everything a transcription needs, captured when it was asked for."""

    audio: np.ndarray
    engine: str = "local"  # "local" or "cloud"
    language: str = "en"
    vocabulary: str = ""
    cloud_base_url: str = cloud.DEFAULT_PROVIDER.base_url
    cloud_model: str = cloud.DEFAULT_PROVIDER.model
    # A call: ``audio`` is the microphone (you), this is the system audio
    # (the others). The result is a transcript with labelled turns.
    others_audio: np.ndarray | None = None

    @property
    def is_call(self) -> bool:
        return self.others_audio is not None


StatusCallback = Callable[[str], None]
ResultCallback = Callable[[str | None, str | None], None]  # (text, error)


class Transcriber:
    def __init__(self, on_status: StatusCallback) -> None:
        self._on_status = on_status
        self._jobs: queue.Queue = queue.Queue()
        self._model = None
        self._model_name: str | None = None
        self._load_error: str | None = None
        self._thread = threading.Thread(target=self._run, name="transcriber", daemon=True)
        self._thread.start()

    @property
    def model_name(self) -> str | None:
        return self._model_name

    def load_model(self, name: str) -> None:
        self._jobs.put(("load", name))

    def transcribe(self, request: Request, on_done: ResultCallback) -> None:
        self._jobs.put(("transcribe", request, on_done))

    def shutdown(self) -> None:
        self._jobs.put(None)

    # --- worker -----------------------------------------------------------

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                if job[0] == "load":
                    self._load(job[1])
                else:
                    self._transcribe(job[1], job[2])
            except Exception:  # keep the worker alive no matter what
                log.exception("Transcriber job failed")

    def _load(self, name: str) -> None:
        if name == self._model_name and self._model is not None:
            return
        self._model = None
        self._model_name = None
        self._load_error = None
        self._on_status(f"Loading {name} model…")
        try:
            # Imported here: it pulls in CTranslate2, which takes a moment, and
            # the window should appear immediately.
            from faster_whisper import WhisperModel

            kwargs = {"device": "cpu", "compute_type": "int8"}
            model = None
            # Offline-first: use a local copy without touching the network.
            for root in model_roots():
                try:
                    model = WhisperModel(
                        name, download_root=str(root), local_files_only=True, **kwargs
                    )
                    break
                except Exception:
                    continue
            if model is None:
                self._on_status(f"Downloading {name} model (one time only)…")
                model = WhisperModel(name, download_root=str(models_dir()), **kwargs)
            # Warm-up so the first real dictation isn't slower than the rest.
            segments, _ = model.transcribe(np.zeros(8000, dtype=np.float32), language="en")
            list(segments)
        except Exception as exc:
            log.exception("Failed to load model %s", name)
            self._load_error = (
                f"Couldn't load the {name} model. The first use of each model needs an "
                f"internet connection to download it. ({exc})"
            )
            self._on_status("Model failed to load")
            return
        self._model = model
        self._model_name = name
        self._on_status("Ready")

    def _transcribe(self, request: Request, on_done: ResultCallback) -> None:
        self._on_status("Transcribing…")
        try:
            if request.is_call:
                text = self._transcribe_call(request)
            elif request.engine == "cloud":
                text = self._transcribe_cloud(request)
            else:
                text = self._transcribe_local(request)
        except cloud.CloudError as exc:
            on_done(None, str(exc))
            return
        except Exception as exc:
            log.exception("Transcription failed")
            on_done(None, f"Transcription failed: {exc}")
            return
        on_done(text, None)

    def _transcribe_local(self, request: Request) -> str:
        if self._model is None:
            raise RuntimeError(self._load_error or "The Whisper model isn't loaded yet")
        segments, _ = self._model.transcribe(request.audio, **self._local_options(request))
        return "".join(segment.text for segment in segments).strip()

    def _transcribe_call(self, request: Request) -> str:
        tracks = (("your side", request.audio), ("the other side", request.others_audio))
        found = []
        for number, (side, audio) in enumerate(tracks, 1):
            self._on_status(f"Transcribing call: {side} ({number} of 2)…")
            if audio is None or audio.size == 0:
                found.append([])
                continue
            # Split at long pauses first, so the other side's replies fall between pieces.
            pieces = [p for s in self._segments(request, audio) for p in calls.split_at_pauses(s)]
            found.append(
                [replace(p, level=calls.segment_level(audio, p.start, p.end)) for p in pieces]
            )
        return calls.transcript(found[0], found[1])

    def _segments(self, request: Request, audio: np.ndarray) -> list[calls.Segment]:
        """Timestamped segments of one track, with word times where available."""
        if request.engine != "cloud":
            if self._model is None:
                raise RuntimeError(self._load_error or "The Whisper model isn't loaded yet")
            options = {**self._local_options(request), "word_timestamps": True}
            segments, _ = self._model.transcribe(audio, **options)
            return [
                calls.Segment(
                    s.start,
                    s.end,
                    s.text,
                    words=tuple((w.start, w.end, w.word) for w in getattr(s, "words", None) or ()),
                )
                for s in segments
            ]
        key = self._api_key(request)
        out = []
        # In pieces small enough to upload, with their times moved back into place.
        for a, b in calls.chunk_bounds(audio):
            offset = a / SAMPLE_RATE
            for s, e, t, words in cloud.transcribe_segments(
                audio[a:b],
                base_url=request.cloud_base_url,
                model=request.cloud_model,
                api_key=key,
                language=whisper_language(request.language),
                prompt=request.vocabulary.strip() or None,
            ):
                shifted = tuple((ws + offset, we + offset, wt) for ws, we, wt in words)
                out.append(calls.Segment(s + offset, e + offset, t, words=shifted))
        return out

    @staticmethod
    def _local_options(request: Request) -> dict:
        return {
            "language": whisper_language(request.language),
            "initial_prompt": request.vocabulary.strip() or None,
            "vad_filter": True,  # skip silence; reduces hallucinated text
            "condition_on_previous_text": False,
            "beam_size": 5,
        }

    @staticmethod
    def _api_key(request: Request) -> str:
        key = cloud.get_api_key(request.cloud_base_url)
        if not key:
            raise cloud.CloudError("No API key set. Add one in Settings, or switch to Local.")
        return key

    def _transcribe_cloud(self, request: Request) -> str:
        key = self._api_key(request)
        return cloud.transcribe(
            request.audio,
            base_url=request.cloud_base_url,
            model=request.cloud_model,
            api_key=key,
            language=whisper_language(request.language),
            prompt=request.vocabulary.strip() or None,
        )
