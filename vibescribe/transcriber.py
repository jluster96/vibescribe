"""Speech-to-text on a single background worker.

All slow work (loading a model, transcribing, cloud requests) runs on one
worker thread, in order. The UI thread and the hotkey thread only enqueue
jobs, so neither ever blocks on Whisper.

A recording is transcribed in one of two ways: all at once (``transcribe``,
for Transcribe again), or chunk by chunk while it's still being recorded
(``stream``), so only the last chunk is left when it stops.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from vibescribe import calls, cloud, speakers
from vibescribe.audio import SAMPLE_RATE
from vibescribe.chunker import Chunk, is_silent
from vibescribe.models import whisper_language
from vibescribe.paths import app_data_dir, store_python_data_dirs

log = logging.getLogger(__name__)

# Keep Hugging Face quiet and private: no telemetry, and no progress bars,
# which crash when there's no console (pythonw / the packaged app).
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# The end of the text so far is passed to the next chunk, so names and
# spelling stay the same across chunks.
CONTEXT_CHARS = 200
# A chunk the cloud failed on is tried again after these waits.
RETRY_DELAYS = (1.0, 4.0)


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

    # Empty for a stream, whose audio comes in chunks.
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    engine: str = "local"  # "local" or "cloud"
    language: str = "en"
    vocabulary: str = ""
    cloud_base_url: str = cloud.DEFAULT_PROVIDER.base_url
    cloud_model: str = cloud.DEFAULT_PROVIDER.model
    # A call: ``audio`` is the microphone (you), this is the system audio
    # (the others). The result is a transcript with labelled turns.
    others_audio: np.ndarray | None = None
    # A call: tell the people on the other side apart (Speaker 1, Speaker 2...).
    speakers: bool = False

    @property
    def is_call(self) -> bool:
        return self.others_audio is not None


StatusCallback = Callable[[str], None]
ResultCallback = Callable[[str | None, str | None], None]  # (text, error)
ProgressCallback = Callable[[float], None]  # seconds of the recording transcribed


def context_prompt(vocabulary: str, previous: str, limit: int = CONTEXT_CHARS) -> str | None:
    """The prompt for the next chunk: the vocabulary, then the end of the text so far."""
    tail = previous.strip()
    if len(tail) > limit:
        tail = tail[-limit:]
        tail = tail.split(" ", 1)[1] if " " in tail else tail  # start at a whole word
    prompt = " ".join(p for p in (vocabulary.strip(), tail) if p)
    return prompt or None


def voice_prints(
    model: speakers.SpeakerModel, segments: list[calls.Segment], audio: np.ndarray
) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Windows over the speech in ``segments`` and a voice fingerprint for each."""
    windows = speakers.speech_windows(speakers.speech_spans(segments), audio.size / SAMPLE_RATE)
    if not windows:
        return [], np.zeros((0, 1), dtype=np.float32)
    clips = [audio[int(a * SAMPLE_RATE) : int(b * SAMPLE_RATE)] for a, b in windows]
    return windows, model.embed(clips)


def _shift(segment: calls.Segment, offset: float) -> calls.Segment:
    """A chunk's segment moved onto the whole recording's timeline."""
    words = tuple((s + offset, e + offset, t) for s, e, t in segment.words)
    return replace(segment, start=segment.start + offset, end=segment.end + offset, words=words)


@dataclass
class _Track:
    """What a stream has transcribed of one track so far."""

    texts: list[tuple[float, str]] = field(default_factory=list)  # dictation: (start, text)
    segments: list[calls.Segment] = field(default_factory=list)  # calls
    failed: list[tuple[float, float, str]] = field(default_factory=list)  # (start, end, error)
    transcribed: int = 0  # chunks with speech that were transcribed
    done: float = 0.0  # seconds of the track dealt with
    context: str = ""
    # The others' track of a call: windows of speech and their voice fingerprints.
    windows: list[tuple[float, float]] = field(default_factory=list)
    prints: list[np.ndarray] = field(default_factory=list)


class Stream:
    """One recording, transcribed chunk by chunk while it's being made.

    Made with ``Transcriber.stream``. ``add``, ``finish`` and ``cancel`` are
    called from the UI thread and only queue work or set a flag; the chunks
    are transcribed on the worker thread, in the order they were added.
    A dictation has one track; a call has two (you, then the others).
    """

    def __init__(
        self,
        transcriber: Transcriber,
        request: Request,
        tracks: int,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self._transcriber = transcriber
        self.request = request
        self.is_call = tracks == 2
        self._tracks = [_Track() for _ in range(tracks)]
        self._on_progress = on_progress or (lambda _seconds: None)
        self.cancelled = False
        # The local model the first chunk used. Later chunks use it too, even if
        # another model is picked in Settings mid-recording; that one is for the
        # next recording.
        self.model = None
        self.model_name: str | None = None
        # Telling the others apart; turned off for the stream if the speaker model fails.
        self._speakers = self.is_call and request.speakers

    def add(self, track: int, chunk: Chunk) -> None:
        self._transcriber._put(("run", lambda: self._run_chunk(track, chunk)))

    def finish(self, on_done: ResultCallback) -> None:
        """Queue putting the transcript together, after the chunks before it."""
        self._transcriber._put(("run", lambda: self._run_finish(on_done)))

    def cancel(self) -> None:
        """Skip the chunks not yet started. One in progress still finishes."""
        self.cancelled = True

    # --- worker thread ----------------------------------------------------

    def _run_chunk(self, track: int, chunk: Chunk) -> None:
        if self.cancelled:
            return
        state = self._tracks[track]
        # Read once: a chunk from a live recording loads its audio only now.
        audio = chunk.audio
        # Silence isn't sent: Whisper tends to invent text for it.
        if not is_silent(audio, chunk.rate):
            try:
                self._transcribe(state, chunk, audio)
                state.transcribed += 1
            except Exception as exc:
                if not isinstance(exc, cloud.CloudError):
                    log.exception("Chunk at %.1f s failed", chunk.start)
                    exc = f"Transcription failed: {exc}"
                state.failed.append((chunk.start, chunk.end, str(exc)))
        state.done = chunk.end
        self._on_progress(min(t.done for t in self._tracks))

    def _transcribe(self, state: _Track, chunk: Chunk, audio: np.ndarray) -> None:
        t, request = self._transcriber, self.request
        prompt = context_prompt(request.vocabulary, state.context)
        if request.engine != "cloud" and self.model is None:
            self.model, self.model_name = t._loaded_model(), t.model_name
        for delay in (*RETRY_DELAYS, None):
            try:
                if self.is_call:
                    found = t._call_segments(request, audio, prompt, self.model)
                else:
                    text = t._text(request, audio, prompt, self.model)
                break
            except cloud.CloudError as exc:
                if not exc.retryable or delay is None or self.cancelled:
                    raise
                log.warning("Chunk at %.1f s failed (%s); trying again", chunk.start, exc)
                time.sleep(delay)
        if self.is_call:
            state.segments += [_shift(s, chunk.start) for s in found]
            text = " ".join(s.text.strip() for s in found)
            if state is self._tracks[1]:
                self._voice_prints(state, found, audio, chunk.start)
        else:
            state.texts.append((chunk.start, text))
        state.context = f"{state.context} {text}"[-4 * CONTEXT_CHARS :]

    def _voice_prints(
        self, state: _Track, found: list[calls.Segment], audio: np.ndarray, offset: float
    ) -> None:
        """Fingerprint the voices in a chunk of the others' track, for the end of the call."""
        if not self._speakers or not found:
            return
        try:
            windows, prints = voice_prints(self._transcriber._speaker_model(), found, audio)
        except Exception:
            log.exception("Couldn't tell the speakers apart; the transcript will say Others")
            self._speakers = False
            return
        state.windows += [(a + offset, b + offset) for a, b in windows]
        if windows:
            state.prints.append(prints)

    def _run_finish(self, on_done: ResultCallback) -> None:
        if self.cancelled:
            on_done(None, None)
            return
        failed = [f for t in self._tracks for f in t.failed]
        if failed and not any(t.transcribed for t in self._tracks):
            on_done(None, failed[0][2])  # nothing worked: say why, as for a whole recording
            return
        if self.is_call:
            theirs = self._tracks[1]
            others = theirs.segments
            if self._speakers and theirs.prints:
                labels = speakers.cluster(np.concatenate(theirs.prints))
                others = speakers.label_segments(others, theirs.windows, labels)
            you, others = (
                segments + [calls.Segment(s, e, calls.failed_note(s, e)) for s, e, _ in t.failed]
                for t, segments in zip(
                    self._tracks, (self._tracks[0].segments, others), strict=True
                )
            )
            on_done(calls.transcript(you, others), None)
            return
        track = self._tracks[0]
        pieces = track.texts + [(s, calls.failed_note(s, e)) for s, e, _ in track.failed]
        on_done(" ".join(text.strip() for _, text in sorted(pieces) if text.strip()), None)


class Transcriber:
    def __init__(self, on_status: StatusCallback) -> None:
        self._on_status = on_status
        self._jobs: queue.Queue = queue.Queue()
        self._model = None
        self._model_name: str | None = None
        self._load_error: str | None = None
        self._speaker_models: speakers.SpeakerModel | None = None
        self._thread = threading.Thread(target=self._run, name="transcriber", daemon=True)
        self._thread.start()

    @property
    def model_name(self) -> str | None:
        return self._model_name

    def load_model(self, name: str) -> None:
        self._jobs.put(("load", name))

    def transcribe(self, request: Request, on_done: ResultCallback) -> None:
        self._jobs.put(("transcribe", request, on_done))

    def stream(
        self, request: Request, tracks: int = 1, on_progress: ProgressCallback | None = None
    ) -> Stream:
        """Start transcribing a recording in chunks while it's made (see ``Stream``)."""
        return Stream(self, request, tracks, on_progress)

    def _put(self, job: tuple) -> None:
        self._jobs.put(job)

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
                elif job[0] == "run":
                    job[1]()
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
        return self._text(request, request.audio)

    def _text(
        self,
        request: Request,
        audio: np.ndarray,
        prompt: str | None = None,
        model=None,  # noqa: ANN001
    ) -> str:
        """The text of a dictation (or a chunk of one).

        ``prompt`` defaults to the vocabulary, ``model`` to the loaded one.
        """
        prompt = prompt if prompt is not None else request.vocabulary.strip() or None
        if request.engine == "cloud":
            return cloud.transcribe(
                audio,
                base_url=request.cloud_base_url,
                model=request.cloud_model,
                api_key=self._api_key(request),
                language=whisper_language(request.language),
                prompt=prompt,
            )
        model = model or self._loaded_model()
        options = {**self._local_options(request), "initial_prompt": prompt}
        segments, _ = model.transcribe(audio, **options)
        return "".join(segment.text for segment in segments).strip()

    def _speaker_model(self) -> speakers.SpeakerModel:
        """The model that tells voices apart, loaded (or downloaded once) on first use."""
        if self._speaker_models is None:
            self._speaker_models = speakers.SpeakerModel(self._speaker_model_path())
        return self._speaker_models

    def _speaker_model_path(self) -> str:
        from huggingface_hub import hf_hub_download

        # Offline-first, like the Whisper models.
        for root in model_roots():
            try:
                return hf_hub_download(
                    speakers.MODEL_REPO,
                    speakers.MODEL_FILE,
                    cache_dir=str(root),
                    local_files_only=True,
                )
            except Exception:
                continue
        self._on_status("Downloading speaker model (one time only)…")
        return hf_hub_download(
            speakers.MODEL_REPO, speakers.MODEL_FILE, cache_dir=str(models_dir())
        )

    def _loaded_model(self):  # noqa: ANN202
        if self._model is None:
            raise RuntimeError(self._load_error or "The Whisper model isn't loaded yet")
        return self._model

    def _transcribe_call(self, request: Request) -> str:
        tracks = (("your side", request.audio), ("the other side", request.others_audio))
        found = []
        for number, (side, audio) in enumerate(tracks, 1):
            self._on_status(f"Transcribing call: {side} ({number} of 2)…")
            if audio is None or audio.size == 0:
                found.append([])
                continue
            found.append(self._call_segments(request, audio))
        if request.speakers and found[1]:
            found[1] = self._label_speakers(found[1], request.others_audio)
        return calls.transcript(found[0], found[1])

    def _label_speakers(
        self, segments: list[calls.Segment], audio: np.ndarray
    ) -> list[calls.Segment]:
        """The others' segments with a speaker each, or as they were if that fails."""
        try:
            windows, prints = voice_prints(self._speaker_model(), segments, audio)
        except Exception:
            log.exception("Couldn't tell the speakers apart; the transcript will say Others")
            return segments
        if not windows:
            return segments
        return speakers.label_segments(segments, windows, speakers.cluster(prints))

    def _call_segments(
        self,
        request: Request,
        audio: np.ndarray,
        prompt: str | None = None,
        model=None,  # noqa: ANN001
    ) -> list[calls.Segment]:
        """One call track's segments, split at long pauses and with their loudness."""
        # Split first, so the other side's replies fall between the pieces.
        pieces = [
            p
            for s in self._segments(request, audio, prompt, model)
            for p in calls.split_at_pauses(s)
        ]
        return [replace(p, level=calls.segment_level(audio, p.start, p.end)) for p in pieces]

    def _segments(
        self,
        request: Request,
        audio: np.ndarray,
        prompt: str | None = None,
        model=None,  # noqa: ANN001
    ) -> list[calls.Segment]:
        """Timestamped segments of one track, with word times where available."""
        prompt = prompt if prompt is not None else request.vocabulary.strip() or None
        if request.engine != "cloud":
            model = model or self._loaded_model()
            options = {
                **self._local_options(request),
                "initial_prompt": prompt,
                "word_timestamps": True,
            }
            segments, _ = model.transcribe(audio, **options)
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
                prompt=prompt,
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
        return self._text(request, request.audio)
