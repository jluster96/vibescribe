"""whisper.cpp on the Apple Silicon GPU (Metal), falling back to faster-whisper on the CPU.

Settings never lists this engine: turning on the GPU switch on an Apple
Silicon Mac picks it in place of faster-whisper (see ``engines.EngineCache``).
It is a faster-whisper engine that tries the GPU first, the same way the
NVIDIA GPU is tried: if anything about the GPU fails (whisper.cpp missing or
broken, a model download, no Metal device), it loads faster-whisper on the
CPU instead and says why in ``gpu_error``, so dictation keeps working.

whisper.cpp uses its own models (GGML files), downloaded once each into
``models/whisper.cpp`` the first time a model is used on the GPU.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from vibescribe import apple_gpu, calls, downloads
from vibescribe.engines.base import StatusCallback
from vibescribe.engines.local_whisper import FasterWhisperEngine
from vibescribe.model_files import model_roots, models_dir

if TYPE_CHECKING:
    from vibescribe.settings import Settings

log = logging.getLogger(__name__)

# whisper.cpp's model files on Hugging Face, pinned to a revision and checked by hash.
REPO = "ggerganov/whisper.cpp"
REVISION = "5359861c739e955e79d9a303bcbc70fb988958b1"
# Inside each model folder (models_dir() and the others model_roots() gives).
FOLDER = "whisper.cpp"


@dataclass(frozen=True)
class GgmlModel:
    file: str
    sha256: str
    size: int

    @property
    def download(self) -> downloads.Wheel:
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{self.file}"
        return downloads.Wheel(url=url, sha256=self.sha256, size=self.size)


# The same models Settings offers (models.MODELS), as whisper.cpp has them.
GGML_MODELS = {
    "tiny": GgmlModel(
        "ggml-tiny.bin",
        "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
        77_691_713,
    ),
    "base": GgmlModel(
        "ggml-base.bin",
        "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
        147_951_465,
    ),
    "small": GgmlModel(
        "ggml-small.bin",
        "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
        487_601_967,
    ),
    "medium": GgmlModel(
        "ggml-medium.bin",
        "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
        1_533_763_059,
    ),
    "turbo": GgmlModel(
        "ggml-large-v3-turbo.bin",
        "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
        1_624_555_275,
    ),
    "large-v3": GgmlModel(
        "ggml-large-v3.bin",
        "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
        3_095_033_483,
    ),
}

NO_RUNTIME = "The Apple Silicon engine isn't on this Mac."


class MissingRuntime(RuntimeError):
    """whisper.cpp wasn't found (see ``apple_gpu.find``)."""

    def __init__(self) -> None:
        super().__init__(NO_RUNTIME)


class NoMetal(RuntimeError):
    """whisper.cpp loaded the model, but not on the GPU."""


class ModelDownloadFailed(RuntimeError):
    pass


def ggml_files(model: str, roots: list[Path] | None = None) -> list[Path]:
    """Every complete copy of a model's GGML file in the model folders."""
    ggml = GGML_MODELS.get(model)
    if ggml is None:
        return []
    roots = model_roots() if roots is None else roots
    paths = (root / FOLDER / ggml.file for root in roots)
    return [p for p in paths if p.is_file() and p.stat().st_size == ggml.size]


def delete_model(model: str, roots: list[Path] | None = None) -> int:
    """Delete every copy of a model's GGML file. Returns the bytes freed."""
    freed = 0
    for path in ggml_files(model, roots):
        size = path.stat().st_size
        path.unlink()
        freed += size
    return freed


def tidy() -> None:
    """Delete model downloads an earlier run left unfinished (the app quit partway)."""
    downloads.remove_partial_files(models_dir() / FOLDER)


def model_path(model: str, on_status: StatusCallback) -> Path:
    """A local copy of the model's GGML file, downloaded (once) if there isn't one."""
    found = ggml_files(model)
    if found:
        return found[0]
    ggml = GGML_MODELS[model]
    shown = [-1]

    def progress(done: int, total: int) -> None:
        percent = int(100 * done / total) if total else 0
        if percent != shown[0]:
            shown[0] = percent
            on_status(f"Downloading {model} model for the GPU (one time only)… {percent}%")

    progress(0, ggml.size)
    target = models_dir() / FOLDER / ggml.file
    try:
        return downloads.download_file(ggml.download, target, f"the {model} model", progress)
    except downloads.DownloadError as exc:
        raise ModelDownloadFailed(str(exc)) from exc


# The last thing whisper.cpp logs when a model has loaded (whisper_init_state).
# Every failure while loading returns before it.
_LOADED = "whisper_init_state: compute buffer (decode)"


def loaded_ok(whisper_log: str) -> bool:
    """Whether whisper.cpp says the model loaded, from what it logs while loading it.

    pywhispercpp hands back a context object even when whisper.cpp returned
    NULL, and Python can't see the pointer inside it; using it would crash
    the app. So success is read from the log instead.
    """
    return _LOADED in whisper_log


def gpu_device(whisper_log: str) -> str | None:
    """The GPU whisper.cpp says it's using ("MTL0"), from what it logs while loading a model."""
    if "no GPU found" in whisper_log:
        return None
    found = re.search(r"whisper_backend_init_gpu: using (\S+) backend", whisper_log)
    return found.group(1) if found else None


def gpu_error_message(exc: Exception) -> str:
    """Why the GPU couldn't be used, in words for Settings."""
    if isinstance(exc, MissingRuntime):
        return NO_RUNTIME
    if isinstance(exc, ModelDownloadFailed | NoMetal):
        return str(exc)
    if isinstance(exc, ImportError | OSError):
        return f"The Apple Silicon engine couldn't be loaded: {exc}"
    return f"The GPU couldn't be used: {exc}"


@contextlib.contextmanager
def _stderr_to(path: Path) -> Iterator[None]:
    """Send what native code writes to stderr (file descriptor 2) into ``path``.

    whisper.cpp logs there, including which backend it picked. Done at the
    file-descriptor level, since ``sys.stderr`` is None in the packaged app.
    """
    with path.open("wb") as out:
        saved = os.dup(2)
        try:
            os.dup2(out.fileno(), 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def words_from_tokens(tokens: Iterable[tuple[float, float, bytes]]) -> tuple[calls.Word, ...]:
    """Words with times from whisper.cpp's tokens: ``(start, end, text)``, special ones left out.

    A token whose text starts with a space starts a new word; the others join
    the word before (a word can be several tokens, and a character's UTF-8
    bytes can be split between two). Words keep their leading space, as
    faster-whisper's do.
    """
    words: list[list] = []
    for start, end, raw in tokens:
        if not words or raw.startswith(b" "):
            words.append([start, end, raw])
        else:
            words[-1][1] = end
            words[-1][2] += raw
    out = []
    for start, end, raw in words:
        text = raw.decode("utf-8", errors="replace")
        if text.strip():
            out.append((start, max(start, end), text))
    return tuple(out)


SAMPLE_RATE = 16000


def speech_chunks(audio: np.ndarray) -> list[dict]:
    """Where there's speech in ``audio``, as faster-whisper finds it (Silero VAD).

    The same filter, with the same settings, as faster-whisper's
    ``vad_filter=True``: whisper.cpp then only hears speech, which keeps it
    from making up text ("Thank you.") in silence. The model ships with
    faster-whisper, so nothing is downloaded for it.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(max_speech_duration_s=30, min_silence_duration_ms=160)
    audio = np.asarray(audio, dtype=np.float32)  # the model takes float32
    return get_speech_timestamps(audio, options, sampling_rate=SAMPLE_RATE)


def only_speech(audio: np.ndarray, chunks: list[dict]) -> np.ndarray:
    """The speech in ``audio``, joined, with the silence between left out."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([audio[c["start"] : c["end"]] for c in chunks])


def restore_times(segments: list[calls.Segment], chunks: list[dict]) -> list[calls.Segment]:
    """Times in the speech-only audio back to times in the whole recording.

    As faster-whisper does it: a word's start and end are placed in the same
    stretch of speech (the one its middle is in), and a segment with words
    spans them.
    """
    from faster_whisper.vad import SpeechTimestampsMap

    ts_map = SpeechTimestampsMap(chunks, SAMPLE_RATE)
    out = []
    for segment in segments:
        if segment.words:
            words = []
            for start, end, text in segment.words:
                chunk = ts_map.get_chunk_index((start + end) / 2)
                words.append(
                    (
                        ts_map.get_original_time(start, chunk),
                        ts_map.get_original_time(end, chunk),
                        text,
                    )
                )
            out.append(replace(segment, start=words[0][0], end=words[-1][1], words=tuple(words)))
        else:
            out.append(
                replace(
                    segment,
                    start=ts_map.get_original_time(segment.start),
                    end=ts_map.get_original_time(segment.end, is_end=True),
                )
            )
    return out


def _as_bytes(text: str | bytes) -> bytes:
    return text if isinstance(text, bytes) else text.encode("utf-8")


class _Model:
    """A whisper.cpp model, through pywhispercpp's native module (``_pywhispercpp``)."""

    def __init__(self, path: Path) -> None:
        import _pywhispercpp as pw  # on sys.path only after apple_gpu.use

        self._pw = pw
        params = pw.whisper_context_default_params()
        params.use_gpu = True
        whisper_log = Path(tempfile.gettempdir()) / "vibescribe-whisper-cpp.log"
        self._ctx = None
        with _stderr_to(whisper_log):
            ctx = pw.whisper_init_from_file_with_params(str(path), params)
        text = whisper_log.read_text(encoding="utf-8", errors="replace")
        whisper_log.unlink(missing_ok=True)
        log.info("whisper.cpp loading %s:\n%s", path.name, text.strip())
        if ctx is None or not loaded_ok(text):
            # Possibly a NULL context: never pass it to whisper.cpp, not even to free it.
            raise RuntimeError(f"whisper.cpp couldn't load {path.name} (see the log)")
        self._ctx = ctx
        self.device = gpu_device(text)
        if self.device is None:
            self.close()
            raise NoMetal("whisper.cpp found no GPU it could use.")

    def run(
        self, audio: np.ndarray, prompt: str | None, language: str | None, word_times: bool
    ) -> list[calls.Segment]:
        pw = self._pw
        params = pw.whisper_full_default_params(
            pw.whisper_sampling_strategy.WHISPER_SAMPLING_BEAM_SEARCH
        )
        # As faster-whisper is run (FasterWhisperEngine._options).
        settings = {
            "language": language or "auto",
            "initial_prompt": prompt or "",
            "beam_search": {"beam_size": 5, "patience": -1.0},
            "no_context": True,
            "token_timestamps": word_times,
            "print_progress": False,
            "print_realtime": False,
            "print_timestamps": False,
        }
        for name, value in settings.items():
            setattr(params, name, value)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        result = pw.whisper_full(self._ctx, params, audio, audio.size)
        if result not in (0, None):
            raise RuntimeError(f"whisper.cpp failed to transcribe (error {result})")
        segments = []
        for i in range(pw.whisper_full_n_segments(self._ctx)):
            text = _as_bytes(pw.whisper_full_get_segment_text(self._ctx, i))
            segments.append(
                calls.Segment(
                    pw.whisper_full_get_segment_t0(self._ctx, i) / 100,
                    pw.whisper_full_get_segment_t1(self._ctx, i) / 100,
                    text.decode("utf-8", errors="replace"),
                    words=self._words(i) if word_times else (),
                )
            )
        return segments

    def _words(self, segment: int) -> tuple[calls.Word, ...]:
        """The segment's words with times; none if whisper.cpp won't give them."""
        pw, ctx = self._pw, self._ctx
        try:
            eot = pw.whisper_token_eot(ctx)
            tokens = []
            for j in range(pw.whisper_full_n_tokens(ctx, segment)):
                data = pw.whisper_full_get_token_data(ctx, segment, j)
                if data.id >= eot:  # timestamps and other special tokens
                    continue
                # As bytes: a character can be split between two tokens, and
                # whisper_full_get_token_text would fail decoding half of it.
                text = _as_bytes(pw.whisper_token_to_bytes(ctx, data.id))
                tokens.append((data.t0 / 100, data.t1 / 100, text))
            return words_from_tokens(tokens)
        except Exception:
            log.warning("Couldn't read word times from whisper.cpp", exc_info=True)
            return ()

    def close(self) -> None:
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            self._pw.whisper_free(ctx)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class WhisperCppEngine(FasterWhisperEngine):
    id = "whisper-cpp"
    label = "Local (Apple Silicon GPU)"
    local = True

    def __init__(self, model: str) -> None:
        super().__init__(model, device="metal")
        self._cpp: _Model | None = None

    @classmethod
    def available(cls) -> bool:
        return apple_gpu.supported()

    @classmethod
    def from_settings(cls, settings: Settings) -> WhisperCppEngine:
        return cls(settings.model)

    def load(self, on_status: StatusCallback) -> None:
        name = self.model
        on_status(f"Loading {name} model on the GPU…")
        self.gpu_error = None
        cpp: _Model | None = None
        try:
            source = apple_gpu.find()
            if source is None:
                raise MissingRuntime()
            apple_gpu.use(source)
            path = model_path(name, on_status)
            on_status(f"Loading {name} model on the GPU…")
            cpp = _Model(path)
            # Warm-up, as for faster-whisper: Metal compiles its kernels on first use.
            cpp.run(np.zeros(8000, dtype=np.float32), None, "en", word_times=False)
            self._cpp = cpp
            self.active_device = "GPU"
            self.compute_type = "Metal"
            log.info("Loaded %s with whisper.cpp on the GPU (%s)", name, cpp.device)
            return
        except Exception as exc:
            if cpp is not None:
                # Loaded but failed its warm-up: free the GPU's memory before the
                # CPU model needs its own.
                cpp.close()
            self.gpu_error = gpu_error_message(exc)
            if isinstance(exc, MissingRuntime):
                log.info("whisper.cpp not found, using faster-whisper on the CPU")
            else:
                log.warning("GPU unavailable, using faster-whisper on the CPU", exc_info=True)
            on_status("GPU not available, loading on the CPU…")
        self._load_on_cpu(on_status)

    def model_size(self, model: str) -> int:
        if self.active_device == "CPU":  # fell back: the faster-whisper copy is used
            return super().model_size(model)
        return sum(p.stat().st_size for p in ggml_files(model))

    def text(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        if self._cpp is not None:
            chunks = speech_chunks(audio)
            if not chunks:
                return ""  # silence: nothing to transcribe
            try:
                speech = only_speech(audio, chunks)
                segments = self._cpp.run(speech, prompt, language, word_times=False)
                return "".join(s.text for s in segments).strip()
            except Exception as exc:
                self._fall_back(exc)
        return super().text(audio, prompt, language)

    def segments(
        self, audio: np.ndarray, prompt: str | None, language: str | None
    ) -> list[calls.Segment]:
        if self._cpp is not None:
            chunks = speech_chunks(audio)
            if not chunks:
                return []
            try:
                speech = only_speech(audio, chunks)
                segments = self._cpp.run(speech, prompt, language, word_times=True)
                return restore_times(segments, chunks)
            except Exception as exc:
                self._fall_back(exc)
        return super().segments(audio, prompt, language)

    def _fall_back(self, exc: Exception) -> None:
        """The GPU failed on a recording after loading: move to the CPU for it and the rest.

        Loads faster-whisper on the CPU (downloading the model if it has to),
        so the recording that failed is transcribed there rather than lost.
        Raises EngineError if that can't load either.
        """
        log.warning("whisper.cpp failed on the GPU; moving to the CPU", exc_info=True)
        self.gpu_error = gpu_error_message(exc)
        cpp, self._cpp = self._cpp, None
        if cpp is not None:
            cpp.close()
        self.active_device = None
        self._load_on_cpu(lambda status: None)
