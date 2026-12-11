"""faster-whisper on this computer: the default engine, fully offline once a model is downloaded."""

from __future__ import annotations

import functools
import importlib.util
import logging
import sys
from typing import TYPE_CHECKING

import numpy as np

from vibescribe import calls, cuda_libs, model_files
from vibescribe.engines.base import Engine, EngineError, StatusCallback
from vibescribe.model_files import model_roots, models_dir

if TYPE_CHECKING:
    from vibescribe.settings import Settings

log = logging.getLogger(__name__)

# Shown when the GPU can't be used, in the log and the Settings dialog.
GPU_HELP_URL = "https://github.com/jluster96/vibescribe#gpu-acceleration-nvidia"
# (device, compute type) on the CPU. On the GPU the compute type depends on
# the card: see gpu_compute_type.
_CPU = ("cpu", "int8")
# GPU compute types, fastest first. float16 needs Compute Capability 7.0 or
# newer (RTX cards); int8 also runs on 6.1 (GTX 10-series); float32 runs on all.
_GPU_COMPUTE_TYPES = ("float16", "int8_float16", "int8_float32", "int8", "float32")


class FasterWhisperEngine(Engine):
    id = "faster-whisper"
    label = "Local (offline)"
    local = True

    def __init__(self, model: str, device: str = "cpu") -> None:
        super().__init__()
        self.model = model
        self.device = device  # what was asked for: "cpu" or "cuda"
        # What the model runs on once loaded: "CPU" or "GPU".
        self.active_device: str | None = None
        # The compute type it was loaded with, such as "int8" or "float16".
        self.compute_type: str | None = None
        # Why the GPU was asked for but not used, for Settings.
        self.gpu_error: str | None = None
        self._model = None

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    @classmethod
    def from_settings(cls, settings: Settings) -> FasterWhisperEngine:
        use_gpu = settings.use_gpu and gpu_supported()
        return cls(settings.model, device="cuda" if use_gpu else "cpu")

    @property
    def key(self) -> tuple:
        return (self.id, self.model, self.device)

    @property
    def model_name(self) -> str:
        return self.model

    @classmethod
    def describe_model(cls, model: str) -> str:
        return f"{model} model"

    @property
    def device_used(self) -> str:
        return self.active_device or ""

    def describe(self) -> str:
        text = super().describe()
        return f"{text} (GPU)" if self.active_device == "GPU" else text

    def load(self, on_status: StatusCallback) -> None:
        name = self.model
        on_status(f"Loading {name} model…")
        self.gpu_error = None
        if self.device == "cuda":
            try:
                if cuda_libs.managed():
                    found = cuda_libs.find()
                    if found is None:
                        raise MissingLibraries()
                    cuda_libs.use(found)
                compute = gpu_compute_type()
                log.info("Loading %s on the GPU with compute type %s", name, compute)
                self._model = self._open(name, ("cuda", compute), on_status)
                self.active_device = "GPU"
                self.compute_type = compute
                return
            except Exception as exc:
                self.gpu_error = gpu_error_message(exc)
                if isinstance(exc, MissingLibraries):
                    log.info("GPU libraries not found, using the CPU")
                else:
                    log.warning("GPU unavailable, using the CPU (%s). See %s", exc, GPU_HELP_URL)
                on_status("GPU not available, loading on the CPU…")
        self._load_on_cpu(on_status)

    def _load_on_cpu(self, on_status: StatusCallback) -> None:
        """Load the model on the CPU: the default, and where a GPU that failed falls back to."""
        name = self.model
        try:
            self._model = self._open(name, _CPU, on_status)
            self.active_device = "CPU"
            self.compute_type = _CPU[1]
        except Exception as exc:
            log.exception("Failed to load model %s", name)
            raise EngineError(
                f"Couldn't load the {name} model. The first use of each model needs an "
                f"internet connection to download it. ({exc})"
            ) from exc

    def model_size(self, model: str) -> int:
        """Bytes the copy of ``model`` this engine uses takes; 0 if it isn't downloaded."""
        from vibescribe.models import MODELS

        return model_files.model_size(MODELS[model].repo) if model in MODELS else 0

    @staticmethod
    def _open(name: str, device: tuple[str, str], on_status: StatusCallback):  # noqa: ANN205
        """The model, from a local copy if there is one, warmed up."""
        # Imported here: it pulls in CTranslate2, which takes a moment, and
        # the window should appear immediately.
        from faster_whisper import WhisperModel

        kwargs = {"device": device[0], "compute_type": device[1]}
        model = None
        # Offline-first: use a local copy without touching the network.
        for root in model_roots():
            try:
                model = WhisperModel(name, download_root=str(root), local_files_only=True, **kwargs)
                break
            except Exception:
                continue
        if model is None:
            on_status(f"Downloading {name} model (one time only)…")
            model = WhisperModel(name, download_root=str(models_dir()), **kwargs)
        # Warm-up so the first real dictation isn't slower than the rest. On a
        # GPU this is also where missing CUDA libraries show up.
        segments, _ = model.transcribe(np.zeros(8000, dtype=np.float32), language="en")
        list(segments)
        return model

    def _loaded(self):  # noqa: ANN202
        if self._model is None:
            raise RuntimeError(self.load_error or "The Whisper model isn't loaded yet")
        return self._model

    @staticmethod
    def _options(prompt: str | None, language: str | None) -> dict:
        return {
            "language": language,
            "initial_prompt": prompt,
            "vad_filter": True,  # skip silence; reduces hallucinated text
            "condition_on_previous_text": False,
            "beam_size": 5,
        }

    def text(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        segments, _ = self._loaded().transcribe(audio, **self._options(prompt, language))
        return "".join(segment.text for segment in segments).strip()

    def segments(
        self, audio: np.ndarray, prompt: str | None, language: str | None
    ) -> list[calls.Segment]:
        options = {**self._options(prompt, language), "word_timestamps": True}
        segments, _ = self._loaded().transcribe(audio, **options)
        return [
            calls.Segment(
                s.start,
                s.end,
                s.text,
                words=tuple((w.start, w.end, w.word) for w in getattr(s, "words", None) or ()),
            )
            for s in segments
        ]


# --- NVIDIA GPU ---------------------------------------------------------------

NO_LIBRARIES = "NVIDIA's GPU libraries aren't on this computer."


class MissingLibraries(RuntimeError):
    """cuBLAS wasn't found anywhere (see ``cuda_libs.find``)."""

    def __init__(self) -> None:
        super().__init__(NO_LIBRARIES)


def gpu_supported() -> bool:
    """Whether this platform can run faster-whisper on a GPU at all (not macOS)."""
    return sys.platform != "darwin"


@functools.cache
def cuda_devices() -> int:
    """How many NVIDIA GPUs CTranslate2 can see (0 without a driver)."""
    if not gpu_supported():
        return 0
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count()
    except Exception:
        log.debug("Couldn't count CUDA devices", exc_info=True)
        return 0


def gpu_compute_type() -> str:
    """The fastest compute type the GPU supports, keeping float16 first.

    CTranslate2 raises an error for a compute type the card can't run (float16
    below Compute Capability 7.0), so it's chosen from what the card supports.
    If that can't be read, float16 is tried and its error explains why.
    """
    try:
        import ctranslate2

        supported = ctranslate2.get_supported_compute_types("cuda")
    except Exception:
        log.debug("Couldn't read the GPU's compute types", exc_info=True)
        return _GPU_COMPUTE_TYPES[0]
    for compute in _GPU_COMPUTE_TYPES:
        if compute in supported:
            return compute
    return _GPU_COMPUTE_TYPES[0]


def gpu_error_message(exc: Exception) -> str:
    """Why the GPU couldn't be used, in words for Settings."""
    if isinstance(exc, MissingLibraries):
        return NO_LIBRARIES
    text = str(exc)
    lowered = text.lower()
    if any(lib in lowered for lib in ("cublas", "cudnn", "cudart", ".dll", ".so")):
        return f"NVIDIA's GPU libraries couldn't be loaded: {text}"
    if "no cuda" in lowered or "cuda driver" in lowered or not cuda_devices():
        return "No NVIDIA GPU was found."
    return f"The GPU couldn't be used: {text}"


def device_status(engine: Engine) -> str:
    """What the local model runs on, for Settings: "Running on the GPU." and the like."""
    if not isinstance(engine, FasterWhisperEngine):
        return ""
    if engine.active_device is None:
        return "" if engine.load_error else "Loading…"
    if engine.active_device == "GPU":
        return f"Running on the GPU ({engine.compute_type})."
    if engine.gpu_error:
        return f"Running on the CPU. {engine.gpu_error}"
    return "Running on the CPU."
