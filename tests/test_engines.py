"""The speech engines and their registry (vibescribe.engines)."""

import threading

import numpy as np
import pytest

from vibescribe import apple_gpu, calls, cuda_libs, engines
from vibescribe import transcriber as tr
from vibescribe.engines import CloudEngine, Engine, EngineError, FasterWhisperEngine
from vibescribe.engines import local_whisper as lw
from vibescribe.settings import Settings


class FakeEngine(Engine):
    """An engine whose load and transcription are scripted by the test."""

    id = "fake"
    label = "Fake"
    local = True

    def __init__(self, model="m", load_error=None, text_error=None):
        super().__init__()
        self.model = model
        self.load_error_to_raise = load_error
        self.text_error = text_error
        self.loads = 0

    @classmethod
    def from_settings(cls, settings):
        return cls(settings.model)

    @property
    def key(self):
        return (self.id, self.model)

    @property
    def model_name(self):
        return self.model

    def load(self, on_status):
        self.loads += 1
        on_status("Loading fake…")
        if self.load_error_to_raise:
            raise EngineError(self.load_error_to_raise)

    def text(self, audio, prompt, language):
        if self.text_error:
            raise self.text_error
        if self.load_error:
            raise RuntimeError(self.load_error)
        return f"heard {self.model} ({language}, {prompt})"

    def segments(self, audio, prompt, language):
        return [calls.Segment(0.0, 1.0, f" {self.model}")]


def run(t, request):
    done = threading.Event()
    result = {}
    t.transcribe(request, lambda text, err: (result.update(text=text, err=err), done.set()))
    assert done.wait(5)
    return result


@pytest.fixture
def statuses():
    return []


@pytest.fixture
def t(statuses):
    transcriber = tr.Transcriber(on_status=statuses.append)
    yield transcriber
    transcriber.shutdown()


def test_load_reports_status_and_is_done_once(t, statuses):
    engine = FakeEngine()
    t.use(engine)
    t.use(engine)
    result = run(t, tr.Request(audio=np.zeros(10, np.float32), engine=engine, language="auto"))
    assert engine.loads == 1 and engine.loaded
    assert statuses == ["Loading fake…", "Ready", "Ready", "Transcribing…"]
    assert result == {"text": "heard m (None, None)", "err": None}


def test_a_load_error_is_shown_when_transcribing(t, statuses):
    engine = FakeEngine(load_error="Couldn't load the m model.")
    t.use(engine)
    result = run(t, tr.Request(audio=np.zeros(10, np.float32), engine=engine))
    assert statuses[:2] == ["Loading fake…", "Model failed to load"]
    assert not engine.loaded
    assert "Couldn't load the m model." in result["err"]


def test_a_failed_load_is_tried_again(t):
    engine = FakeEngine(load_error="offline")
    t.use(engine)
    t._put(("run", lambda: setattr(engine, "load_error_to_raise", None)))  # back online
    t.use(engine)
    assert run(t, tr.Request(audio=np.zeros(10, np.float32), engine=engine))["err"] is None
    assert engine.loads == 2


def test_transcription_errors_are_reported(t):
    engine = FakeEngine(text_error=ValueError("boom"))
    engine.loaded = True
    result = run(t, tr.Request(audio=np.zeros(10, np.float32), engine=engine, vocabulary="V"))
    assert result == {"text": None, "err": "Transcription failed: boom"}


def test_no_engine_is_an_error(t):
    assert "No speech engine" in run(t, tr.Request(audio=np.zeros(10, np.float32)))["err"]


# --- registry ----------------------------------------------------------------


def test_registry_offers_only_available_engines(monkeypatch):
    class Missing(FakeEngine):
        id = "missing"

        @classmethod
        def available(cls):
            return False

    class Broken(FakeEngine):
        id = "broken"

        @classmethod
        def available(cls):
            import not_a_real_package  # noqa: F401

    monkeypatch.setattr(engines, "ENGINES", (*engines.ENGINES, Missing, Broken))
    ids = [e.id for e in engines.available_engines()]
    assert ids == ["faster-whisper", "cloud"]


def test_migrate_id():
    assert engines.migrate_id("local") == "faster-whisper"
    assert engines.migrate_id("cloud") == "cloud"
    assert engines.migrate_id(3) == 3


def test_describe_model():
    assert engines.describe_model("faster-whisper", "small") == "small model"
    assert engines.describe_model("cloud", "whisper-1") == "whisper-1"


def test_cache_reuses_an_engine_for_the_same_settings():
    cache = engines.EngineCache()
    base = cache.get(Settings(model="base"))
    assert isinstance(base, FasterWhisperEngine)
    cloud_engine = cache.get(Settings(engine="cloud"))
    assert isinstance(cloud_engine, CloudEngine)
    # Back to Local with the same model: the loaded one is kept.
    assert cache.get(Settings(model="base")) is base
    assert cache.get(Settings(engine="cloud")) is cloud_engine
    assert cache.get(Settings(model="small")) is not base
    assert cache.get(Settings(engine="cloud", cloud_model="other")) is not cloud_engine


def test_gpu_setting_makes_a_new_engine(monkeypatch):
    monkeypatch.setattr(lw, "gpu_supported", lambda: True)
    # Not an Apple Silicon Mac, where the GPU means whisper.cpp (test_whisper_cpp.py).
    monkeypatch.setattr(apple_gpu, "supported", lambda: False)
    cache = engines.EngineCache()
    cpu = cache.get(Settings())
    gpu = cache.get(Settings(use_gpu=True))
    assert (cpu.device, gpu.device) == ("cpu", "cuda")
    monkeypatch.setattr(lw, "gpu_supported", lambda: False)  # macOS
    assert FasterWhisperEngine.from_settings(Settings(use_gpu=True)).device == "cpu"


# --- faster-whisper on the GPU -------------------------------------------------


class FakeWhisperModel:
    """Stands in for faster_whisper.WhisperModel; ``fail_on`` devices raise."""

    made = []
    fail_on = ()

    def __init__(self, name, device, compute_type, download_root, local_files_only=False):
        FakeWhisperModel.made.append((device, compute_type, local_files_only))
        self.device = device

    def transcribe(self, audio, **kwargs):
        if self.device in FakeWhisperModel.fail_on:
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
        return iter([]), None


@pytest.fixture
def whisper(monkeypatch, tmp_path):
    import faster_whisper

    FakeWhisperModel.made = []
    FakeWhisperModel.fail_on = ()
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(lw, "model_roots", lambda: [tmp_path])
    found = cuda_libs.Found(cuda_libs.PIP, (tmp_path,))
    monkeypatch.setattr(cuda_libs, "managed", lambda: True)  # as on Windows, whatever runs this
    monkeypatch.setattr(cuda_libs, "find", lambda: found)
    monkeypatch.setattr(cuda_libs, "use", lambda found: None)
    gpu_types(monkeypatch, RTX)
    return FakeWhisperModel


# What ctranslate2.get_supported_compute_types("cuda") returns on each kind of card.
RTX = {"float32", "int8_float32", "int8", "int8_bfloat16", "int8_float16", "float16", "bfloat16"}
PASCAL_6_1 = {"float32", "int8_float32", "int8"}  # GTX 10-series
PASCAL_6_0 = {"float32"}  # Tesla P100


def gpu_types(monkeypatch, supported):
    import ctranslate2

    def get_supported_compute_types(device):
        assert device == "cuda"
        if isinstance(supported, Exception):
            raise supported
        return supported

    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", get_supported_compute_types)


def test_loads_on_the_cpu_by_default(whisper):
    engine = FasterWhisperEngine("base")
    engine.load(lambda s: None)
    assert whisper.made == [("cpu", "int8", True)]
    assert engine.active_device == "CPU"
    assert engine.describe() == "base model"
    assert lw.device_status(engine) == "Running on the CPU."


def test_loads_on_the_gpu(whisper):
    engine = FasterWhisperEngine("base", device="cuda")
    engine.load(lambda s: None)
    assert whisper.made == [("cuda", "float16", True)]
    assert engine.active_device == "GPU"
    assert engine.compute_type == "float16"
    assert engine.describe() == "base model (GPU)"
    assert lw.device_status(engine) == "Running on the GPU (float16)."


@pytest.mark.parametrize(
    ("supported", "chosen"),
    [
        (RTX, "float16"),
        (PASCAL_6_1, "int8_float32"),
        (PASCAL_6_0, "float32"),
        # Can't tell: try float16, whose error then explains what's wrong.
        (set(), "float16"),
        (RuntimeError("CUDA driver version is insufficient"), "float16"),
    ],
)
def test_gpu_compute_type_fits_the_card(monkeypatch, supported, chosen):
    gpu_types(monkeypatch, supported)
    assert lw.gpu_compute_type() == chosen


def test_loads_on_an_older_gpu_with_int8(whisper, monkeypatch):
    gpu_types(monkeypatch, PASCAL_6_1)
    engine = FasterWhisperEngine("base", device="cuda")
    engine.load(lambda s: None)
    assert whisper.made == [("cuda", "int8_float32", True)]
    assert engine.active_device == "GPU"
    assert lw.device_status(engine) == "Running on the GPU (int8_float32)."


def test_falls_back_to_the_cpu_without_cuda_libraries(whisper, monkeypatch):
    monkeypatch.setattr(cuda_libs, "find", lambda: None)
    statuses = []
    engine = FasterWhisperEngine("base", device="cuda")
    engine.load(statuses.append)
    assert whisper.made == [("cpu", "int8", True)]  # the GPU isn't tried
    assert engine.active_device == "CPU"
    assert engine.gpu_error == lw.NO_LIBRARIES
    assert "GPU not available, loading on the CPU…" in statuses
    assert lw.device_status(engine) == f"Running on the CPU. {lw.NO_LIBRARIES}"


def test_outside_windows_ctranslate2_finds_cuda_itself(whisper, monkeypatch):
    monkeypatch.setattr(cuda_libs, "managed", lambda: False)  # Linux
    monkeypatch.setattr(cuda_libs, "find", lambda: pytest.fail("not looked for"))
    engine = FasterWhisperEngine("base", device="cuda")
    engine.load(lambda s: None)
    assert whisper.made == [("cuda", "float16", True)]
    assert engine.active_device == "GPU"


def test_falls_back_to_the_cpu_when_cuda_libraries_fail_to_load(whisper):
    whisper.fail_on = ("cuda",)
    engine = FasterWhisperEngine("base", device="cuda")
    engine.load(lambda s: None)
    assert [m[0] for m in whisper.made] == ["cuda", "cpu"]
    assert engine.active_device == "CPU"
    assert engine.gpu_error.startswith("NVIDIA's GPU libraries couldn't be loaded")


def test_a_model_that_wont_load_anywhere_raises(whisper):
    whisper.fail_on = ("cuda", "cpu")
    engine = FasterWhisperEngine("base", device="cuda")
    with pytest.raises(EngineError, match="Couldn't load the base model"):
        engine.load(lambda s: None)
    assert lw.device_status(engine) == "Loading…"
    engine.load_error = "failed"
    assert lw.device_status(engine) == ""


def test_device_status_is_empty_for_the_cloud():
    assert lw.device_status(CloudEngine()) == ""


def test_device_used_is_what_the_model_ran_on(whisper):
    engine = FasterWhisperEngine("base", device="cuda")
    assert engine.device_used == ""  # not loaded yet
    engine.load(lambda s: None)
    assert engine.device_used == "GPU"
    whisper.fail_on = ("cuda",)
    fallen_back = FasterWhisperEngine("base", device="cuda")
    fallen_back.load(lambda s: None)
    assert fallen_back.device_used == "CPU"
    assert CloudEngine().device_used == ""
