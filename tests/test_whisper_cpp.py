"""whisper.cpp on the Apple Silicon GPU (engines.whisper_cpp), with a stand-in for its native
module and for faster-whisper, so it runs anywhere."""

import os
import sys
import types

import numpy as np
import pytest

from vibescribe import apple_gpu, calls, downloads, engines
from vibescribe.engines import FasterWhisperEngine, WhisperCppEngine
from vibescribe.engines import local_whisper as lw
from vibescribe.engines import whisper_cpp as wc
from vibescribe.settings import Settings

GPU_LOG = (
    b"whisper_init_with_params_no_state: use gpu    = 1\n"
    b"whisper_backend_init_gpu: found GPU device 0: MTL0 (type: 1, cnt: 1)\n"
    b"whisper_backend_init_gpu: using MTL0 backend\n"
    b"whisper_init_state: compute buffer (decode) =   97.28 MB\n"
)
# whisper.cpp still loads the model, on its own CPU backend.
NO_GPU_LOG = (
    b"whisper_backend_init_gpu: no GPU found\n"
    b"whisper_init_state: compute buffer (decode) =   97.28 MB\n"
)
EOT = 50257


class Token:
    def __init__(self, token_id, t0, t1):
        self.id, self.t0, self.t1 = token_id, t0, t1


def fake_native(log=GPU_LOG, segments=None):
    """A stand-in for ``_pywhispercpp``: ``segments`` are (t0, t1, text, tokens) in
    centiseconds, tokens (id, t0, t1, text bytes)."""
    segments = segments or [
        (
            0,
            150,
            b" Hello world.",
            [(1, 0, 60, b" Hello"), (2, 60, 150, b" world."), (EOT, 0, 0, b"")],
        )
    ]
    pw = types.ModuleType("_pywhispercpp")
    pw.calls = []
    pw.whisper_context_default_params = lambda: types.SimpleNamespace(use_gpu=False)

    def init(path, params):
        os.write(2, log)  # whisper.cpp logs to stderr from native code
        pw.calls.append(("init", path, params.use_gpu))
        return "ctx"

    pw.whisper_init_from_file_with_params = init
    pw.whisper_sampling_strategy = types.SimpleNamespace(WHISPER_SAMPLING_BEAM_SEARCH=1)
    pw.whisper_full_default_params = lambda strategy: types.SimpleNamespace(strategy=strategy)

    def full(ctx, params, audio, n):
        assert audio.dtype == np.float32 and audio.size == n
        pw.calls.append(("full", vars(params)))
        return 0

    pw.whisper_full = full
    pw.whisper_full_n_segments = lambda ctx: len(segments)
    pw.whisper_full_get_segment_t0 = lambda ctx, i: segments[i][0]
    pw.whisper_full_get_segment_t1 = lambda ctx, i: segments[i][1]
    pw.whisper_full_get_segment_text = lambda ctx, i: segments[i][2]
    pw.whisper_full_n_tokens = lambda ctx, i: len(segments[i][3])
    pw.whisper_full_get_token_data = lambda ctx, i, j: Token(*segments[i][3][j][:3])
    by_id = {t[0]: t[3] for s in segments for t in s[3]}

    def token_text(ctx, i, j):
        # Like the real binding: a const char * that pybind11 decodes, so half a
        # UTF-8 character fails.
        return segments[i][3][j][3].decode("utf-8")

    pw.whisper_full_get_token_text = token_text
    pw.whisper_token_to_bytes = lambda ctx, token_id: by_id[token_id]
    pw.whisper_token_eot = lambda ctx: EOT
    pw.whisper_free = lambda ctx: pw.calls.append(("free", ctx))
    return pw


class FakeWhisperModel:
    """faster-whisper on the CPU, where everything falls back to."""

    made = []

    def __init__(self, name, device, compute_type, download_root, local_files_only=False):
        FakeWhisperModel.made.append((name, device))

    def transcribe(self, audio, **kwargs):
        return iter([types.SimpleNamespace(text=" on the CPU", start=0, end=1, words=())]), None


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """An Apple Silicon Mac with whisper.cpp installed and the base model downloaded."""
    import faster_whisper

    FakeWhisperModel.made = []
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(lw, "model_roots", lambda: [tmp_path])
    monkeypatch.setattr(wc, "model_roots", lambda: [tmp_path])
    monkeypatch.setattr(wc, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(apple_gpu, "supported", lambda: True)
    monkeypatch.setattr(apple_gpu, "find", lambda: apple_gpu.PIP)
    monkeypatch.setattr(apple_gpu, "use", lambda source: None)
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake_native())
    monkeypatch.setattr(
        downloads, "download_file", lambda *a, **k: pytest.fail("nothing should download")
    )
    # All of it is speech, unless a test says otherwise (see the silence tests).
    monkeypatch.setattr(wc, "speech_chunks", lambda audio: [{"start": 0, "end": len(audio)}])
    put_model(tmp_path, "base")
    return tmp_path


def put_model(root, model):
    ggml = wc.GGML_MODELS[model]
    path = root / wc.FOLDER / ggml.file
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.truncate(ggml.size)  # sparse: the size is what's checked
    return path


def loaded(model="base"):
    statuses = []
    engine = WhisperCppEngine(model)
    engine.load(statuses.append)
    return engine, statuses


# --- choosing the engine -------------------------------------------------------


def test_gpu_switch_on_apple_silicon_picks_whisper_cpp(monkeypatch):
    monkeypatch.setattr(apple_gpu, "supported", lambda: True)
    cache = engines.EngineCache()
    cpu = cache.get(Settings(model="base"))
    assert type(cpu) is FasterWhisperEngine and cpu.device == "cpu"
    gpu = cache.get(Settings(model="base", use_gpu=True))
    assert type(gpu) is WhisperCppEngine
    assert cache.get(Settings(model="base", use_gpu=True)) is gpu
    # One local model at a time: back on the CPU, the GPU one isn't kept.
    assert cache.get(Settings(model="base")) is not cpu
    assert cache.get(Settings(model="base", use_gpu=True)) is not gpu
    assert type(cache.get(Settings(engine="cloud", use_gpu=True))).__name__ == "CloudEngine"


def test_intel_macs_and_other_platforms_dont_get_it(monkeypatch):
    monkeypatch.setattr(apple_gpu, "supported", lambda: False)
    monkeypatch.setattr(lw, "gpu_supported", lambda: False)  # macOS
    engine = engines.EngineCache().get(Settings(use_gpu=True))
    assert type(engine) is FasterWhisperEngine and engine.device == "cpu"


def test_it_is_never_offered_as_an_engine_but_history_can_name_it(monkeypatch):
    monkeypatch.setattr(apple_gpu, "supported", lambda: True)
    assert WhisperCppEngine not in engines.available_engines()
    assert Settings.from_dict({"engine": "whisper-cpp"}).engine == "faster-whisper"
    assert engines.describe_model("whisper-cpp", "turbo") == "turbo model"


# --- on the GPU ------------------------------------------------------------------


def test_loads_on_the_gpu(mac):
    engine, statuses = loaded()
    pw = sys.modules["_pywhispercpp"]
    assert pw.calls[0] == ("init", str(mac / wc.FOLDER / "ggml-base.bin"), True)
    assert engine.active_device == "GPU"
    assert engine.gpu_error is None
    assert engine.describe() == "base model (GPU)"
    assert lw.device_status(engine) == "Running on the GPU (Metal)."
    assert engine.device_used == "GPU"
    assert statuses[0] == "Loading base model on the GPU…"
    assert FakeWhisperModel.made == []  # faster-whisper isn't loaded too


def test_transcribes_as_faster_whisper_does(mac):
    engine, _ = loaded()
    assert engine.text(np.zeros(16000), "PostgreSQL", "en") == "Hello world."
    params = sys.modules["_pywhispercpp"].calls[-1][1]
    assert params["initial_prompt"] == "PostgreSQL"
    assert params["language"] == "en"
    assert params["beam_search"]["beam_size"] == 5
    assert params["no_context"] is True
    assert params["token_timestamps"] is False
    engine.text(np.zeros(16000), None, None)
    params = sys.modules["_pywhispercpp"].calls[-1][1]
    assert (params["language"], params["initial_prompt"]) == ("auto", "")


def test_call_segments_have_word_times(mac):
    engine, _ = loaded()
    (segment,) = engine.segments(np.zeros(16000), None, "en")
    assert sys.modules["_pywhispercpp"].calls[-1][1]["token_timestamps"] is True
    assert (segment.start, segment.end, segment.text) == (0.0, 1.5, " Hello world.")
    assert segment.words == ((0.0, 0.6, " Hello"), (0.6, 1.5, " world."))


def test_segments_without_word_times_if_whisper_cpp_wont_give_them(mac):
    engine, _ = loaded()

    def broken(ctx, i, j):
        raise UnicodeDecodeError("utf-8", b"\xe2", 0, 1, "unexpected end of data")

    sys.modules["_pywhispercpp"].whisper_token_to_bytes = broken
    (segment,) = engine.segments(np.zeros(16000), None, "en")
    assert segment.text == " Hello world." and segment.words == ()


def test_downloads_a_model_the_first_time(mac, monkeypatch):
    fetched = []

    def download_file(file, target, label, on_progress):
        fetched.append((file.url, target, label))
        on_progress(file.size, file.size)
        return put_model(mac, "small")

    monkeypatch.setattr(downloads, "download_file", download_file)
    engine, statuses = loaded("small")
    assert engine.active_device == "GPU"
    ((url, target, label),) = fetched
    assert url.endswith(f"/{wc.REVISION}/ggml-small.bin")  # a pinned revision
    assert target == mac / wc.FOLDER / "ggml-small.bin"
    assert "Downloading small model for the GPU (one time only)… 100%" in statuses
    # Once downloaded, it's used from there.
    monkeypatch.setattr(downloads, "download_file", lambda *a, **k: pytest.fail("again"))
    assert loaded("small")[0].active_device == "GPU"


def test_a_partly_downloaded_model_isnt_used(mac):
    path = put_model(mac, "tiny")
    with path.open("r+b") as f:
        f.truncate(1000)
    assert wc.ggml_files("tiny") == []


# --- falling back to the CPU -----------------------------------------------------


def test_without_whisper_cpp_it_runs_on_the_cpu_and_downloads_nothing(mac, monkeypatch):
    monkeypatch.setattr(apple_gpu, "find", lambda: None)
    engine, statuses = loaded()
    assert engine.active_device == "CPU"
    assert engine.gpu_error == wc.NO_RUNTIME
    assert FakeWhisperModel.made == [("base", "cpu")]
    assert "GPU not available, loading on the CPU…" in statuses
    assert lw.device_status(engine) == f"Running on the CPU. {wc.NO_RUNTIME}"
    assert engine.text(np.zeros(16000), None, "en") == "on the CPU"
    assert engine.describe() == "base model"


def test_a_failed_model_download_falls_back_to_the_cpu(mac, monkeypatch):
    def download_file(*args, **kwargs):
        raise downloads.DownloadError(
            "Couldn't download the small model. Check the internet connection."
        )

    monkeypatch.setattr(downloads, "download_file", download_file)
    engine, _ = loaded("small")
    assert engine.active_device == "CPU"
    assert engine.gpu_error == "Couldn't download the small model. Check the internet connection."


def test_no_metal_device_falls_back_to_the_cpu(mac, monkeypatch):
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake_native(log=NO_GPU_LOG))
    engine, _ = loaded()
    assert engine.active_device == "CPU"
    assert engine.gpu_error == "whisper.cpp found no GPU it could use."
    assert ("free", "ctx") in sys.modules["_pywhispercpp"].calls


def test_a_broken_whisper_cpp_falls_back_to_the_cpu(mac, monkeypatch):
    monkeypatch.setitem(sys.modules, "_pywhispercpp", None)  # import fails
    engine, _ = loaded()
    assert engine.active_device == "CPU"
    assert engine.gpu_error.startswith("The Apple Silicon engine couldn't be loaded")


def test_a_failure_while_warming_up_falls_back_to_the_cpu(mac, monkeypatch):
    pw = fake_native()
    pw.whisper_full = lambda *args: -6
    monkeypatch.setitem(sys.modules, "_pywhispercpp", pw)
    order = []
    pw.whisper_free = lambda ctx: order.append("free GPU model")
    real_model = FakeWhisperModel.__init__

    def cpu_model(self, *args, **kwargs):
        order.append("load CPU model")
        real_model(self, *args, **kwargs)

    monkeypatch.setattr(FakeWhisperModel, "__init__", cpu_model)
    engine, _ = loaded()
    assert engine.active_device == "CPU"
    assert engine.gpu_error.startswith("The GPU couldn't be used: whisper.cpp failed")
    # The GPU's memory is freed before the CPU model loads, not after.
    assert order == ["free GPU model", "load CPU model"]


def test_model_size_is_the_copy_in_use(mac, monkeypatch):
    engine = WhisperCppEngine("base")
    assert engine.model_size("base") == wc.GGML_MODELS["base"].size
    assert engine.model_size("small") == 0
    monkeypatch.setattr(apple_gpu, "find", lambda: None)
    engine.load(lambda s: None)  # on the CPU: faster-whisper's copy is the one used
    monkeypatch.setattr(lw.model_files, "model_size", lambda repo: 123)
    assert engine.model_size("base") == 123


def test_delete_model_deletes_only_its_file(mac):
    put_model(mac, "small")
    other = mac / wc.FOLDER / "notes.txt"
    other.write_text("keep")
    assert wc.delete_model("small") == wc.GGML_MODELS["small"].size
    assert wc.ggml_files("small") == []
    assert wc.ggml_files("base") and other.exists()
    assert wc.delete_model("small") == 0


# --- pure parts ------------------------------------------------------------------


def test_words_from_tokens():
    tokens = [
        (0.0, 0.2, b" Kub"),
        (0.2, 0.5, b"ernetes"),
        (0.5, 0.6, b" caf\xc3"),  # "é" split between two tokens
        (0.6, 0.7, b"\xa9."),
        (0.7, 0.7, b" "),
    ]
    assert wc.words_from_tokens(tokens) == ((0.0, 0.5, " Kubernetes"), (0.5, 0.7, " café."))
    assert wc.words_from_tokens([]) == ()
    # A first token without a space still starts a word; times never run backwards.
    assert wc.words_from_tokens([(1.0, 0.9, b"Hi")]) == ((1.0, 1.0, "Hi"),)


def test_gpu_device_from_the_log():
    assert wc.gpu_device(GPU_LOG.decode()) == "MTL0"
    assert wc.gpu_device(NO_GPU_LOG.decode()) is None
    assert wc.gpu_device("") is None


def test_every_model_settings_offers_has_a_ggml_file():
    from vibescribe.models import MODELS

    assert set(wc.GGML_MODELS) == set(MODELS)


def test_segments_are_calls_segments(mac):
    engine, _ = loaded()
    assert all(isinstance(s, calls.Segment) for s in engine.segments(np.zeros(10), None, "en"))


@pytest.mark.parametrize("call", ["text", "segments"])
def test_a_gpu_failure_while_transcribing_redoes_it_on_the_cpu(mac, call):
    engine, _ = loaded()
    pw = sys.modules["_pywhispercpp"]

    def full(*args):
        raise RuntimeError("ggml_metal: command buffer 0 failed with status 5")

    pw.whisper_full = full
    result = getattr(engine, call)(np.zeros(16000), None, "en")
    if call == "text":
        assert result == "on the CPU"
    else:
        assert [s.text for s in result] == [" on the CPU"]
    assert FakeWhisperModel.made == [("base", "cpu")]
    assert engine.active_device == "CPU"
    assert engine.gpu_error.startswith("The GPU couldn't be used: ggml_metal")
    assert ("free", "ctx") in pw.calls
    assert lw.device_status(engine).startswith("Running on the CPU. The GPU couldn't be used")
    assert engine.device_used == "CPU"  # what history records for this recording
    # The rest stay on the CPU, without trying the GPU again.
    assert engine.text(np.zeros(16000), None, "en") == "on the CPU"
    assert FakeWhisperModel.made == [("base", "cpu")]


# --- the silence filter ------------------------------------------------------------


def test_silence_isnt_sent_to_whisper_cpp(mac, monkeypatch):
    monkeypatch.setattr(wc, "speech_chunks", lambda audio: [])
    engine, _ = loaded()
    pw = sys.modules["_pywhispercpp"]
    runs = len(pw.calls)
    assert engine.text(np.zeros(16000, dtype=np.float32), None, "en") == ""
    assert engine.segments(np.zeros(16000, dtype=np.float32), None, "en") == []
    assert len(pw.calls) == runs  # whisper.cpp wasn't run, so it can't make up text
    assert engine.active_device == "GPU"


def test_the_real_filter_finds_no_speech_in_silence():
    # faster-whisper's Silero model, as shipped; float64 input is fine too.
    assert wc.speech_chunks(np.zeros(3 * 16000)) == []
    assert wc.speech_chunks(np.zeros(3 * 16000, dtype=np.float32)) == []


def test_only_speech_is_sent_and_times_are_put_back(mac, monkeypatch):
    # Speech from 1 s to 2 s and from 4 s to 5 s of a 6 s recording.
    chunks = [{"start": 16000, "end": 32000}, {"start": 64000, "end": 80000}]
    monkeypatch.setattr(wc, "speech_chunks", lambda audio: chunks)
    sent = []
    segments = [
        (0, 180, b" One two.", [(1, 0, 50, b" One"), (2, 150, 180, b" two.")]),
    ]
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake_native(segments=segments))
    engine, _ = loaded()
    pw = sys.modules["_pywhispercpp"]
    real_full = pw.whisper_full

    def full(ctx, params, audio, n):
        sent.append(n)
        return real_full(ctx, params, audio, n)

    pw.whisper_full = full
    (segment,) = engine.segments(np.zeros(6 * 16000, dtype=np.float32), None, "en")
    assert sent == [32000]  # 2 s of speech, not 6 s
    # " One" at 0–0.5 s of speech is 1–1.5 s; " two." at 1.5–1.8 s is 4.5–4.8 s.
    assert segment.words == ((1.0, 1.5, " One"), (4.5, 4.8, " two."))
    assert (segment.start, segment.end) == (1.0, 4.8)


def test_restore_times_without_words():
    chunks = [{"start": 16000, "end": 32000}, {"start": 64000, "end": 80000}]
    (segment,) = wc.restore_times([calls.Segment(0.5, 1.5, " hi")], chunks)
    assert (segment.start, segment.end) == (1.5, 4.5)


def test_a_character_split_between_tokens_keeps_word_times(mac, monkeypatch):
    segments = [
        (
            0,
            120,
            " Un café.".encode(),
            [(1, 0, 40, b" Un"), (2, 40, 90, b" caf\xc3"), (3, 90, 120, b"\xa9.")],
        )
    ]
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake_native(segments=segments))
    engine, _ = loaded()
    (segment,) = engine.segments(np.zeros(16000, dtype=np.float32), None, "fr")
    assert segment.words == ((0.0, 0.4, " Un"), (0.4, 1.2, " café."))


def test_a_model_whisper_cpp_couldnt_set_up_is_never_used(mac, monkeypatch):
    # The backend was picked, then allocating a buffer failed: the binding still
    # returns a context object, holding NULL.
    failed = (
        b"whisper_backend_init_gpu: using MTL0 backend\n"
        b"whisper_init_state: failed to init decoder allocator\n"
    )
    pw = fake_native(log=failed)
    used = []
    pw.whisper_full = lambda *args: used.append("full")
    pw.whisper_free = lambda ctx: used.append("free")
    monkeypatch.setitem(sys.modules, "_pywhispercpp", pw)
    engine, _ = loaded()
    assert used == []  # neither run nor freed
    assert engine.active_device == "CPU"
    assert engine.gpu_error.startswith("The GPU couldn't be used: whisper.cpp couldn't load")


def test_loaded_ok():
    assert wc.loaded_ok(GPU_LOG.decode())
    assert not wc.loaded_ok("whisper_init_state: failed to init decoder allocator\n")
    assert not wc.loaded_ok("")


def test_tidy_deletes_stopped_model_downloads_only(mac):
    stopped = mac / wc.FOLDER / f"{downloads.PARTIAL_PREFIX}xyz"
    stopped.write_bytes(b"x" * 100)
    wc.tidy()
    assert not stopped.exists()
    assert wc.ggml_files("base")  # the finished model stays
