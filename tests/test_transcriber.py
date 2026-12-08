import threading

import numpy as np

from vibescribe import transcriber as tr
from vibescribe.models import MODELS, whisper_language


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter([FakeSegment(" Hello"), FakeSegment(" there.")]), None


def run(t, request):
    done = threading.Event()
    result = {}

    def on_done(text, err):
        result.update(text=text, err=err)
        done.set()

    t.transcribe(request, on_done)
    assert done.wait(5)
    return result


def test_local_transcription_options():
    t = tr.Transcriber(on_status=lambda s: None)
    t._model = FakeModel()
    result = run(
        t,
        tr.Request(audio=np.zeros(16_000, np.float32), language="auto", vocabulary=" PostgreSQL "),
    )
    assert result == {"text": "Hello there.", "err": None}
    kwargs = t._model.calls[0]
    assert kwargs["language"] is None
    assert kwargs["initial_prompt"] == "PostgreSQL"
    assert kwargs["vad_filter"] is True
    t.shutdown()


def test_error_when_model_not_loaded():
    t = tr.Transcriber(on_status=lambda s: None)
    result = run(t, tr.Request(audio=np.zeros(16_000, np.float32)))
    assert result["text"] is None
    assert "isn't loaded" in result["err"]
    t.shutdown()


def test_cloud_without_key(monkeypatch):
    monkeypatch.setattr(tr.cloud, "get_api_key", lambda url: None)
    t = tr.Transcriber(on_status=lambda s: None)
    result = run(t, tr.Request(audio=np.zeros(16_000, np.float32), engine="cloud"))
    assert "No API key" in result["err"]
    t.shutdown()


def test_model_names_are_faster_whisper_ids():
    from faster_whisper.utils import available_models

    assert set(MODELS) <= set(available_models())


def test_whisper_language():
    assert whisper_language("auto") is None
    assert whisper_language("en") == "en"
