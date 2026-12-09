import threading

import numpy as np

from vibescribe import calls, cloud
from vibescribe import transcriber as tr
from vibescribe.engines import CloudEngine, FasterWhisperEngine
from vibescribe.models import MODELS, whisper_language


def local(model):
    """A faster-whisper engine with a stand-in model, as if loaded."""
    engine = FasterWhisperEngine("base")
    engine._model, engine.loaded = model, True
    return engine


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
    model = FakeModel()
    result = run(
        t,
        tr.Request(
            audio=np.zeros(16_000, np.float32),
            engine=local(model),
            language="auto",
            vocabulary=" PostgreSQL ",
        ),
    )
    assert result == {"text": "Hello there.", "err": None}
    kwargs = model.calls[0]
    assert kwargs["language"] is None
    assert kwargs["initial_prompt"] == "PostgreSQL"
    assert kwargs["vad_filter"] is True
    t.shutdown()


def test_error_when_model_not_loaded():
    t = tr.Transcriber(on_status=lambda s: None)
    result = run(t, tr.Request(audio=np.zeros(16_000, np.float32), engine=FasterWhisperEngine("x")))
    assert result["text"] is None
    assert "isn't loaded" in result["err"]
    t.shutdown()


def test_cloud_without_key(monkeypatch):
    monkeypatch.setattr(cloud, "get_api_key", lambda url: None)
    t = tr.Transcriber(on_status=lambda s: None)
    result = run(t, tr.Request(audio=np.zeros(16_000, np.float32), engine=CloudEngine()))
    assert "No API key" in result["err"]
    t.shutdown()


def test_model_names_are_faster_whisper_ids():
    from faster_whisper.utils import available_models

    assert set(MODELS) <= set(available_models())


def test_whisper_language():
    assert whisper_language("auto") is None
    assert whisper_language("en") == "en"


class TimedSegment:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class TwoTrackModel:
    """Answers the mic track and the system audio track differently."""

    def transcribe(self, audio, **kwargs):
        if audio[0] > 0:  # the mic track is marked with a positive first sample
            return iter([TimedSegment(0.0, 1.0, " Hi, can you hear me?")]), None
        return iter([TimedSegment(1.5, 2.5, " Yes, loud and clear.")]), None


def test_call_transcript_labels_both_sides():
    statuses = []
    t = tr.Transcriber(on_status=statuses.append)
    engine = local(TwoTrackModel())
    you = np.zeros(48_000, np.float32)
    you[0] = 0.1
    others = np.zeros(48_000, np.float32)
    result = run(t, tr.Request(audio=you, others_audio=others, engine=engine))
    assert result == {
        "text": "[00:00:00] You:\nHi, can you hear me?\n\n[00:00:01] Others:\nYes, loud and clear.",
        "err": None,
    }
    assert any("your side (1 of 2)" in s for s in statuses)
    assert any("the other side (2 of 2)" in s for s in statuses)
    t.shutdown()


class Word:
    def __init__(self, start, end, word):
        self.start, self.end, self.word = start, end, word


class OneLongSegmentModel:
    """The mic track as one segment either side of a silence, as Whisper's VAD gives it."""

    def __init__(self):
        self.options = []

    def transcribe(self, audio, **kwargs):
        self.options.append(kwargs)
        if audio[0] > 0:
            segment = TimedSegment(0.0, 11.0, " Testing, one two. Testing, three four.")
            segment.words = [
                Word(0.0, 0.6, " Testing,"),
                Word(0.7, 1.0, " one"),
                Word(1.1, 1.5, " two."),
                Word(9.0, 9.6, " Testing,"),
                Word(9.7, 10.2, " three"),
                Word(10.3, 11.0, " four."),
            ]
            return iter([segment]), None
        return iter([TimedSegment(4.0, 7.0, " Some video audio.")]), None


def test_call_splits_a_segment_around_the_other_side():
    t = tr.Transcriber(on_status=lambda s: None)
    model = OneLongSegmentModel()
    engine = local(model)
    you = np.zeros(16_000 * 12, np.float32)
    you[0] = 0.1
    others = np.zeros(16_000 * 12, np.float32)
    result = run(t, tr.Request(audio=you, others_audio=others, engine=engine))
    assert result["text"] == (
        "[00:00:00] You:\nTesting, one two.\n\n"
        "[00:00:04] Others:\nSome video audio.\n\n"
        "[00:00:09] You:\nTesting, three four."
    )
    assert all(o["word_timestamps"] for o in model.options)
    t.shutdown()


def test_call_with_nothing_played_skips_the_other_track():
    t = tr.Transcriber(on_status=lambda s: None)
    engine = local(TwoTrackModel())
    you = np.zeros(48_000, np.float32)
    you[0] = 0.1
    result = run(t, tr.Request(audio=you, others_audio=np.zeros(0, np.float32), engine=engine))
    assert result["text"] == "[00:00:00] You:\nHi, can you hear me?"
    t.shutdown()


def test_cloud_call_shifts_chunk_times(monkeypatch):
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    monkeypatch.setattr(calls, "chunk_bounds", lambda audio: [(0, 16_000), (16_000, 32_000)])
    calls_made = []

    def fake_segments(audio, **kwargs):
        calls_made.append(audio.size)
        n = len(calls_made)
        return [(0.2, 0.8, f"part {n}", ((0.2, 0.4, " part"), (0.5, 0.8, f" {n}")))]

    monkeypatch.setattr(cloud, "transcribe_segments", fake_segments)
    t = tr.Transcriber(on_status=lambda s: None)
    request = tr.Request(
        audio=np.zeros(32_000, np.float32),
        others_audio=np.zeros(0, np.float32),
        engine=CloudEngine(),
    )
    result = run(t, request)
    assert calls_made == [16_000, 16_000]
    assert result["text"] == "[00:00:00] You:\npart 1 part 2"
    t.shutdown()
