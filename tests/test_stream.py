"""Transcribing a recording chunk by chunk while it's made (Transcriber.stream)."""

import threading

import numpy as np
import pytest

from vibescribe import cloud
from vibescribe import transcriber as tr
from vibescribe.chunker import Chunk
from vibescribe.engines import CloudEngine, FasterWhisperEngine

RATE = 16_000


def loud(seconds):
    return (np.random.default_rng(0).standard_normal(int(seconds * RATE)) * 0.1).astype(np.float32)


class Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class ChunkModel:
    """Says "Part N." for the Nth chunk, and remembers each prompt."""

    def __init__(self):
        self.prompts = []

    def transcribe(self, audio, **kwargs):
        self.prompts.append(kwargs.get("initial_prompt"))
        n = len(self.prompts)
        return iter([Seg(0.5, 1.5, f" Part {n}.")]), None


@pytest.fixture
def t():
    transcriber = tr.Transcriber(on_status=lambda s: None)
    yield transcriber
    transcriber.shutdown()


def local(model, name="base"):
    """A faster-whisper engine with a stand-in model, as if loaded."""
    engine = FasterWhisperEngine(name)
    engine._model, engine.loaded = model, True
    return engine


def finish(stream):
    done = threading.Event()
    result = {}

    def on_done(text, err):
        result.update(text=text, err=err)
        done.set()

    stream.finish(on_done)
    assert done.wait(5)
    return result


def test_dictation_chunks_join_in_order_with_context(t):
    model = ChunkModel()
    progress = []
    stream = t.stream(
        tr.Request(engine=local(model), vocabulary="Kubernetes"), on_progress=progress.append
    )
    stream.add(0, Chunk(0.0, loud(8)))
    stream.add(0, Chunk(8.0, loud(6)))
    assert finish(stream) == {"text": "Part 1. Part 2.", "err": None}
    # The second chunk is told how the first one ended, after the vocabulary.
    # (Its full stop is left out: it may not have ended the sentence.)
    assert model.prompts == ["Kubernetes", "Kubernetes Part 1"]
    assert progress == [8.0, 14.0]


def test_a_stream_keeps_the_engine_it_started_with(t):
    first, second = ChunkModel(), ChunkModel()
    stream = t.stream(tr.Request(engine=local(first, "base")))
    stream.add(0, Chunk(0.0, loud(8)))
    t.use(local(second, "small"))  # another model picked in Settings mid-recording
    stream.add(0, Chunk(8.0, loud(8)))
    assert finish(stream)["text"] == "Part 1. Part 2."
    assert len(first.prompts) == 2 and second.prompts == []
    assert stream.request.engine.model_name == "base"


def test_silent_chunks_are_not_sent(t):
    model = ChunkModel()
    stream = t.stream(tr.Request(engine=local(model)))
    stream.add(0, Chunk(0.0, np.zeros(8 * RATE, np.float32)))
    stream.add(0, Chunk(8.0, loud(3)))
    assert finish(stream)["text"] == "Part 1."
    assert len(model.prompts) == 1


def test_call_chunks_land_on_the_call_timeline(t):
    model = ChunkModel()
    stream = t.stream(tr.Request(engine=local(model)), tracks=2)
    stream.add(0, Chunk(0.0, loud(25)))  # part 1 at 0:00
    stream.add(1, Chunk(0.0, loud(25)))  # part 2 at 0:00
    stream.add(0, Chunk(25.0, loud(20)))  # part 3 at 0:25
    assert finish(stream)["text"] == (
        "[00:00:00] You:\nPart 1.\n\n[00:00:00] Others:\nPart 2.\n\n[00:00:25] You:\nPart 3."
    )


def test_cancel_skips_the_chunks_still_waiting(t):
    model = ChunkModel()
    gate = threading.Event()
    t._put(("run", gate.wait))  # hold the worker until the stream is cancelled
    stream = t.stream(tr.Request(engine=local(model)))
    stream.add(0, Chunk(0.0, loud(5)))
    stream.cancel()
    gate.set()
    assert finish(stream) == {"text": None, "err": None}
    assert model.prompts == []


def cloud_request():
    return tr.Request(engine=CloudEngine())


def test_a_failed_cloud_chunk_is_tried_again(t, monkeypatch):
    monkeypatch.setattr(tr, "RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    attempts = []

    def flaky(audio, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise cloud.CloudError("Couldn't reach the API", retryable=True)
        return "Got it."

    monkeypatch.setattr(cloud, "transcribe", flaky)
    stream = t.stream(cloud_request())
    stream.add(0, Chunk(0.0, loud(5)))
    assert finish(stream) == {"text": "Got it.", "err": None}
    assert len(attempts) == 3


def test_a_chunk_that_keeps_failing_is_marked_and_the_rest_kept(t, monkeypatch):
    monkeypatch.setattr(tr, "RETRY_DELAYS", (0.0,))
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    calls = []

    def second_fails(audio, **kwargs):
        calls.append(1)
        if len(calls) in (2, 3):  # the second chunk, and its retry
            raise cloud.CloudError("API error 500: boom", retryable=True)
        return f"Chunk {len(calls)}."

    monkeypatch.setattr(cloud, "transcribe", second_fails)
    stream = t.stream(cloud_request())
    for start in (0.0, 8.0, 16.0):
        stream.add(0, Chunk(start, loud(8)))
    assert finish(stream)["text"] == ("Chunk 1. [transcription failed 00:00:08–00:00:16] Chunk 4.")


def test_empty_text_and_a_failure_is_an_error_not_a_transcript_of_notes(t, monkeypatch):
    # Whisper heard nothing in a chunk with sound: that's not text that worked,
    # so the failure is reported, and no note is typed or pasted.
    monkeypatch.setattr(tr, "RETRY_DELAYS", ())
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    answers = iter(["", cloud.CloudError("API error 500: boom")])

    def answer(audio, **kwargs):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(cloud, "transcribe", answer)
    stream = t.stream(cloud_request())
    for start in (0.0, 8.0):
        stream.add(0, Chunk(start, loud(8)))
    assert finish(stream) == {"text": None, "err": "API error 500: boom"}


def test_failure_notes_stay_out_of_the_context(t, monkeypatch):
    monkeypatch.setattr(tr, "RETRY_DELAYS", ())
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    answers = iter(["One.", cloud.CloudError("API error 500: boom"), "Three.", "Four."])
    prompts = []

    def answer(audio, prompt=None, **kwargs):
        prompts.append(prompt)
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(cloud, "transcribe", answer)
    stream = t.stream(cloud_request())
    for start in (0.0, 8.0, 16.0, 24.0):
        stream.add(0, Chunk(start, loud(8)))
    text = finish(stream)["text"]
    assert text == "One. [transcription failed 00:00:08–00:00:16] Three. Four."
    assert prompts[-1] == "One. Three"  # the note is in the transcript, not the prompt


def test_a_bad_key_is_not_retried_and_reported_when_nothing_worked(t, monkeypatch):
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    attempts = []

    def rejected(audio, **kwargs):
        attempts.append(1)
        raise cloud.CloudError("The API key was rejected (401). Check it in Settings.")

    monkeypatch.setattr(cloud, "transcribe", rejected)
    stream = t.stream(cloud_request())
    stream.add(0, Chunk(0.0, loud(5)))
    stream.add(0, Chunk(5.0, loud(5)))
    result = finish(stream)
    assert result["text"] is None
    assert "rejected" in result["err"]
    assert len(attempts) == 2  # once per chunk


def test_a_failed_call_chunk_is_marked_in_that_sides_turn(t, monkeypatch):
    class FailsOnOthers(ChunkModel):
        def transcribe(self, audio, **kwargs):
            if audio[0] == 0:  # the others' track starts with a zero sample here
                raise RuntimeError("out of memory")
            return super().transcribe(audio, **kwargs)

    model = FailsOnOthers()
    you = loud(25)
    others = loud(25)
    others[0] = 0.0
    stream = t.stream(tr.Request(engine=local(model)), tracks=2)
    stream.add(0, Chunk(0.0, you))
    stream.add(1, Chunk(0.0, others))
    assert finish(stream)["text"] == (
        # The gap covers the whole chunk, so it starts before your first words.
        "[00:00:00] Others:\n[transcription failed 00:00:00–00:00:25]\n\n[00:00:00] You:\nPart 1."
    )


def test_context_prompt():
    assert tr.context_prompt("", "") is None
    assert tr.context_prompt(" Vocab ", "") == "Vocab"
    long = "word " * 100
    prompt = tr.context_prompt("V", long, limit=20)
    assert prompt.startswith("V word")
    assert len(prompt) <= 22


def test_cloud_errors_say_whether_to_retry():
    import io
    import urllib.error

    def http(code):
        return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b"{}"))

    def fails_with(exc):
        def urlopen(*args, **kwargs):
            raise exc

        return urlopen

    for code, retry in ((500, True), (429, True), (408, True), (401, False), (400, False)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cloud.urllib.request, "urlopen", fails_with(http(code)))
            with pytest.raises(cloud.CloudError) as info:
                cloud.transcribe(np.zeros(RATE, np.float32), "http://x", "m", "k")
        assert info.value.retryable is retry, code


# --- telling the others apart ---------------------------------------------------


class TwoVoiceModel:
    """Whisper stand-in: each chunk is two words, one per half, from two voices."""

    def transcribe(self, audio, **kwargs):
        half = audio.size / RATE / 2
        seg = Seg(0.0, 2 * half, " First second.")
        seg.words = [Word(0.1, half - 0.1, " First"), Word(half + 0.1, 2 * half - 0.1, " second.")]
        return iter([seg]), None


class Word:
    def __init__(self, start, end, word):
        self.start, self.end, self.word = start, end, word


class LoudnessVoices:
    """Speaker-model stand-in: quiet audio is one voice, loud audio another."""

    def __init__(self):
        self.clips = 0

    def embed(self, clips):
        self.clips += len(clips)
        rms = [float(np.sqrt(np.mean(np.square(c)))) for c in clips]
        return np.array([[1.0, 0.0] if r < 0.2 else [0.0, 1.0] for r in rms])


def two_voices(first_loud, seconds=10):
    """Half quiet (0.1), half loud (0.4), or the other way round."""
    rng = np.random.default_rng(0)
    half = int(seconds / 2 * RATE)
    a, b = (0.4, 0.1) if first_loud else (0.1, 0.4)
    return np.concatenate([rng.standard_normal(half) * a, rng.standard_normal(half) * b]).astype(
        np.float32
    )


def test_others_are_labelled_consistently_across_chunks(t):
    model = TwoVoiceModel()
    voices = LoudnessVoices()
    t._speaker_model = lambda: voices
    stream = t.stream(tr.Request(engine=local(model), speakers=True), tracks=2)
    stream.add(1, Chunk(0.0, two_voices(first_loud=True)))  # loud, then quiet
    stream.add(1, Chunk(10.0, two_voices(first_loud=False)))  # quiet, then loud
    text = finish(stream)["text"]
    # Speaker 1 is whoever spoke first (the loud voice), in both chunks.
    assert text == (
        "[00:00:00] Speaker 1:\nFirst\n\n"
        "[00:00:05] Speaker 2:\nsecond. First\n\n"
        "[00:00:15] Speaker 1:\nsecond."
    )
    assert voices.clips > 0


def test_speakers_off_keeps_others(t):
    model = TwoVoiceModel()
    t._speaker_model = lambda: pytest.fail("not used when the setting is off")
    stream = t.stream(tr.Request(engine=local(model), speakers=False), tracks=2)
    stream.add(1, Chunk(0.0, two_voices(first_loud=True)))
    assert finish(stream)["text"] == "[00:00:00] Others:\nFirst second."


def test_a_speaker_model_that_fails_leaves_others(t):
    model = TwoVoiceModel()

    def broken():
        raise OSError("no internet for the first download")

    t._speaker_model = broken
    stream = t.stream(tr.Request(engine=local(model), speakers=True), tracks=2)
    stream.add(1, Chunk(0.0, two_voices(first_loud=True)))
    stream.add(1, Chunk(10.0, two_voices(first_loud=False)))
    assert finish(stream)["text"] == "[00:00:00] Others:\nFirst second. First second."


def test_transcribe_again_labels_the_others_too(t):
    model = TwoVoiceModel()
    t._speaker_model = LoudnessVoices
    request = tr.Request(
        audio=np.zeros(0, np.float32),
        others_audio=two_voices(first_loud=False),
        engine=local(model),
        speakers=True,
    )
    done = threading.Event()
    result = {}
    t.transcribe(request, lambda text, err: (result.update(text=text, err=err), done.set()))
    assert done.wait(5)
    assert result["text"] == "[00:00:00] Speaker 1:\nFirst\n\n[00:00:05] Speaker 2:\nsecond."


def test_chunk_texts_join_into_the_transcript(t, monkeypatch):
    # Live typing types these as they come; together they must be the transcript.
    monkeypatch.setattr(tr, "RETRY_DELAYS", ())
    monkeypatch.setattr(cloud, "get_api_key", lambda url: "k")
    answers = iter(["One.", cloud.CloudError("API error 500: boom"), "  ", "Three."])

    def answer(audio, **kwargs):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(cloud, "transcribe", answer)
    texts, failed = [], []

    def on_text(text, is_failure):
        texts.append(text)
        failed.append(is_failure)

    stream = t.stream(cloud_request(), on_chunk_text=on_text)
    for start in (0.0, 8.0, 16.0, 24.0):
        stream.add(0, Chunk(start, loud(8)))
    text = finish(stream)["text"]
    # Pieces to append as they are: a held full stop goes before the next one.
    assert texts == ["One", ". [transcription failed 00:00:08–00:00:16]", "", " Three"]
    assert failed == [False, True, False, False]
    assert "".join(texts) + "." == text == "One. [transcription failed 00:00:08–00:00:16] Three."


def test_calls_report_no_chunk_text(t):
    texts = []
    stream = t.stream(
        tr.Request(engine=local(ChunkModel())), tracks=2, on_chunk_text=lambda *a: texts.append(a)
    )
    stream.add(0, Chunk(0.0, loud(5)))
    finish(stream)
    assert texts == []
