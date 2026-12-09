import threading

import numpy as np

from vibescribe import audio
from vibescribe.chunker import DICTATION
from vibescribe.live import LiveRecording, TrackStore

RATE = 16_000
rng = np.random.default_rng(1)


class Source:
    """A recorder that has recorded ``audio`` and hands it over a second at a time."""

    def __init__(self, samples):
        self.samples = samples
        self.pos = 0

    def take_new(self):
        block = self.samples[self.pos : self.pos + RATE]
        self.pos += block.size
        return block

    def stop(self):
        rest = self.samples[self.pos :]
        self.pos = self.samples.size
        return rest


class Sink:
    def __init__(self):
        self.chunks = []
        self.cancelled = False

    def add(self, track, chunk):
        self.chunks.append((track, chunk))

    def cancel(self):
        self.cancelled = True


def sentences(n):
    parts = []
    for _ in range(n):
        parts.append((rng.standard_normal(3 * RATE) * 0.1).astype(np.float32))
        parts.append(np.zeros(RATE // 2, np.float32))
    return np.concatenate(parts)


def test_chunks_go_to_the_stream_while_recording_and_the_rest_at_the_end():
    you, others = sentences(10), sentences(9)
    sources = [Source(you), Source(others)]
    sink = Sink()
    live = LiveRecording(sources, sink, DICTATION)
    for _ in range(20):
        live.pump()
    during = len(sink.chunks)
    assert during > 0  # transcription started before the recording stopped
    tracks = live.finish([s.stop() for s in sources])
    assert len(sink.chunks) > during
    for track, samples in enumerate((you, others)):
        mine = [c for t, c in sink.chunks if t == track]
        # Read back from the 16-bit copy, so equal to within 16-bit precision.
        joined = np.concatenate([c.audio for c in mine])
        np.testing.assert_allclose(joined, samples, atol=1e-4)
        assert mine[0].start == 0.0
        for before, after in zip(mine, mine[1:], strict=False):
            assert after.start == before.end
        # Kept for Play and Transcribe again, at half the size.
        assert tracks[track].dtype == np.int16
        np.testing.assert_array_equal(tracks[track], audio.to_int16(samples))
    assert live.duration == you.size / RATE


def test_queued_chunks_hold_no_audio_of_their_own():
    # If the model falls behind, chunks wait in the worker's queue. They read
    # their audio from the track only when their turn comes.
    source = Source(sentences(30))
    sink = Sink()
    live = LiveRecording([source], sink, DICTATION)
    for _ in range(120):
        live.pump()
    assert len(sink.chunks) > 5
    for _, chunk in sink.chunks:
        assert not any(isinstance(v, np.ndarray) for v in vars(chunk).values())
    first = sink.chunks[0][1]
    expected = audio.to_float32(audio.to_int16(source.samples[: int(first.end * RATE)]))
    np.testing.assert_array_equal(first.audio, expected)
    # Still readable after the track is joined into one piece at the end.
    live.finish([source.stop()])
    np.testing.assert_array_equal(first.audio, expected)


def test_track_store_reads_across_pieces():
    store = TrackStore()
    for i in range(5):
        store.append(np.full(10, i / 10, np.float32))
    assert store.size == 50
    got = store.read(7, 23)
    np.testing.assert_allclose(got, [0.0] * 3 + [0.1] * 10 + [0.2] * 3, atol=1e-4)
    assert store.read(50, 60).size == 0
    assert store.whole().dtype == np.int16
    np.testing.assert_allclose(store.read(7, 23), got)


def test_track_store_reads_while_recording():
    store = TrackStore()
    errors = []

    def reader():
        try:
            for _ in range(2000):
                n = store.size
                if n:
                    assert store.read(0, n).size == n
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=reader)
    thread.start()
    for _ in range(2000):
        store.append(np.zeros(160, np.float32))
    thread.join()
    assert errors == []


def test_a_short_recording_is_one_chunk_at_the_end():
    source = Source((rng.standard_normal(2 * RATE) * 0.1).astype(np.float32))
    sink = Sink()
    live = LiveRecording([source], sink, DICTATION)
    live.pump()
    assert sink.chunks == []
    live.finish([source.stop()])
    assert len(sink.chunks) == 1


def test_cancel_cancels_the_stream():
    sink = Sink()
    live = LiveRecording([Source(np.zeros(0, np.float32))], sink, DICTATION)
    live.cancel()
    assert sink.cancelled
    assert [t.size for t in live.finish([np.zeros(0, np.float32)])] == [0]
