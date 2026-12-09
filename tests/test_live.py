import numpy as np

from vibescribe import audio
from vibescribe.chunker import DICTATION
from vibescribe.live import LiveRecording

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
        np.testing.assert_array_equal(np.concatenate([c.audio for c in mine]), samples)
        # Kept for Play and Transcribe again, at half the size.
        assert tracks[track].dtype == np.int16
        np.testing.assert_array_equal(tracks[track], audio.to_int16(samples))
    assert live.duration == you.size / RATE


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
