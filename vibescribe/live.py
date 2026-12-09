"""A recording being transcribed while it's made.

``LiveRecording`` sits between the recorders and the transcriber: every so
often ``pump()`` takes what the recorders have collected, cuts it into chunks
at pauses and queues those for transcription. Audio that has been handed on
isn't kept at full size: a 16-bit copy is kept for Play and Transcribe again,
which is half the size of float32 (and a quarter of what a 48 kHz system
audio device records). A one-hour call keeps about 230 MB.

Chunks waiting for the transcriber hold no audio of their own: they read
their stretch from that 16-bit copy when their turn comes. So if the model
is slower than the recording, the backlog costs next to no memory.

No Tk here, so it's tested with stand-ins for the recorders and the stream.
"""

from __future__ import annotations

import bisect
import threading
from typing import Protocol

import numpy as np

from vibescribe import audio
from vibescribe.chunker import Chunker, ChunkSizes


class Source(Protocol):
    def take_new(self) -> np.ndarray: ...


class Sink(Protocol):
    def add(self, track: int, chunk) -> None: ...  # noqa: ANN001

    def cancel(self) -> None: ...


class TrackStore:
    """One track's audio as 16-bit pieces, readable from any thread.

    The UI thread appends while recording; the transcription worker reads
    chunks' stretches from it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pieces: list[np.ndarray] = []
        self._starts: list[int] = []  # sample index each piece starts at
        self.size = 0

    def append(self, block: np.ndarray) -> None:
        piece = audio.to_int16(block)
        with self._lock:
            self._pieces.append(piece)
            self._starts.append(self.size)
            self.size += piece.size

    def read(self, start: int, end: int) -> np.ndarray:
        """Samples ``start`` to ``end`` as float32, for transcribing."""
        with self._lock:
            first = max(0, bisect.bisect_right(self._starts, start) - 1)
            parts = []
            for piece, at in zip(self._pieces[first:], self._starts[first:], strict=True):
                if at >= end:
                    break
                parts.append(piece[max(0, start - at) : end - at])
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return audio.to_float32(np.concatenate(parts))

    def whole(self) -> np.ndarray:
        """The whole track as one 16-bit array, kept as one piece from then on."""
        with self._lock:
            whole = np.concatenate(self._pieces) if self._pieces else np.zeros(0, np.int16)
            self._pieces, self._starts = [whole], [0]  # one copy, not the pieces and the whole
            return whole


class StoredChunk:
    """A chunk of a live recording that reads its audio from the track when needed."""

    def __init__(
        self, store: TrackStore, start: int, end: int, rate: int, pause_after: bool = True
    ) -> None:
        self._store = store
        self.pause_after = pause_after
        self._range = (start, end)
        self.rate = rate
        self.start = start / rate
        self.end = end / rate

    @property
    def audio(self) -> np.ndarray:
        return self._store.read(*self._range)


class LiveRecording:
    """One recording's tracks (one, or two for a call) on their way to a ``Stream``."""

    def __init__(self, sources: list[Source], stream: Sink, sizes: ChunkSizes) -> None:
        self.stream = stream
        self._sources = sources
        self._chunkers = [Chunker(sizes) for _ in sources]
        self._stores = [TrackStore() for _ in sources]
        self.transcribed = 0.0  # seconds done, from the stream's progress
        self.duration = 0.0  # seconds recorded, once finished
        self.job: int | None = None  # the window's job id, once finished
        self.typer = None  # the window's LiveTyper, if its text is typed as it comes

    def pump(self) -> None:
        """Hand on what has been recorded since the last pump."""
        for track, source in enumerate(self._sources):
            self._feed(track, source.take_new())

    def finish(self, rests: list[np.ndarray]) -> list[np.ndarray]:
        """After the recorders stop: hand on their last audio and return each whole track.

        ``rests`` is what each recorder's ``stop()`` returned. The tracks come
        back as 16-bit audio, for Play and Transcribe again.
        """
        for track, rest in enumerate(rests):
            self._feed(track, rest)
            last = self._chunkers[track].flush()
            if last is not None:
                self._send(track, last)
        tracks = self.tracks()
        self.duration = max(t.size for t in tracks) / audio.SAMPLE_RATE if tracks else 0.0
        return tracks

    def tracks(self) -> list[np.ndarray]:
        """Each track so far, as 16-bit audio."""
        return [store.whole() for store in self._stores]

    def cancel(self) -> None:
        self.stream.cancel()

    def _feed(self, track: int, block: np.ndarray) -> None:
        if block.size == 0:
            return
        self._stores[track].append(block)
        for chunk in self._chunkers[track].feed(block):
            self._send(track, chunk)

    def _send(self, track: int, chunk) -> None:  # noqa: ANN001
        # The chunker's copy is dropped here; the queued chunk reads from the store.
        start = int(round(chunk.start * chunk.rate))
        end = start + chunk.audio.size
        stored = StoredChunk(self._stores[track], start, end, chunk.rate, chunk.pause_after)
        self.stream.add(track, stored)
