"""A recording being transcribed while it's made.

``LiveRecording`` sits between the recorders and the transcriber: every so
often ``pump()`` takes what the recorders have collected, cuts it into chunks
at pauses and queues those for transcription. Audio that has been handed on
isn't kept at full size: a 16-bit copy is kept for Play and Transcribe again,
which is half the size of float32 (and a quarter of what a 48 kHz system
audio device records). A one-hour call keeps about 230 MB.

No Tk here, so it's tested with stand-ins for the recorders and the stream.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from vibescribe import audio
from vibescribe.chunker import Chunker, ChunkSizes


class Source(Protocol):
    def take_new(self) -> np.ndarray: ...


class Sink(Protocol):
    def add(self, track: int, chunk) -> None: ...  # noqa: ANN001

    def cancel(self) -> None: ...


class LiveRecording:
    """One recording's tracks (one, or two for a call) on their way to a ``Stream``."""

    def __init__(self, sources: list[Source], stream: Sink, sizes: ChunkSizes) -> None:
        self.stream = stream
        self._sources = sources
        self._chunkers = [Chunker(sizes) for _ in sources]
        self._kept: list[list[np.ndarray]] = [[] for _ in sources]
        self.transcribed = 0.0  # seconds done, from the stream's progress
        self.duration = 0.0  # seconds recorded, once finished
        self.job: int | None = None  # the window's job id, once finished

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
                self.stream.add(track, last)
        tracks = self.tracks()
        self.duration = max(t.size for t in tracks) / audio.SAMPLE_RATE if tracks else 0.0
        return tracks

    def tracks(self) -> list[np.ndarray]:
        """Each track so far, as 16-bit audio."""
        out = []
        for kept in self._kept:
            whole = np.concatenate(kept) if kept else np.zeros(0, dtype=np.int16)
            kept[:] = [whole]  # one copy, not the pieces and the whole
            out.append(whole)
        return out

    def cancel(self) -> None:
        self.stream.cancel()

    def _feed(self, track: int, block: np.ndarray) -> None:
        if block.size == 0:
            return
        self._kept[track].append(audio.to_int16(block))
        for chunk in self._chunkers[track].feed(block):
            self.stream.add(track, chunk)
