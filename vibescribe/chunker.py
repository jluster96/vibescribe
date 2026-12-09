"""Cutting a recording into chunks at pauses while it's still being made.

Long dictations and calls are transcribed piece by piece as they're recorded,
so only the last piece is left when the recording stops. A ``Chunker`` takes
the audio in blocks as it arrives and hands back finished chunks, each cut in
a pause so no word is split, with its start time on the recording's timeline.

Pure numpy, so it's tested with synthetic audio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vibescribe import levels

# Loudness is measured over windows this long.
WINDOW_SECONDS = 0.03
# A pause must last at least this long to cut in.
PAUSE_SECONDS = 0.35
# Without a pause, the cut goes at the quietest moment, this long, in this
# stretch before the longest allowed chunk.
GAP_SECONDS = 0.09
FALLBACK_SEARCH_SECONDS = 5.0
# Quiet means under the noise floor plus this share of the way to speech level.
QUIET_SHARE = 0.15
# Digital silence (and anything this quiet) always counts as quiet.
QUIET_FLOOR = 1e-4


@dataclass(frozen=True)
class Chunk:
    start: float  # seconds from the start of the recording
    audio: np.ndarray
    rate: int = 16_000
    # False if it was cut mid-speech, with no pause to cut in: its last
    # sentence carries on in the next chunk.
    pause_after: bool = True

    @property
    def end(self) -> float:
        return self.start + self.audio.size / self.rate


@dataclass(frozen=True)
class ChunkSizes:
    """How long chunks are: about ``target`` seconds, never over ``longest``.

    With ``pause_cut``, a pause at least that long after some speech ends a
    chunk straight away, however short: what was said before it is
    transcribed while the speaker is quiet, not when they go on or stop.
    """

    target: float
    longest: float
    pause_cut: float | None = None

    @property
    def shortest(self) -> float:
        return self.target / 2


# Dictation: short chunks, so little is left to do when the key is released.
DICTATION = ChunkSizes(target=8.0, longest=30.0)
# Typed live as it's spoken: shorter still, and cut at every pause of a
# moment, so text appears soon after each phrase. Whisper has a little less
# to go on per chunk; the text before is passed as context.
LIVE_TYPING = ChunkSizes(target=3.0, longest=5.0, pause_cut=0.6)
# Speech before a pause, for ``pause_cut``: at least this much of it.
PAUSE_CUT_MIN_SPEECH = 0.3
# Calls: longer chunks give Whisper more context and mean fewer requests.
CALL = ChunkSizes(target=25.0, longest=45.0)


def window_levels(audio: np.ndarray, window: int) -> np.ndarray:
    """RMS loudness of each whole ``window``-sample stretch of ``audio``."""
    n = audio.size // window
    if n == 0:
        return np.zeros(0)
    blocks = audio[: n * window].astype(np.float64).reshape(n, window)
    return np.sqrt(np.mean(np.square(blocks), axis=1))


def quiet_threshold(rms: np.ndarray) -> float:
    """The loudness below which a window counts as a pause, from the audio itself.

    Adapts to the room: between the noise floor (a quiet window) and the
    speech level (a loud one), much nearer the floor.
    """
    if rms.size == 0:
        return QUIET_FLOOR
    noise, speech = np.percentile(rms, [10, 90])
    return max(QUIET_FLOOR, float(noise + QUIET_SHARE * (speech - noise)))


def find_cut(audio: np.ndarray, rate: int, sizes: ChunkSizes) -> int | None:
    """Where to end the next chunk of ``audio`` (a sample index), or None to wait."""
    found = _find_cut(audio, rate, sizes)
    return None if found is None else found[0]


def _find_cut(
    audio: np.ndarray,
    rate: int,
    sizes: ChunkSizes,
) -> tuple[int, bool] | None:
    """Where to end the next chunk of ``audio`` (a sample index) and whether
    that's in a pause, or None to wait.

    Cuts in the middle of a pause: the last one between ``sizes.shortest``
    and ``sizes.target`` seconds, or else the first one after. With no pause
    by ``sizes.longest``, cuts at the quietest moment shortly before it.

    The cut is the same however the audio arrives, in one piece or a little
    at a time: what counts as quiet is measured on the first ``target``
    seconds only, and while a pause that could still be the one to cut in
    hasn't ended, it waits.
    """
    if sizes.pause_cut is not None:
        cut = _cut_at_pause_so_far(audio, rate, sizes.pause_cut)
        if cut is not None:
            return cut, True
    if audio.size < sizes.target * rate:
        return None
    window = max(1, int(WINDOW_SECONDS * rate))
    target = int(sizes.target * rate) // window
    whole = audio.size >= sizes.longest * rate  # all the audio this chunk can use is here
    rms = window_levels(audio[: int(sizes.longest * rate)], window)
    quiet = rms < quiet_threshold(rms[:target])
    needed = max(1, int(round(PAUSE_SECONDS / WINDOW_SECONDS)))
    first = int(sizes.shortest * rate) // window
    pauses = []  # the middle window of each pause long enough to cut in
    run_start = None
    for i in range(rms.size + 1):
        if i < rms.size and quiet[i]:
            if run_start is None:
                run_start = i
            continue
        if run_start is None:
            continue
        if i == rms.size and not whole:
            # Still quiet at the end. If it began by the target, it may end up
            # the pause to cut in (or a longer one), so wait to see it end.
            if run_start <= target:
                return None
            break
        middle = (run_start + i) // 2
        if i - run_start >= needed and middle >= first:
            pauses.append(middle)
        run_start = None
    before = [m for m in pauses if m <= target]
    best = before[-1] if before else (pauses[0] if pauses else None)
    if best is not None:
        return best * window + window // 2, True
    if audio.size < sizes.longest * rate:
        return None
    limit = int(sizes.longest * rate) // window
    lo = max(first, limit - int(FALLBACK_SEARCH_SECONDS * rate) // window)
    if limit <= lo:
        return limit * window + window // 2, False
    # The quietest stretch of a few windows, not one: a gap between words, not
    # the moment of silence inside a "t" or a "k".
    span = max(1, int(round(GAP_SECONDS / WINDOW_SECONDS)))
    stretch = rms[lo:limit]
    if stretch.size >= span:
        # Only whole spans ("valid"): padding past the ends would look like quiet.
        smooth = np.convolve(stretch, np.ones(span) / span, mode="valid")
        quietest = lo + int(np.argmin(smooth)) + span // 2
    else:
        quietest = lo + int(np.argmin(stretch))
    return quietest * window + window // 2, False


def _cut_at_pause_so_far(audio: np.ndarray, rate: int, pause: float) -> int | None:
    """Where to cut if ``audio`` ends in a pause at least ``pause`` seconds long
    that follows speech: in that pause, so the next chunk starts at its end."""
    window = max(1, int(WINDOW_SECONDS * rate))
    rms = window_levels(audio, window)
    needed = int(round(pause / WINDOW_SECONDS))
    if rms.size <= needed:
        return None
    quiet = rms < quiet_threshold(rms)
    if not quiet[-needed:].all():
        return None
    run_start = rms.size - needed
    while run_start > 0 and quiet[run_start - 1]:
        run_start -= 1
    # Speech before it, loud enough to be speech (as is_silent has it), not a click.
    loud = np.array([levels.normalize(float(r)) >= levels.SILENCE for r in rms[:run_start]])
    if loud.sum() * WINDOW_SECONDS < PAUSE_CUT_MIN_SPEECH:
        return None
    # Halfway into the part of the pause that's here: some quiet on both sides.
    return (run_start + needed // 2) * window


class Chunker:
    """Collects one track's audio and hands back chunks cut at pauses."""

    def __init__(self, sizes: ChunkSizes, rate: int = 16_000) -> None:
        self.sizes = sizes
        self.rate = rate
        self._buffer = np.zeros(0, dtype=np.float32)
        self._start = 0  # samples handed out so far

    @property
    def done_seconds(self) -> float:
        """How much of the track has been handed out in chunks."""
        return self._start / self.rate

    def feed(self, block: np.ndarray) -> list[Chunk]:
        """Add newly recorded audio; return any chunks it completes."""
        if block.size:
            self._buffer = np.concatenate([self._buffer, block.astype(np.float32, copy=False)])
        chunks = []
        while (found := _find_cut(self._buffer, self.rate, self.sizes)) is not None:
            chunks.append(self._take(*found))
        return chunks

    def flush(self) -> Chunk | None:
        """The rest of the audio, once recording has stopped."""
        if self._buffer.size == 0:
            return None
        return self._take(self._buffer.size)

    def _take(self, cut: int, pause_after: bool = True) -> Chunk:
        cut = max(1, min(cut, self._buffer.size))
        chunk = Chunk(self._start / self.rate, self._buffer[:cut].copy(), self.rate, pause_after)
        self._buffer = self._buffer[cut:].copy()
        self._start += cut
        return chunk


def is_silent(audio: np.ndarray, rate: int = 16_000) -> bool:
    """Whether nothing in ``audio`` is loud enough to be speech.

    Such chunks aren't sent to Whisper, which tends to invent text for silence.
    """
    window = max(1, int(0.1 * rate))
    rms = window_levels(audio, window)
    loudest = float(rms.max()) if rms.size else levels.rms(audio)
    return levels.normalize(loudest) < levels.SILENCE
