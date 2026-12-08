"""Microphone loudness and the bar heights of the waveform display.

Pure functions and a small history buffer, kept free of Tk so they can be
tested without a display.
"""

from __future__ import annotations

import math
import random
from collections import deque

import numpy as np

# Loudness range mapped onto bar height. Quiet rooms sit around -60 dBFS and
# normal speech into a laptop mic peaks around -20 to -10 dBFS.
FLOOR_DB = -55.0
CEIL_DB = -12.0

# Below this normalized level (about -44 dBFS) the mic counts as silent: room
# noise sits under it, quiet speech above it.
SILENCE = 0.25


def rms(block: np.ndarray) -> float:
    """Root-mean-square amplitude of a block of float samples."""
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))


def normalize(amplitude: float) -> float:
    """Map an RMS amplitude to 0..1 on a decibel scale, which matches how loud it sounds."""
    if amplitude <= 0.0:
        return 0.0
    db = 20.0 * math.log10(amplitude)
    return min(1.0, max(0.0, (db - FLOOR_DB) / (CEIL_DB - FLOOR_DB)))


def format_elapsed(seconds: float) -> str:
    """0:07, 1:23, 12:05."""
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


class LevelHistory:
    """Recent levels, newest first, with a short release so bars don't flicker."""

    def __init__(self, size: int, release: float = 0.55) -> None:
        self._values: deque[float] = deque([0.0] * size, maxlen=size)
        self._release = release

    def push(self, level: float) -> None:
        level = min(1.0, max(0.0, level))
        # Rise instantly, fall gradually.
        self._values.appendleft(max(level, self._values[0] * self._release))

    def clear(self) -> None:
        for i in range(len(self._values)):
            self._values[i] = 0.0

    def values(self) -> list[float]:
        return list(self._values)


def bar_count_per_side(bars: int) -> int:
    """How many history values a mirrored display of ``bars`` bars needs."""
    return bars // 2 + 1


def _jitter(bars: int) -> list[float]:
    # Fixed per position, so the two halves aren't exact mirror images but the
    # shape doesn't shimmer from frame to frame.
    rng = random.Random(bars)
    return [0.7 + 0.3 * rng.random() for _ in range(bars)]


def _taper(distance: int, half: int) -> float:
    """Bars shrink toward the ends, like the edges of a waveform."""
    if half <= 0:
        return 1.0
    return 1.0 - 0.65 * (distance / half) ** 1.5


def recording_heights(history: list[float], bars: int) -> list[float]:
    """Heights 0..1 for each bar: newest level in the center, older ones outward."""
    center = bars // 2
    jitter = _jitter(bars)
    heights = []
    for i in range(bars):
        d = abs(i - center)
        value = history[d] if d < len(history) else 0.0
        heights.append(value * _taper(d, center) * jitter[i])
    return heights


def call_heights(you: list[float], others: list[float], bars: int) -> list[float]:
    """A call's two sides in two lanes: you on the left, the others on the right.

    Each side's newest level is next to the center and older ones move
    outward, as in ``recording_heights``. The center bar shows the louder side.
    """
    left = recording_heights(you, bars)
    right = recording_heights(others, bars)
    center = bars // 2
    heights = left[:center] + [max(left[center], right[center])] + right[center + 1 :]
    return heights


SWEEP_SECONDS = 1.4  # one pass of the transcribing highlight, left to right


def processing_frame(t: float, bars: int) -> tuple[list[float], list[float]]:
    """Heights 0..1 and brightness 0..1 per bar while transcribing.

    Low, steady bars with a highlight sweeping across them from left to right.
    The highlight starts and ends off the edges, so each pass enters smoothly.
    """
    reach = max(2.0, bars / 6)  # how many bars the highlight spans on each side
    span = bars + 2 * reach
    center = (t / SWEEP_SECONDS % 1.0) * span - reach
    heights, brightness = [], []
    for i in range(bars):
        glow = max(0.0, 1.0 - abs(i - center) / reach)
        brightness.append(0.3 + 0.7 * glow)
        heights.append(0.2 + 0.12 * abs(math.sin(i * 0.9)) + 0.15 * glow)
    return heights, brightness
