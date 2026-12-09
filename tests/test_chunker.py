import numpy as np
import pytest

from vibescribe.chunker import (
    CALL,
    DICTATION,
    Chunker,
    ChunkSizes,
    find_cut,
    is_silent,
    quiet_threshold,
    window_levels,
)

RATE = 16_000
rng = np.random.default_rng(0)


def speech(seconds, loudness=0.1):
    """Noise as loud as speech."""
    return (rng.standard_normal(int(seconds * RATE)) * loudness).astype(np.float32)


def pause(seconds, noise=0.001):
    """Room noise between sentences."""
    return (rng.standard_normal(int(seconds * RATE)) * noise).astype(np.float32)


def talk(pattern):
    """Audio from [("s", 3.0), ("p", 0.6), ...], with where each pause starts and ends."""
    parts, pauses, t = [], [], 0.0
    for kind, seconds in pattern:
        parts.append(speech(seconds) if kind == "s" else pause(seconds))
        if kind == "p":
            pauses.append((t, t + seconds))
        t += seconds
    return np.concatenate(parts), pauses


def in_a_pause(seconds, pauses):
    return any(a <= seconds <= b for a, b in pauses)


def test_waits_for_the_target_length():
    sizes = ChunkSizes(target=8, longest=30)
    audio, _ = talk([("s", 3), ("p", 0.6), ("s", 3)])
    assert find_cut(audio, RATE, sizes) is None


def test_cuts_in_the_latest_pause_after_the_shortest_length():
    sizes = ChunkSizes(target=8, longest=30)
    audio, pauses = talk([("s", 2), ("p", 0.6), ("s", 3), ("p", 0.8), ("s", 3)])
    cut = find_cut(audio, RATE, sizes)
    # The pause at 2 s is too early (under 4 s); the one from 5.6 to 6.4 s is used.
    assert cut is not None
    assert 5.9 <= cut / RATE <= 6.1


def test_prefers_a_pause_before_the_target_then_the_first_after():
    sizes = ChunkSizes(target=8, longest=30)
    audio, _ = talk([("s", 5), ("p", 0.6), ("s", 2), ("p", 0.6), ("s", 5)])
    assert 7.7 <= find_cut(audio, RATE, sizes) / RATE <= 8.0  # the one ending at 8.2 s
    audio, _ = talk([("s", 9), ("p", 0.6), ("s", 5), ("p", 0.6), ("s", 5)])
    assert 9.2 <= find_cut(audio, RATE, sizes) / RATE <= 9.4  # not the later one


def test_a_pause_still_going_at_the_end_waits():
    sizes = ChunkSizes(target=8, longest=30)
    audio, _ = talk([("s", 9), ("p", 0.6)])
    assert find_cut(audio, RATE, sizes) is None


def test_short_gaps_between_words_are_not_pauses():
    sizes = ChunkSizes(target=8, longest=30)
    audio, _ = talk([("s", 3), ("p", 0.15), ("s", 3), ("p", 0.2), ("s", 3)])
    assert find_cut(audio, RATE, sizes) is None  # no real pause yet, and not at 30 s


def test_without_a_pause_cuts_at_the_quietest_point_before_the_limit():
    sizes = ChunkSizes(target=8, longest=30)
    audio = speech(31)
    audio[int(27 * RATE) : int(27.1 * RATE)] *= 0.05  # a brief dip, too short to be a pause
    cut = find_cut(audio, RATE, sizes)
    assert cut is not None
    assert 27.0 <= cut / RATE <= 27.1


def test_chunks_cover_the_recording_in_order_and_end_in_pauses():
    pattern = []
    for i in range(30):
        pattern += [("s", 2.0 + (i % 4)), ("p", 0.5 + 0.1 * (i % 3))]
    audio, pauses = talk(pattern)
    chunker = Chunker(DICTATION)
    chunks = []
    # Fed as the recorder would: a little at a time.
    for i in range(0, audio.size, RATE // 2):
        chunks += chunker.feed(audio[i : i + RATE // 2])
    last = chunker.flush()
    assert last is not None
    chunks.append(last)
    assert len(chunks) > 5
    np.testing.assert_array_equal(np.concatenate([c.audio for c in chunks]), audio)
    for before, after in zip(chunks, chunks[1:], strict=False):
        # Contiguous, with times on the recording's timeline.
        assert after.start == pytest.approx(before.end)
        assert in_a_pause(before.end, pauses)  # never through a word
        assert DICTATION.shortest <= before.audio.size / RATE <= DICTATION.longest
    assert chunker.done_seconds == audio.size / RATE


def test_feeding_whole_or_in_blocks_gives_the_same_chunks():
    audio, _ = talk([("s", 5), ("p", 0.6)] * 12)
    whole = Chunker(CALL)
    a = whole.feed(audio) + [whole.flush()]
    pieces = Chunker(CALL)
    b = []
    for i in range(0, audio.size, 1600):
        b += pieces.feed(audio[i : i + 1600])
    b.append(pieces.flush())
    assert [(c.start, c.audio.size) for c in a] == [(c.start, c.audio.size) for c in b]


def test_flush_with_nothing_left():
    chunker = Chunker(DICTATION)
    assert chunker.flush() is None
    chunker.feed(speech(1))
    assert chunker.flush().audio.size == RATE
    assert chunker.flush() is None


def test_a_long_silence_is_cut_too():
    # Loopback fills silence with zeros while nothing plays; those are pauses.
    chunker = Chunker(CALL)
    chunks = chunker.feed(np.zeros(int(60 * RATE), np.float32))
    assert chunks
    assert all(c.audio.size / RATE <= CALL.longest for c in chunks)


def test_quiet_threshold_follows_the_room():
    quiet_room = window_levels(np.concatenate([speech(2), pause(2)]), 480)
    noisy_room = window_levels(np.concatenate([speech(2), pause(2, noise=0.01)]), 480)
    assert quiet_threshold(noisy_room) > quiet_threshold(quiet_room)
    assert quiet_threshold(quiet_room) < 0.1  # under speech
    assert quiet_threshold(np.zeros(0)) > 0


def test_is_silent():
    assert is_silent(np.zeros(RATE, np.float32))
    assert is_silent(pause(1))
    assert not is_silent(np.concatenate([pause(1), speech(0.3)]))
