import numpy as np
import pytest

from vibescribe.chunker import (
    CALL,
    DICTATION,
    LIVE_TYPING,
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


def chunk_all(sizes, audio, block=None):
    chunker = Chunker(sizes)
    chunks = []
    step = block or audio.size
    for i in range(0, audio.size, step):
        chunks += chunker.feed(audio[i : i + step])
    chunks.append(chunker.flush())
    return [(round(c.start, 4), c.audio.size) for c in chunks]


def test_a_pause_going_on_at_the_target_is_waited_for():
    # Pauses at 4.5-5 s and 7.5-8.5 s: the second is still going when 8 s
    # have arrived, and it's the one to cut in, as it is when seen whole.
    sizes = ChunkSizes(target=8, longest=30)
    audio, _ = talk([("s", 4.5), ("p", 0.5), ("s", 2.5), ("p", 1.0), ("s", 4)])
    whole = chunk_all(sizes, audio)
    assert 7.9 <= whole[0][1] / RATE <= 8.1
    for block in (160, 800, 1600, 8000):
        assert chunk_all(sizes, audio, block) == whole, block


def test_cuts_dont_depend_on_how_the_audio_arrives():
    pick = np.random.default_rng(7)
    for _ in range(3):
        pattern = []
        for _ in range(40):
            pattern += [("s", float(pick.uniform(0.5, 6))), ("p", float(pick.uniform(0.1, 1.5)))]
        audio, _ = talk(pattern)
        for sizes in (DICTATION, CALL):
            whole = chunk_all(sizes, audio)
            for block in (800, 8000):
                assert chunk_all(sizes, audio, block) == whole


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


def test_live_typing_chunks_end_sooner():
    # Sentences of about 2-3 s: typed live, the first text comes after one or
    # two of them, not after 8 s of talking.
    audio, pauses = talk([("s", 2.0), ("p", 0.5), ("s", 3.0), ("p", 0.5)] * 6)
    for sizes, latest in ((LIVE_TYPING, 4.0), (DICTATION, 8.0)):
        chunker = Chunker(sizes)
        first = None
        for i in range(0, audio.size, RATE // 2):
            found = chunker.feed(audio[i : i + RATE // 2])
            if found and first is None:
                first = found[0]
        assert first is not None
        assert in_a_pause(first.end, pauses)
        assert sizes.shortest <= first.end <= latest
    assert LIVE_TYPING.target < DICTATION.target


def test_live_typing_cuts_at_a_pause_however_short_the_chunk():
    # One short sentence, then quiet: it's handed on while the speaker is
    # quiet, not when they go on or stop.
    audio, pauses = talk([("p", 0.4), ("s", 1.5), ("p", 2.0)])
    chunker = Chunker(LIVE_TYPING)
    chunks = []
    for i in range(0, audio.size, RATE // 10):
        chunks += chunker.feed(audio[i : i + RATE // 10])
        if chunks:
            break
    assert len(chunks) == 1
    assert in_a_pause(chunks[0].end, pauses) and chunks[0].end > 1.9
    # Found about as soon as the pause is long enough.
    assert (i + RATE // 10) / RATE <= 1.9 + LIVE_TYPING.pause_cut + 0.2
    # The quiet that follows isn't cut again on its own.
    assert chunker.feed(pause(3.0)) == []


def test_live_typing_waits_through_short_pauses_between_words():
    audio, _ = talk([("s", 1.0), ("p", 0.3), ("s", 1.0), ("p", 0.3), ("s", 0.5)])
    assert Chunker(LIVE_TYPING).feed(audio) == []


def test_without_pause_cut_a_short_sentence_waits():
    audio, _ = talk([("s", 1.5), ("p", 2.0)])
    assert Chunker(DICTATION).feed(audio) == []


def test_with_no_pause_the_cut_is_a_gap_not_the_edge_of_the_search():
    # Steady speech with one short dip (a gap between words) at 4.2 s: the cut
    # goes there, not at the start of the search where padding looked quiet.
    audio = speech(5.5)
    dip = int(4.2 * RATE)
    audio[dip : dip + int(0.1 * RATE)] *= 0.75  # only a little quieter than speech
    cut = find_cut(audio, RATE, LIVE_TYPING)
    assert cut is not None and 4.15 <= cut / RATE <= 4.35
