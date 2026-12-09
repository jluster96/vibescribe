import numpy as np
import pytest

from vibescribe import speakers
from vibescribe.calls import Segment

RATE = 16_000


def test_fbank_shape_and_mean_removed():
    audio = np.random.default_rng(0).standard_normal(RATE).astype(np.float32) * 0.1
    feats = speakers.fbank(audio)
    assert feats.shape == (1 + (RATE - 400) // 160, 80)
    np.testing.assert_allclose(feats.mean(axis=0), 0, atol=1e-4)
    assert speakers.fbank(np.zeros(100, np.float32)).shape == (0, 80)


def test_fbank_follows_pitch():
    # A low tone, then a high one: the low bands are louder in the first half.
    t = np.arange(RATE) / RATE
    tone = np.where(t < 0.5, np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 3000 * t))
    feats = speakers.fbank((tone * 0.3).astype(np.float32))
    half = feats.shape[0] // 2
    assert feats[:half, :10].mean() > feats[half:, :10].mean() + 2
    assert feats[:half, -30:].mean() < feats[half:, -30:].mean() - 2


def test_frames_use_a_hamming_window_like_wespeaker():
    # The speaker model was trained on features made with a Hamming window.
    assert speakers._WINDOW[0] == pytest.approx(0.08)
    assert speakers._WINDOW.max() == pytest.approx(1.0, abs=1e-4)


def test_mel_banks_are_triangles_in_order():
    banks = speakers.mel_banks()
    assert banks.shape == (80, 256)
    peaks = banks.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all()
    assert banks.max() <= 1.0


def words_segment(start, words):
    """A segment from [(start, end, text), ...] words."""
    return Segment(start, words[-1][1], "".join(w[2] for w in words), words=tuple(words))


def test_speech_spans_join_close_words():
    seg = words_segment(0, [(0.0, 0.4, " a"), (0.5, 0.9, " b"), (3.0, 3.5, " c")])
    assert speakers.speech_spans([seg]) == [(0.0, 0.9), (3.0, 3.5)]
    # Without word times, the segment's own span.
    assert speakers.speech_spans([Segment(1.0, 2.0, "x")]) == [(1.0, 2.0)]


def test_speech_windows():
    # A short reply gets one window centred on it, kept inside the audio.
    assert speakers.speech_windows([(2.0, 2.4)], 10.0) == [pytest.approx((1.45, 2.95))]
    assert speakers.speech_windows([(0.0, 0.3)], 10.0) == [(0.0, 1.5)]
    # A long stretch: a window every hop, the last ending at its end.
    wins = speakers.speech_windows([(0.0, 4.0)], 10.0)
    assert wins[0] == (0.0, 1.5)
    assert wins[-1] == (2.5, 4.0)
    assert all(b - a == pytest.approx(1.5) for a, b in wins)


def voices(sequence, seed=0, noise=0.25):
    """Fingerprints for a sequence of voice numbers, each near its own direction."""
    rng = np.random.default_rng(seed)
    centers = speakers._unit(rng.standard_normal((5, 64)))
    out = [centers[v] + rng.standard_normal(64) * noise / 8 for v in sequence]
    return speakers._unit(np.array(out))


def test_cluster_numbers_speakers_in_order_of_first_appearance():
    sequence = [2, 2, 0, 0, 2, 1, 1, 0, 2, 1]
    labels = speakers.cluster(voices(sequence))
    assert list(labels) == [0, 0, 1, 1, 0, 2, 2, 1, 0, 2]


def test_cluster_one_voice_and_nothing():
    assert set(speakers.cluster(voices([0] * 8))) == {0}
    assert speakers.cluster(np.zeros((0, 64))).size == 0


def test_a_single_odd_window_joins_the_nearest_speaker():
    sequence = [0, 0, 0, 1, 1, 1, 3]  # voice 3 only once
    labels = speakers.cluster(voices(sequence))
    assert labels.max() == 1


def test_label_segments_splits_where_the_speaker_changes():
    words = [(0.0, 0.4, " Hi"), (0.5, 0.9, " there."), (3.0, 3.4, " Hello"), (3.5, 3.9, " back.")]
    seg = words_segment(0, words)
    windows = [(0.0, 1.5), (2.5, 4.0)]
    out = speakers.label_segments([seg], windows, [0, 1])
    assert [(s.speaker, s.text) for s in out] == [
        ("Speaker 1", " Hi there."),
        ("Speaker 2", " Hello back."),
    ]
    assert out[0].start == 0.0 and out[1].start == 3.0 and out[1].end == 3.9


def test_one_odd_word_keeps_the_speaker_around_it():
    words = [(0.0, 0.4, " a"), (1.0, 1.4, " b"), (2.0, 2.4, " c")]
    windows = [(0.0, 0.5), (1.0, 1.5), (2.0, 2.5)]
    out = speakers.label_segments([words_segment(0, words)], windows, [0, 1, 0])
    assert [s.speaker for s in out] == ["Speaker 1"]


def test_segment_without_words_goes_to_most_of_its_windows():
    seg = Segment(0.0, 4.0, "No word times.")
    out = speakers.label_segments([seg], [(0, 1.5), (1, 2.5), (2.5, 4)], [1, 0, 0])
    assert out[0].speaker == "Speaker 1"
    assert speakers.label_segments([seg], [], []) == [seg]


def test_two_similar_voices_stay_apart():
    # Two voices whose averages are 0.55 alike, heard through noisy windows:
    # each window is under 0.45 alike to the other voice, so they form two
    # groups. Merging groups needs more (0.65), since averages drop the noise.
    rng = np.random.default_rng(3)
    a = speakers._unit(rng.standard_normal(64))
    other = rng.standard_normal(64)
    other = speakers._unit(other - (other @ a) * a)
    b = 0.55 * a + np.sqrt(1 - 0.55**2) * other
    truth = [0] * 15 + [1] * 15 + [0, 1] * 5
    noisy = speakers._unit(np.array([(a, b)[v] + rng.standard_normal(64) * 0.13 for v in truth]))
    labels = speakers.cluster(noisy)
    assert list(labels) == truth
    # With groups merged at the joining threshold, the two would become one.
    assert speakers.cluster(noisy, merge_threshold=0.45).max() == 0
