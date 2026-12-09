"""Reading a recording in pieces while it's made: resampling, take_new, 16-bit copies."""

import numpy as np

from vibescribe import audio
from vibescribe.audio import Recorder, Resampler


def test_pieces_resample_like_the_whole():
    rate = 48_000
    t = np.arange(rate * 3) / rate
    signal = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    resampler = Resampler(rate)
    pieces = [resampler(signal[i : i + 1024]) for i in range(0, signal.size, 1024)]
    joined = np.concatenate(pieces)
    whole = np.interp(np.arange(joined.size) * 3.0, np.arange(signal.size), signal)
    np.testing.assert_allclose(joined, whole, atol=1e-5)  # no seams


def test_no_drift_over_an_hour_of_pieces():
    rate = 44_100  # not a whole multiple of 16 kHz, so every piece rounds
    resampler = Resampler(rate)
    piece = np.zeros(1103, np.float32)  # an odd size, as real buffers can be
    pieces = 3600 * rate // piece.size
    made = sum(resampler(piece).size for _ in range(pieces))
    expected = pieces * piece.size * 16_000 / rate
    assert abs(made - expected) <= 1


def test_same_rate_passes_through():
    block = np.arange(5, dtype=np.float32)
    np.testing.assert_array_equal(Resampler(16_000)(block), block)


def test_take_new_hands_over_audio_and_stop_returns_the_rest():
    recorder = Recorder()
    recorder._rate = 48_000
    recorder._add_block(np.ones(48_000, np.float32))
    first = recorder.take_new()
    assert first.size == 16_000
    assert recorder.take_new().size == 0
    recorder._add_block(np.ones(48_000, np.float32))
    rest = recorder.stop()
    assert abs(first.size + rest.size - 32_000) <= 3
    assert recorder._chunks == []  # nothing is kept once handed over


def test_mix_16_bit_tracks_stays_16_bit():
    a = np.array([30_000, -30_000, 100], np.int16)
    b = np.array([10_000, -10_000], np.int16)
    np.testing.assert_array_equal(audio.mix(a, b), np.array([32_767, -32_767, 100], np.int16))


def test_to_float32_round_trip():
    samples = np.array([0.0, 0.5, -1.0], np.float32)
    np.testing.assert_allclose(audio.to_float32(audio.to_int16(samples)), samples, atol=1e-4)
    assert audio.to_float32(samples) is samples


def test_wav_bytes_from_16_bit():
    samples = audio.to_int16(np.array([0.0, 0.5], np.float32))
    from_float = audio.to_wav_bytes(np.array([0.0, 0.5], np.float32))
    assert audio.to_wav_bytes(samples) == from_float
