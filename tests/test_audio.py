import io
import wave

import numpy as np

from vibescribe.audio import SAMPLE_RATE, is_too_short, resample, to_int16, to_wav_bytes


def test_to_int16_does_not_wrap_at_full_scale():
    # The old conversion multiplied by 32768, so +1.0 overflowed to -32768.
    out = to_int16(np.array([1.0, -1.0, 1.5, -1.5, 0.0], dtype=np.float32))
    assert out.tolist() == [32767, -32767, 32767, -32767, 0]


def test_resample_length_and_shape():
    tone = np.sin(2 * np.pi * 440 * np.arange(44_100) / 44_100).astype(np.float32)
    out = resample(tone, 44_100, SAMPLE_RATE)
    assert out.dtype == np.float32
    assert out.size == SAMPLE_RATE
    assert np.max(np.abs(out)) <= 1.0


def test_resample_noop():
    x = np.zeros(100, dtype=np.float32)
    assert resample(x, SAMPLE_RATE, SAMPLE_RATE) is x


def test_is_too_short():
    assert is_too_short(np.zeros(int(0.1 * SAMPLE_RATE)))
    assert not is_too_short(np.zeros(SAMPLE_RATE))


def test_wav_bytes():
    data = to_wav_bytes(np.zeros(1600, dtype=np.float32))
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (
            1,
            2,
            SAMPLE_RATE,
            1600,
        )
