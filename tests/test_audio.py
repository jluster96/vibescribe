import io
import wave

import numpy as np
import pytest

from vibescribe import audio
from vibescribe.audio import (
    SAMPLE_RATE,
    InputDevice,
    is_too_short,
    resample,
    to_int16,
    to_wav_bytes,
)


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


# --- system audio (loopback) ----------------------------------------------


@pytest.fixture(autouse=True)
def _windows_style_system_audio(monkeypatch):
    """The WASAPI path, even on a Mac runner, unless a test picks process taps."""
    monkeypatch.setattr(audio, "_taps", lambda: False)


class FakePyAudio:
    """Stands in for the pyaudiowpatch module and its PyAudio class."""

    paFloat32 = 1
    paContinue = 0
    loopbacks = [
        {
            "index": 13,
            "name": "Speakers (Realtek(R) Audio) [Loopback]",
            "maxInputChannels": 2,
            "defaultSampleRate": 48000.0,
        },
        {
            "index": 14,
            "name": "Monitor (HD Audio) [Loopback]",
            "maxInputChannels": 2,
            "defaultSampleRate": 44100.0,
        },
    ]
    terminated = 0
    default_index = 14  # the output Windows is playing to

    def PyAudio(self):  # noqa: N802
        return self

    def get_default_wasapi_loopback(self):
        if self.default_index is None:
            raise LookupError("no default output")
        return next(i for i in self.loopbacks if i["index"] == self.default_index)

    def get_loopback_device_info_generator(self):
        # The real generator can yield a device twice.
        yield from self.loopbacks
        yield from self.loopbacks[-1:]

    def terminate(self):
        FakePyAudio.terminated += 1


def test_loopback_name():
    assert audio.loopback_name("Speakers (Realtek) [Loopback]") == "Speakers (Realtek)"
    assert audio.loopback_name("Plain") == "Plain"


def test_list_loopback_devices(monkeypatch):
    fake = FakePyAudio()
    monkeypatch.setattr(audio, "_pyaudio", lambda: fake)
    before = FakePyAudio.terminated
    devices = audio.list_loopback_devices()
    assert devices == [
        InputDevice(13, "Speakers (Realtek(R) Audio)", loopback=True),
        InputDevice(14, "Monitor (HD Audio)", loopback=True),
    ]
    assert FakePyAudio.terminated == before + 1


def test_no_loopback_devices_without_pyaudio(monkeypatch):
    monkeypatch.setattr(audio, "_pyaudio", lambda: None)
    assert audio.list_loopback_devices() == []


def test_resolve_microphone(monkeypatch):
    mic = InputDevice(1, "USB Mic")
    monkeypatch.setattr(audio, "list_microphones", lambda: [mic])
    assert audio.resolve_microphone(None) is None
    assert audio.resolve_microphone("USB Mic") == mic
    # A microphone that has gone falls back to the default one.
    assert audio.resolve_microphone("Gone") is None


def test_default_speakers_follow_the_current_output(monkeypatch):
    fake = FakePyAudio()
    monkeypatch.setattr(audio, "_pyaudio", lambda: fake)
    monkeypatch.setattr(FakePyAudio, "default_index", 14)
    assert audio.resolve_speaker(None) == InputDevice(14, "Monitor (HD Audio)", loopback=True)
    # Windows switched output (say, headphones plugged in): the next lookup follows.
    monkeypatch.setattr(FakePyAudio, "default_index", 13)
    assert audio.resolve_speaker(None).index == 13


def test_resolve_saved_speaker(monkeypatch):
    fake = FakePyAudio()
    monkeypatch.setattr(audio, "_pyaudio", lambda: fake)
    before = FakePyAudio.terminated
    speaker = audio.resolve_speaker("Speakers (Realtek(R) Audio)")
    assert speaker == InputDevice(13, "Speakers (Realtek(R) Audio)", loopback=True)
    assert FakePyAudio.terminated == before + 1


def test_missing_speaker_falls_back_to_default_speakers(monkeypatch):
    fake = FakePyAudio()
    monkeypatch.setattr(audio, "_pyaudio", lambda: fake)
    monkeypatch.setattr(FakePyAudio, "default_index", 14)
    # Not to a microphone: the user picked the speaker as the source.
    speaker = audio.resolve_speaker("Unplugged Headphones")
    assert speaker.loopback and speaker.index == 14


def test_speaker_without_a_default_output(monkeypatch):
    fake = FakePyAudio()
    monkeypatch.setattr(audio, "_pyaudio", lambda: fake)
    monkeypatch.setattr(FakePyAudio, "default_index", None)
    assert audio.resolve_speaker(None).index == 13  # the first one listed
    monkeypatch.setattr(FakePyAudio, "loopbacks", [])
    with pytest.raises(RuntimeError):
        audio.resolve_speaker(None)


def test_speakers_need_pyaudio(monkeypatch):
    monkeypatch.setattr(audio, "_pyaudio", lambda: None)
    assert not audio.speakers_supported()
    with pytest.raises(RuntimeError):
        audio.resolve_speaker(None)


def test_downmix():
    stereo = np.array([1.0, 0.0, 0.5, 0.5, -1.0, -0.5], dtype=np.float32)
    assert audio.downmix(stereo, 2).tolist() == [0.5, 0.5, -0.75]
    mono = np.array([0.1, 0.2], dtype=np.float32)
    assert audio.downmix(mono, 1) is mono
    # A partial trailing frame is dropped rather than misaligning channels.
    assert audio.downmix(np.ones(5, dtype=np.float32), 2).size == 2


def test_loopback_audio_becomes_16k_mono():
    rate = 48_000
    t = np.arange(rate) / rate
    left = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    interleaved = np.column_stack([left, left]).ravel()
    out = resample(audio.downmix(interleaved, 2), rate)
    assert out.dtype == np.float32
    assert out.size == SAMPLE_RATE
    assert 0.95 < np.max(np.abs(out)) <= 1.0


def test_silence_gap():
    rate = 48_000
    # Buffers keeping up, or a little behind: nothing to fill.
    assert audio.silence_gap(1.0, rate, rate) == 0
    assert audio.silence_gap(1.05, rate, rate) == 0
    # Two seconds with no buffers.
    assert audio.silence_gap(3.0, rate, rate) == 2 * rate
    # Ahead of the clock (timing jitter) is never negative.
    assert audio.silence_gap(0.5, rate, rate) == 0


class FakeLoopbackStream:
    def __init__(self, name, callback):
        self.name, self.callback, self.rate = name, callback, 48_000
        self.started = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        pass

    def close(self):
        self.closed = True


def _loopback_recorder(monkeypatch, clock):
    monkeypatch.setattr(audio, "_LoopbackStream", FakeLoopbackStream)
    monkeypatch.setattr(audio.time, "monotonic", lambda: clock[0])
    rec = audio.Recorder()
    rec.start(InputDevice(13, "Speakers", loopback=True))
    return rec


def test_silent_loopback_ends_cleanly(monkeypatch):
    clock = [100.0]
    rec = _loopback_recorder(monkeypatch, clock)
    assert rec.is_recording and rec.is_loopback
    clock[0] += 2.0
    assert rec.elapsed == 2.0  # the timer runs even with no buffers
    assert rec.take_level() == 0.0
    clip = rec.stop()
    assert rec.nothing_played
    assert not rec.is_recording
    assert clip.size == 2 * SAMPLE_RATE  # silence, not a hang or an empty clip


def test_loopback_gaps_are_filled_with_silence(monkeypatch):
    clock = [100.0]
    rec = _loopback_recorder(monkeypatch, clock)
    stream = rec._stream
    block = np.full(4_800, 0.5, dtype=np.float32)  # 0.1 s at 48 kHz
    clock[0] += 0.1
    stream.callback(block)
    assert rec.take_level() > 0
    clock[0] += 1.0 + 0.1  # a second of nothing, then another block
    stream.callback(block)
    clock[0] += 0.5
    clip = rec.stop()
    assert not rec.nothing_played
    assert abs(clip.size - int(1.7 * SAMPLE_RATE)) <= 2
    # The sound sits at the start and after the gap, with silence between.
    assert clip[: SAMPLE_RATE // 20].min() > 0.4
    assert np.abs(clip[int(0.3 * SAMPLE_RATE) : int(1.0 * SAMPLE_RATE)]).max() == 0
    assert clip[int(1.12 * SAMPLE_RATE) : int(1.18 * SAMPLE_RATE)].min() > 0.4


def test_number_duplicates():
    names = ["Headphones", "Speakers", "Headphones", "Headphones"]
    assert audio.number_duplicates(names) == [
        "Headphones",
        "Speakers",
        "Headphones (2)",
        "Headphones (3)",
    ]


class TwinOutputs(FakePyAudio):
    loopbacks = [
        {
            "index": 20,
            "name": "Headphones [Loopback]",
            "maxInputChannels": 2,
            "defaultSampleRate": 48000.0,
        },
        {
            "index": 21,
            "name": "Headphones [Loopback]",
            "maxInputChannels": 2,
            "defaultSampleRate": 44100.0,
        },
    ]
    opened = None

    def get_loopback_device_info_generator(self):
        yield from self.loopbacks

    def open(self, **kwargs):
        TwinOutputs.opened = kwargs
        return self


def test_outputs_with_the_same_name_stay_apart(monkeypatch):
    fake = TwinOutputs()
    monkeypatch.setattr(audio, "_pyaudio", lambda: fake)
    names = [d.name for d in audio.list_loopback_devices()]
    assert names == ["Headphones", "Headphones (2)"]
    assert audio.resolve_speaker("Headphones (2)").index == 21
    stream = audio._LoopbackStream("Headphones (2)", lambda block: None)
    assert TwinOutputs.opened["input_device_index"] == 21
    assert stream.rate == 44100


def test_silence_from_the_device_counts_as_nothing_played(monkeypatch):
    # A Mac's tap sends blocks of silence while nothing plays.
    clock = [100.0]
    rec = _loopback_recorder(monkeypatch, clock)
    for _ in range(10):
        clock[0] += 0.1
        rec._stream.callback(np.full(4_800, 1e-6, dtype=np.float32))
    rec.stop()
    assert rec.nothing_played


# --- system audio on a Mac (process taps) ------------------------------------


def _mac(monkeypatch):
    monkeypatch.setattr(audio, "_taps", lambda: True)
    monkeypatch.setattr(audio, "_pyaudio", lambda: None)


def test_a_mac_has_one_system_audio_source(monkeypatch):
    _mac(monkeypatch)
    assert audio.speakers_supported()
    assert audio.list_loopback_devices() == []
    expected = InputDevice(-1, audio.MAC_SYSTEM_AUDIO, loopback=True)
    assert audio.resolve_speaker(None) == expected
    # A name saved on Windows still means everything the Mac plays.
    assert audio.resolve_speaker("Speakers (Realtek(R) Audio)") == expected


def test_a_mac_records_system_audio_from_a_tap(monkeypatch):
    _mac(monkeypatch)
    made = []

    class FakeTap(FakeLoopbackStream):
        def __init__(self, callback):
            super().__init__(None, callback)
            made.append(self)

    monkeypatch.setattr(audio.mac_audio, "TapStream", FakeTap)
    clock = [100.0]
    monkeypatch.setattr(audio.time, "monotonic", lambda: clock[0])
    rec = audio.Recorder()
    rec.start(audio.resolve_speaker(None))
    assert rec.is_loopback and made[0].started
    clock[0] += 0.1
    made[0].callback(np.full(4_800, 0.5, dtype=np.float32))
    clip = rec.stop()
    assert made[0].closed and not rec.nothing_played
    assert abs(clip.size - SAMPLE_RATE // 10) <= 2


def test_permission_is_only_checked_on_a_mac(monkeypatch):
    monkeypatch.setattr(audio.mac_audio, "permission_denied", lambda: True)
    assert not audio.system_audio_denied()
    _mac(monkeypatch)
    assert audio.system_audio_denied()
