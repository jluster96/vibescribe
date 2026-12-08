"""Microphone recording and playback.

Audio is kept in memory as mono float32 at 16 kHz, the format Whisper
expects, so nothing is written to disk and no ffmpeg is needed.
"""

from __future__ import annotations

import io
import logging
import threading
import wave
from dataclasses import dataclass

import numpy as np

from vibescribe import levels

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
MIN_DURATION_SECONDS = 0.3


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str


def _sd():
    # Imported lazily so the pure helpers below work without PortAudio
    # (e.g. in CI), and so a missing audio driver produces a clear error.
    import sounddevice

    return sounddevice


def list_input_devices() -> list[InputDevice]:
    """Input devices on the default host API.

    Windows lists every microphone several times (MME, DirectSound, WASAPI,
    WDM-KS). Showing only the default host API avoids duplicates and uses
    one that resamples to 16 kHz for us.
    """
    sd = _sd()
    try:
        default_hostapi = sd.query_devices(kind="input")["hostapi"]
    except Exception:
        default_hostapi = None
    devices = []
    for index, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] < 1:
            continue
        if default_hostapi is not None and info["hostapi"] != default_hostapi:
            continue
        devices.append(InputDevice(index=index, name=info["name"]))
    return devices


def resolve_device(name: str | None) -> int | None:
    """PortAudio index for a saved device name, or None for the system default."""
    if not name:
        return None
    for device in list_input_devices():
        if device.name == name:
            return device.index
    log.warning("Saved input device %r not found; using the system default", name)
    return None


def resample(audio: np.ndarray, from_rate: int, to_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Linear-interpolation resample. Plenty for speech going into Whisper."""
    if from_rate == to_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.size / from_rate
    n_out = max(1, int(round(duration * to_rate)))
    x_old = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def to_int16(audio: np.ndarray) -> np.ndarray:
    """Float [-1, 1] to int16 without wrap-around on full-scale samples."""
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def to_wav_bytes(audio: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono float audio as a 16-bit WAV file in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(to_int16(audio).tobytes())
    return buf.getvalue()


def duration_seconds(audio: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    return audio.size / rate


def is_too_short(audio: np.ndarray, rate: int = SAMPLE_RATE) -> bool:
    """Accidental taps produce clips Whisper tends to hallucinate on."""
    return duration_seconds(audio, rate) < MIN_DURATION_SECONDS


class Recorder:
    """Records from a microphone until ``stop()`` returns the audio."""

    def __init__(self) -> None:
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._rate = SAMPLE_RATE
        self._frames = 0
        self._peak = 0.0  # loudest block since the level was last read

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    def start(self, device: int | None = None) -> None:
        if self._stream is not None:
            return
        sd = _sd()
        with self._lock:
            self._chunks = []
            self._frames = 0
            self._peak = 0.0
        try:
            self._rate = SAMPLE_RATE
            stream = self._open(sd, device, SAMPLE_RATE)
        except sd.PortAudioError:
            # Some devices/host APIs refuse 16 kHz; record natively and resample.
            native = int(sd.query_devices(device, "input")["default_samplerate"])
            log.info("Device rejected %d Hz; recording at %d Hz", SAMPLE_RATE, native)
            self._rate = native
            stream = self._open(sd, device, native)
        stream.start()
        self._stream = stream

    def _open(self, sd, device: int | None, rate: int):  # noqa: ANN001
        return sd.InputStream(
            device=device,
            samplerate=rate,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )

    def _callback(self, indata, frames, time, status) -> None:  # noqa: ANN001
        if status:
            log.debug("Input stream status: %s", status)
        block = indata[:, 0].copy()
        loudness = levels.rms(block)
        with self._lock:
            self._chunks.append(block)
            self._frames += len(block)
            self._peak = max(self._peak, loudness)

    def take_level(self) -> float:
        """Loudness (0..1) of the loudest block since the last call, then reset."""
        with self._lock:
            peak, self._peak = self._peak, 0.0
        return levels.normalize(peak)

    @property
    def elapsed(self) -> float:
        """Seconds of audio recorded so far."""
        with self._lock:
            return self._frames / self._rate

    def stop(self) -> np.ndarray:
        """Stop and return everything recorded (mono float32, 16 kHz)."""
        stream, self._stream = self._stream, None
        if stream is not None:
            # stop() waits for pending buffers, so the end of speech isn't lost.
            stream.stop()
            stream.close()
        with self._lock:
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return resample(np.concatenate(chunks), self._rate, SAMPLE_RATE)


class Player:
    """Non-blocking playback of an in-memory clip."""

    def play(self, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
        _sd().play(audio, rate)

    def stop(self) -> None:
        _sd().stop()

    @property
    def is_playing(self) -> bool:
        try:
            return bool(_sd().get_stream().active)
        except RuntimeError:  # nothing has been played yet
            return False
