"""Recording (from a microphone or system audio) and playback.

Audio is kept in memory as mono float32 at 16 kHz, the format Whisper
expects, so nothing is written to disk and no ffmpeg is needed.

On Windows, system audio is recorded with WASAPI loopback through
PyAudioWPatch, because the PortAudio build that ships with sounddevice doesn't
offer loopback devices. On macOS 14.2+ it comes from a Core Audio process tap
(``mac_audio``): one source, everything the Mac plays but this app.
"""

from __future__ import annotations

import io
import logging
import sys
import threading
import time
import wave
from dataclasses import dataclass

import numpy as np

from vibescribe import levels, mac_audio

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
MIN_DURATION_SECONDS = 0.3

# PyAudioWPatch's name for a loopback device is the output's name plus this.
_PYAUDIO_LOOPBACK_TAG = " [Loopback]"
# Loopback delivers nothing while nothing plays. A gap longer than this
# between buffers is filled with silence, so the clip keeps real time.
GAP_TOLERANCE_SECONDS = 0.1
# Quieter than this (about -80 dBFS) is silence. A Mac's tap sends silence
# while nothing plays, where Windows sends nothing at all.
AUDIBLE_LEVEL = 1e-4
# The one system audio source on a Mac.
MAC_SYSTEM_AUDIO = "All sound on this Mac"


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    loopback: bool = False  # records what an output device plays


def _sd():
    # Imported lazily so the pure helpers below work without PortAudio
    # (e.g. in CI), and so a missing audio driver produces a clear error.
    import sounddevice

    return sounddevice


def list_microphones() -> list[InputDevice]:
    """Microphones on the default host API.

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


def _pyaudio():
    """PyAudioWPatch, or None where it isn't available (anything but Windows)."""
    if sys.platform != "win32":
        return None
    try:
        import pyaudiowpatch
    except ImportError:
        log.warning("PyAudioWPatch is missing; system audio sources are unavailable")
        return None
    return pyaudiowpatch


def loopback_name(raw: str) -> str:
    """The output device's own name, from PyAudioWPatch's loopback device name."""
    if raw.endswith(_PYAUDIO_LOOPBACK_TAG):
        return raw[: -len(_PYAUDIO_LOOPBACK_TAG)]
    return raw


def number_duplicates(names: list[str]) -> list[str]:
    """Tell apart devices with the same name: "Headphones", "Headphones (2)"...

    Names are saved rather than PortAudio indexes, which change between runs,
    so a repeated name needs a stable suffix to pick the right device again.
    """
    seen: dict[str, int] = {}
    out = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return out


def _named_loopbacks(pa) -> list[tuple[str, dict]]:  # noqa: ANN001
    """Loopback devices with their display names, duplicates numbered."""
    infos = _loopback_infos(pa)
    names = number_duplicates([loopback_name(i["name"]) for i in infos])
    return list(zip(names, infos, strict=True))


def _loopback_infos(pa) -> list[dict]:  # noqa: ANN001
    """PyAudioWPatch's loopback devices, each once (its generator can repeat one)."""
    seen: set[int] = set()
    infos = []
    for info in pa.get_loopback_device_info_generator():
        if info["index"] not in seen:
            seen.add(info["index"])
            infos.append(info)
    return infos


def _taps() -> bool:
    """Whether system audio comes from a Core Audio process tap (macOS 14.2+)."""
    return sys.platform == "darwin" and mac_audio.taps_supported()


def list_loopback_devices() -> list[InputDevice]:
    """Output devices to pick from for system audio.

    Empty on a Mac, where the one source (everything it plays) is the default,
    and where system audio can't be recorded.
    """
    pyaudio = _pyaudio()
    if pyaudio is None:
        return []
    pa = pyaudio.PyAudio()
    try:
        return [
            InputDevice(index=info["index"], name=name, loopback=True)
            for name, info in _named_loopbacks(pa)
        ]
    finally:
        pa.terminate()


def speakers_supported() -> bool:
    """Whether system audio can be recorded here (Windows, or macOS 14.2+)."""
    return _taps() or _pyaudio() is not None


def system_audio_denied() -> bool:
    """Whether a Mac has turned down the permission to record system audio."""
    return _taps() and mac_audio.permission_denied()


def resolve_microphone(name: str | None) -> InputDevice | None:
    """The microphone saved in settings, or None for the default one."""
    if not name:
        return None
    for device in list_microphones():
        if device.name == name:
            return device
    log.warning("Saved microphone %r not found; using the default microphone", name)
    return None


def default_microphone_name() -> str | None:
    """The name of the system's default microphone, if there is one."""
    try:
        return _sd().query_devices(kind="input")["name"]
    except Exception:
        return None


def resolve_speaker(name: str | None) -> InputDevice:
    """The output to record, by its name in settings; None means the default speakers.

    The default is looked up each time, so it follows whatever Windows is
    playing to right now. A saved output that has gone falls back to the
    default speakers, not to a microphone, so the source the user picked is kept.
    On a Mac it's always everything the Mac plays.
    """
    if _taps():
        return InputDevice(index=-1, name=MAC_SYSTEM_AUDIO, loopback=True)
    pyaudio = _pyaudio()
    if pyaudio is None:
        raise RuntimeError("System audio recording isn't available on this computer")
    pa = pyaudio.PyAudio()
    try:
        return _pick_speaker(pa, name)
    finally:
        pa.terminate()


def _pick_speaker(pa, name: str | None) -> InputDevice:  # noqa: ANN001
    named = _named_loopbacks(pa)
    if not named:
        raise RuntimeError("No speakers or headphones to record from")
    if name:
        for n, info in named:
            if n == name:
                return InputDevice(index=info["index"], name=n, loopback=True)
        log.warning("Saved speaker %r not found; using the default speakers", name)
    try:
        default = pa.get_default_wasapi_loopback()
    except Exception:
        log.debug("No default loopback device", exc_info=True)
        default = None
    if default is not None:
        for n, info in named:
            if info["index"] == default["index"]:
                return InputDevice(index=info["index"], name=n, loopback=True)
    n, info = named[0]
    return InputDevice(index=info["index"], name=n, loopback=True)


def downmix(interleaved: np.ndarray, channels: int) -> np.ndarray:
    """Average interleaved multi-channel samples into mono float32."""
    if channels <= 1:
        return interleaved.astype(np.float32, copy=False)
    usable = interleaved.size - interleaved.size % channels
    frames = interleaved[:usable].reshape(-1, channels)
    return frames.mean(axis=1, dtype=np.float32)


def silence_gap(
    wall_seconds: float, frames: int, rate: int, tolerance: float = GAP_TOLERANCE_SECONDS
) -> int:
    """Frames of silence to insert so ``frames`` catches up with the wall clock.

    WASAPI loopback sends no buffers while nothing is playing, so the frames
    received fall behind the time that has passed. Small shortfalls are just
    buffering and are left alone.
    """
    missing = int(wall_seconds * rate) - frames
    return missing if missing > tolerance * rate else 0


def resample(audio: np.ndarray, from_rate: int, to_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Linear-interpolation resample. Plenty for speech going into Whisper."""
    if from_rate == to_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.size / from_rate
    n_out = max(1, int(round(duration * to_rate)))
    x_old = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class Resampler:
    """Resamples a stream piece by piece, with no seams or drift between pieces.

    Resampling each piece on its own would round its length every time, and
    over an hour of pieces those roundings add up to a noticeable drift.
    """

    def __init__(self, from_rate: int, to_rate: int = SAMPLE_RATE) -> None:
        self.from_rate = from_rate
        self.to_rate = to_rate
        self._ratio = from_rate / to_rate
        self._seen = 0  # input samples so far
        self._made = 0  # output samples so far
        self._last: float | None = None  # the previous piece's last sample

    def __call__(self, piece: np.ndarray) -> np.ndarray:
        piece = piece.astype(np.float32, copy=False)
        if self.from_rate == self.to_rate or piece.size == 0:
            return piece
        if self._last is None:
            xp = np.arange(piece.size, dtype=np.float64)
            fp = piece
        else:
            xp = np.arange(self._seen - 1, self._seen + piece.size, dtype=np.float64)
            fp = np.concatenate([[self._last], piece])
        self._seen += piece.size
        self._last = float(piece[-1])
        # Output sample k sits at input position k * ratio; make those we have samples for.
        end = int((self._seen - 1) / self._ratio) + 1
        positions = np.arange(self._made, end, dtype=np.float64) * self._ratio
        self._made = max(self._made, end)
        return np.interp(positions, xp, fp).astype(np.float32)


_MIX_BLOCK = 1 << 20  # samples


def mix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two tracks played together, for listening back to a call.

    Works for float tracks and for 16-bit ones (which it returns as 16-bit).
    """
    if a.dtype == np.int16 and b.dtype == np.int16:
        out = np.zeros(max(a.size, b.size), dtype=np.int16)
        # A block at a time, so an hour-long call needs no full-length 32-bit copies.
        for i in range(0, out.size, _MIX_BLOCK):
            block = np.zeros(min(_MIX_BLOCK, out.size - i), dtype=np.int32)
            for track in (a, b):
                part = track[i : i + block.size]
                block[: part.size] += part
            out[i : i + block.size] = np.clip(block, -32767, 32767)
        return out
    a, b = to_float32(a), to_float32(b)
    out = np.zeros(max(a.size, b.size), dtype=np.float32)
    out[: a.size] += a
    out[: b.size] += b
    return np.clip(out, -1.0, 1.0)


def to_float32(audio: np.ndarray) -> np.ndarray:
    """16-bit samples (as kept for playback) back to float [-1, 1]; float passes through."""
    if audio.dtype == np.int16:
        return audio.astype(np.float32) / 32767
    return audio.astype(np.float32, copy=False)


def to_int16(audio: np.ndarray) -> np.ndarray:
    """Float [-1, 1] to int16 without wrap-around on full-scale samples."""
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def to_wav_bytes(audio: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono float audio as a 16-bit WAV file in memory."""
    buf = io.BytesIO()
    samples = audio if audio.dtype == np.int16 else to_int16(audio)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def duration_seconds(audio: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    return audio.size / rate


def is_too_short(audio: np.ndarray, rate: int = SAMPLE_RATE) -> bool:
    """Accidental taps produce clips Whisper tends to hallucinate on."""
    return duration_seconds(audio, rate) < MIN_DURATION_SECONDS


class _LoopbackStream:
    """WASAPI loopback capture of an output device, at its native format.

    Has the ``start``/``stop``/``close`` of a sounddevice stream, and hands the
    callback mono float32 blocks.
    """

    def __init__(self, name: str, callback) -> None:  # noqa: ANN001
        pyaudio = _pyaudio()
        if pyaudio is None:
            raise RuntimeError("System audio recording isn't available on this computer")
        self._pyaudio = pyaudio
        self._pa = pyaudio.PyAudio()
        try:
            info = next((i for n, i in _named_loopbacks(self._pa) if n == name), None)
            if info is None:
                raise RuntimeError(f"Output device {name!r} is no longer available")
            self.channels = max(1, int(info["maxInputChannels"]))
            self.rate = int(info["defaultSampleRate"])
            self._callback = callback
            self._stream = self._pa.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.rate,
                input=True,
                input_device_index=info["index"],
                frames_per_buffer=1024,
                stream_callback=self._on_data,
                start=False,
            )
        except Exception:
            self._pa.terminate()
            raise

    def _on_data(self, in_data, frame_count, time_info, status):  # noqa: ANN001
        if status:
            log.debug("Loopback stream status: %s", status)
        try:
            self._callback(downmix(np.frombuffer(in_data, dtype=np.float32), self.channels))
        except Exception:
            log.exception("Loopback callback failed")
        return (None, self._pyaudio.paContinue)

    def start(self) -> None:
        self._stream.start_stream()

    def stop(self) -> None:
        self._stream.stop_stream()

    def close(self) -> None:
        try:
            self._stream.close()
        finally:
            self._pa.terminate()


def _system_audio_stream(name: str, callback):  # noqa: ANN001, ANN202
    """A stream of what an output plays: a process tap on a Mac, else WASAPI loopback."""
    if _taps():
        return mac_audio.TapStream(callback)
    return _LoopbackStream(name, callback)


def is_audible(block: np.ndarray) -> bool:
    return block.size > 0 and float(np.max(np.abs(block))) > AUDIBLE_LEVEL


class Recorder:
    """Records from a microphone or system audio until ``stop()`` returns the audio."""

    def __init__(self) -> None:
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._rate = SAMPLE_RATE
        self._frames = 0
        self._peak = 0.0  # loudest block since the level was last read
        self._loopback = False
        self._started_at = 0.0
        self._heard = False  # a system audio block wasn't silent
        self._resampler: Resampler | None = None  # set once take_new() is used
        # After stop(): True if a system audio source played nothing but silence.
        self.nothing_played = False

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    @property
    def is_loopback(self) -> bool:
        """Whether the current (or last) recording is of system audio."""
        return self._loopback

    def start(self, device: InputDevice | None = None) -> None:
        if self._stream is not None:
            return
        with self._lock:
            self._chunks = []
            self._frames = 0
            self._heard = False
            self._peak = 0.0
            self._started_at = time.monotonic()
        self.nothing_played = False
        self._resampler = None
        self._loopback = bool(device and device.loopback)
        if self._loopback:
            stream = _system_audio_stream(device.name, self._add_loopback_block)
            self._rate = stream.rate
            with self._lock:
                self._started_at = time.monotonic()
            stream.start()
            self._stream = stream
            return
        sd = _sd()
        index = device.index if device is not None else None
        try:
            self._rate = SAMPLE_RATE
            stream = self._open(sd, index, SAMPLE_RATE)
        except sd.PortAudioError:
            # Some devices/host APIs refuse 16 kHz; record natively and resample.
            native = int(sd.query_devices(index, "input")["default_samplerate"])
            log.info("Device rejected %d Hz; recording at %d Hz", SAMPLE_RATE, native)
            self._rate = native
            stream = self._open(sd, index, native)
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
        self._add_block(indata[:, 0].copy())

    def _add_block(self, block: np.ndarray) -> None:
        loudness = levels.rms(block)
        with self._lock:
            self._chunks.append(block)
            self._frames += len(block)
            self._peak = max(self._peak, loudness)

    def _add_loopback_block(self, block: np.ndarray) -> None:
        # The block ends now, so it began len(block) frames ago.
        with self._lock:
            wall = time.monotonic() - self._started_at - len(block) / self._rate
            self._pad_silence(wall)
            if not self._heard and is_audible(block):
                self._heard = True
        self._add_block(block)

    def _pad_silence(self, wall_seconds: float) -> None:
        """Fill a loopback gap up to ``wall_seconds``. Call with the lock held."""
        gap = silence_gap(wall_seconds, self._frames, self._rate)
        if gap:
            self._chunks.append(np.zeros(gap, dtype=np.float32))
            self._frames += gap

    def take_level(self) -> float:
        """Loudness (0..1) of the loudest block since the last call, then reset."""
        with self._lock:
            peak, self._peak = self._peak, 0.0
        return levels.normalize(peak)

    @property
    def elapsed(self) -> float:
        """Seconds of audio recorded so far."""
        with self._lock:
            if self._loopback and self._stream is not None:
                # Loopback can go quiet for a while: count the time, not the buffers.
                return max(self._frames / self._rate, time.monotonic() - self._started_at)
            return self._frames / self._rate

    def take_new(self) -> np.ndarray:
        """The audio recorded since the last call (mono float32, 16 kHz).

        What it returns is no longer kept, so a long recording read this way
        doesn't pile up in memory. ``stop()`` then returns only the rest.
        """
        with self._lock:
            if self._loopback and self._stream is not None:
                # Silence while nothing plays, so the track keeps up with the clock.
                self._pad_silence(time.monotonic() - self._started_at)
            chunks, self._chunks = self._chunks, []
        if self._resampler is None:
            self._resampler = Resampler(self._rate)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return self._resampler(np.concatenate(chunks))

    def stop(self) -> np.ndarray:
        """Stop and return what was recorded (mono float32, 16 kHz).

        That's everything, or after ``take_new()`` everything since its last call.
        """
        stream, self._stream = self._stream, None
        ended_at = time.monotonic()
        if stream is not None:
            # stop() waits for pending buffers, so the end of speech isn't lost.
            stream.stop()
            stream.close()
        with self._lock:
            if self._loopback:
                self.nothing_played = not self._heard
                self._pad_silence(ended_at - self._started_at)
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        if self._resampler is not None:
            return self._resampler(np.concatenate(chunks))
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
