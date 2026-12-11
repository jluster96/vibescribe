"""System audio on macOS 14.2+, through a Core Audio process tap.

A recording makes a global tap of everything the Mac plays except this app
(so the Play button isn't recorded), wraps it in a private aggregate device,
and reads that device with an IOProc. Both are destroyed when it stops,
including when starting fails partway.

The Core Audio functions are called through ctypes. PyObjC (already here for
pynput) is only used for ``CATapDescription``, an Objective-C class, and for
the dictionary that describes the aggregate device. Nothing is imported or
loaded until a tap is made, so the pure helpers can be tested anywhere.

The IOProc runs on a Core Audio thread: it only hands blocks to the callback,
which must not touch Tk.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import sys
import uuid
from collections.abc import Callable
from functools import cache

import numpy as np

log = logging.getLogger(__name__)

MIN_VERSION = (14, 2)  # process taps arrived in macOS 14.2

PERMISSION_HINT = (
    "Allow it in System Settings > Privacy & Security > Screen & System Audio Recording, "
    'under "System Audio Recording Only", then try again.'
)

_CORE_AUDIO = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
_CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_TCC = "/System/Library/PrivateFrameworks/TCC.framework/TCC"


def fourcc(code: str) -> int:
    """A Core Audio four-character code ('glob') as the integer it stands for."""
    if len(code) != 4:
        raise ValueError(f"not a four-character code: {code!r}")
    return int.from_bytes(code.encode("ascii"), "big")


def status_text(status: int) -> str:
    """An OSStatus for an error message: its four characters if it has them."""
    raw = (status & 0xFFFFFFFF).to_bytes(4, "big")
    if all(32 <= b < 127 for b in raw):
        return f"'{raw.decode('ascii')}'"
    return str(status)


_SYSTEM_OBJECT = 1  # kAudioObjectSystemObject
_UNKNOWN_OBJECT = 0  # kAudioObjectUnknown
_SCOPE_GLOBAL = fourcc("glob")
_ELEMENT_MAIN = 0
_PID_TO_PROCESS = fourcc("id2p")  # kAudioHardwarePropertyTranslatePIDToProcessObject
_DEFAULT_OUTPUT = fourcc("dOut")  # kAudioHardwarePropertyDefaultOutputDevice
_DEVICE_UID = fourcc("uid ")  # kAudioDevicePropertyDeviceUID
_NOMINAL_RATE = fourcc("nsrt")  # kAudioDevicePropertyNominalSampleRate
_TAP_FORMAT = fourcc("tfmt")  # kAudioTapPropertyFormat
_LINEAR_PCM = fourcc("lpcm")
_FLAG_FLOAT = 1  # kAudioFormatFlagIsFloat


def parse_version(text: str) -> tuple[int, ...]:
    """'14.2.1' -> (14, 2, 1). Anything unreadable is (0,)."""
    parts = []
    for piece in text.split("."):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    return tuple(parts) or (0,)


def version_supported(text: str) -> bool:
    """Whether a macOS version (as ``platform.mac_ver()`` gives it) has process taps."""
    return parse_version(text) >= MIN_VERSION


@cache
def taps_supported() -> bool:
    """Whether this Mac can record system audio with a process tap."""
    if sys.platform != "darwin" or not version_supported(platform.mac_ver()[0]):
        return False
    try:
        import objc  # noqa: F401  (PyObjC, for CATapDescription)

        lib = ctypes.CDLL(_CORE_AUDIO)
        lib.AudioHardwareCreateProcessTap  # noqa: B018  (raises if it's missing)
    except (ImportError, OSError, AttributeError):
        log.warning("Core Audio process taps are unavailable", exc_info=True)
        return False
    return True


def mix_buffers(buffers: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """One mono block from an AudioBufferList's buffers: (interleaved samples, channels).

    A device can deliver one interleaved buffer or one buffer per channel;
    every channel counts the same either way.
    """
    from vibescribe.audio import downmix

    parts = [(downmix(samples, channels), channels) for samples, channels in buffers if channels]
    parts = [(mono, channels) for mono, channels in parts if mono.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    if len(parts) == 1:
        return parts[0][0]
    frames = min(mono.size for mono, _ in parts)
    total = sum(channels for _, channels in parts)
    out = np.zeros(frames, dtype=np.float32)
    for mono, channels in parts:
        out += mono[:frames] * (channels / total)
    return out


def aggregate_description(tap_uid: str, output_uid: str | None, name: str = "VibeScribe") -> dict:
    """The dictionary for AudioHardwareCreateAggregateDevice: a private device holding the tap.

    The output device, when known, is its clock; the tap is drift-compensated to it.
    """
    description = {
        "name": f"{name} system audio",  # kAudioAggregateDeviceNameKey
        "uid": f"{name}-tap-{uuid.uuid4()}",  # kAudioAggregateDeviceUIDKey
        "private": 1,  # kAudioAggregateDeviceIsPrivateKey: only this process sees it
        "stacked": 0,  # kAudioAggregateDeviceIsStackedKey
        "tapautostart": 1,  # kAudioAggregateDeviceTapAutoStartKey
        # kAudioAggregateDeviceTapListKey; kAudioSubTapUIDKey, kAudioSubTapDriftCompensationKey
        "taps": [{"uid": tap_uid, "drift": 1}],
    }
    if output_uid:
        description["master"] = output_uid  # kAudioAggregateDeviceMainSubDeviceKey
        description["subdevices"] = [{"uid": output_uid}]  # kAudioSubDeviceUIDKey
    return description


# --- permission ------------------------------------------------------------


def permission_denied() -> bool:
    """Whether the System Audio Recording permission has been turned down.

    Asks TCC's preflight, which is private but what Apple's own sample code
    relies on. Unknown (never asked) counts as not denied: macOS asks when the
    recording starts. If TCC can't be asked, also not denied.
    """
    try:
        import objc  # noqa: F401
        from Foundation import NSString

        tcc = ctypes.CDLL(_TCC)
        preflight = tcc.TCCAccessPreflight
        preflight.restype = ctypes.c_int
        preflight.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        service = NSString.stringWithString_("kTCCServiceAudioCapture")
        return preflight(service.__c_void_p__(), None) == 1  # 0 granted, 1 denied, 2 unknown
    except Exception:
        log.debug("Could not check the System Audio Recording permission", exc_info=True)
        return False


# --- Core Audio through ctypes -------------------------------------------------


class _Address(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


class _StreamDescription(ctypes.Structure):  # AudioStreamBasicDescription
    _fields_ = [
        ("mSampleRate", ctypes.c_double),
        ("mFormatID", ctypes.c_uint32),
        ("mFormatFlags", ctypes.c_uint32),
        ("mBytesPerPacket", ctypes.c_uint32),
        ("mFramesPerPacket", ctypes.c_uint32),
        ("mBytesPerFrame", ctypes.c_uint32),
        ("mChannelsPerFrame", ctypes.c_uint32),
        ("mBitsPerChannel", ctypes.c_uint32),
        ("mReserved", ctypes.c_uint32),
    ]


class _AudioBuffer(ctypes.Structure):
    _fields_ = [
        ("mNumberChannels", ctypes.c_uint32),
        ("mDataByteSize", ctypes.c_uint32),
        ("mData", ctypes.c_void_p),
    ]


class _AudioBufferList(ctypes.Structure):
    _fields_ = [("mNumberBuffers", ctypes.c_uint32), ("mBuffers", _AudioBuffer * 1)]


_IOProc = ctypes.CFUNCTYPE(
    ctypes.c_int32,  # OSStatus
    ctypes.c_uint32,  # inDevice
    ctypes.c_void_p,  # inNow
    ctypes.POINTER(_AudioBufferList),  # inInputData
    ctypes.c_void_p,  # inInputTime
    ctypes.c_void_p,  # outOutputData
    ctypes.c_void_p,  # inOutputTime
    ctypes.c_void_p,  # inClientData
)


@cache
def _core_audio() -> ctypes.CDLL:
    # CDLL releases the GIL during each call, so AudioDeviceStop can wait for
    # an IOProc that needs the GIL to finish.
    lib = ctypes.CDLL(_CORE_AUDIO)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    signatures = {
        "AudioObjectGetPropertyData": [
            ctypes.c_uint32,
            ctypes.POINTER(_Address),
            ctypes.c_uint32,
            ctypes.c_void_p,
            u32p,
            ctypes.c_void_p,
        ],
        "AudioHardwareCreateProcessTap": [ctypes.c_void_p, u32p],
        "AudioHardwareDestroyProcessTap": [ctypes.c_uint32],
        "AudioHardwareCreateAggregateDevice": [ctypes.c_void_p, u32p],
        "AudioHardwareDestroyAggregateDevice": [ctypes.c_uint32],
        "AudioDeviceCreateIOProcID": [
            ctypes.c_uint32,
            _IOProc,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ],
        "AudioDeviceDestroyIOProcID": [ctypes.c_uint32, ctypes.c_void_p],
        "AudioDeviceStart": [ctypes.c_uint32, ctypes.c_void_p],
        "AudioDeviceStop": [ctypes.c_uint32, ctypes.c_void_p],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int32
    return lib


def _check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"Couldn't {what} (Core Audio error {status_text(status)})")


def _get(obj: int, selector: int, value: ctypes._SimpleCData | ctypes.Structure, qualifier=None):  # noqa: ANN001
    """Read a property into ``value`` (a ctypes object); returns it."""
    address = _Address(selector, _SCOPE_GLOBAL, _ELEMENT_MAIN)
    size = ctypes.c_uint32(ctypes.sizeof(value))
    q_size, q_ptr = 0, None
    if qualifier is not None:
        q_size, q_ptr = ctypes.sizeof(qualifier), ctypes.byref(qualifier)
    status = _core_audio().AudioObjectGetPropertyData(
        obj, ctypes.byref(address), q_size, q_ptr, ctypes.byref(size), ctypes.byref(value)
    )
    _check(status, f"read Core Audio property {status_text(selector)}")
    return value


def _own_process_object() -> int:
    """This process's Core Audio object, to leave out of the tap (0 if it has none yet)."""
    try:
        pid = ctypes.c_int32(os.getpid())
        return _get(_SYSTEM_OBJECT, _PID_TO_PROCESS, ctypes.c_uint32(), pid).value
    except RuntimeError:
        log.debug("No Core Audio process object for this app", exc_info=True)
        return _UNKNOWN_OBJECT


def _default_output_uid() -> str | None:
    """The UID of the output the Mac plays to, as the aggregate device's clock."""
    try:
        import objc

        device = _get(_SYSTEM_OBJECT, _DEFAULT_OUTPUT, ctypes.c_uint32()).value
        if device == _UNKNOWN_OBJECT:
            return None
        ref = _get(device, _DEVICE_UID, ctypes.c_void_p()).value
        if not ref:
            return None
        # The CFString is ours to release; PyObjC keeps its own reference.
        uid = str(objc.objc_object(c_void_p=ref))
        cf = ctypes.CDLL(_CORE_FOUNDATION)
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease(ref)
        return uid
    except Exception:
        log.debug("Could not read the default output device", exc_info=True)
        return None


def _ns(value):  # noqa: ANN001, ANN202
    """Plain Python containers as Foundation ones, for Core Audio's CFDictionary."""
    from Foundation import NSMutableArray, NSMutableDictionary, NSNumber

    if isinstance(value, dict):
        out = NSMutableDictionary.dictionary()
        for key, item in value.items():
            out.setObject_forKey_(_ns(item), key)
        return out
    if isinstance(value, list):
        out = NSMutableArray.array()
        for item in value:
            out.addObject_(_ns(item))
        return out
    if isinstance(value, bool | int):
        return NSNumber.numberWithInt_(int(value))
    return value


def _tap_description(exclude: int):  # noqa: ANN202
    """A CATapDescription: stereo mix of all processes but ``exclude``, kept private."""
    import objc
    from Foundation import NSNumber

    _core_audio()  # loading the framework registers its Objective-C classes
    CATapDescription = objc.lookUpClass("CATapDescription")  # noqa: N806
    excluded = [NSNumber.numberWithUnsignedInt_(exclude)] if exclude else []
    description = CATapDescription.alloc().initStereoGlobalTapButExcludeProcesses_(excluded)
    description.setName_("VibeScribe")
    try:
        description.setPrivateTap_(True)  # only this process can see it
    except AttributeError:
        log.debug("CATapDescription has no privateTap property")
    return description


class TapStream:
    """Records what the Mac plays, as mono float32 blocks at the device's own rate.

    Has the ``start``/``stop``/``close`` of a sounddevice stream.
    """

    def __init__(self, callback: Callable[[np.ndarray], None]) -> None:
        if permission_denied():
            raise RuntimeError(
                f"VibeScribe isn't allowed to record system audio. {PERMISSION_HINT}"
            )
        self._callback = callback
        self._lib = _core_audio()
        self._tap = 0
        self._device = 0
        self._proc_id = ctypes.c_void_p()
        self._proc = _IOProc(self._on_io)  # kept so it isn't garbage-collected
        self._running = False
        try:
            self._open()
        except Exception:
            self.close()
            raise

    def _open(self) -> None:
        description = _tap_description(_own_process_object())
        tap = ctypes.c_uint32()
        _check(
            self._lib.AudioHardwareCreateProcessTap(description.__c_void_p__(), ctypes.byref(tap)),
            "make a system audio tap",
        )
        self._tap = tap.value
        fmt = _get(self._tap, _TAP_FORMAT, _StreamDescription())
        if (
            fmt.mFormatID != _LINEAR_PCM
            or not fmt.mFormatFlags & _FLAG_FLOAT
            or fmt.mBitsPerChannel != 32
        ):
            raise RuntimeError("System audio comes in a format VibeScribe can't read")
        tap_uid = str(description.UUID().UUIDString())
        aggregate = _ns(aggregate_description(tap_uid, _default_output_uid()))
        device = ctypes.c_uint32()
        _check(
            self._lib.AudioHardwareCreateAggregateDevice(
                aggregate.__c_void_p__(), ctypes.byref(device)
            ),
            "make a device for system audio",
        )
        self._device = device.value
        try:
            self.rate = int(_get(self._device, _NOMINAL_RATE, ctypes.c_double()).value)
        except RuntimeError:
            self.rate = int(fmt.mSampleRate)
        if self.rate <= 0:
            self.rate = int(fmt.mSampleRate) or 48_000
        _check(
            self._lib.AudioDeviceCreateIOProcID(
                self._device, self._proc, None, ctypes.byref(self._proc_id)
            ),
            "read the system audio device",
        )
        log.info("System audio tap ready at %d Hz", self.rate)

    def _on_io(self, device, now, input_data, input_time, output, output_time, client):  # noqa: ANN001
        if not input_data:
            return 0
        try:
            buffer_list = input_data.contents
            buffers = ctypes.cast(
                ctypes.addressof(buffer_list.mBuffers), ctypes.POINTER(_AudioBuffer)
            )
            parts = []
            for i in range(buffer_list.mNumberBuffers):
                buffer = buffers[i]
                if not buffer.mData or not buffer.mDataByteSize:
                    continue
                raw = ctypes.string_at(buffer.mData, buffer.mDataByteSize)
                parts.append((np.frombuffer(raw, dtype=np.float32), buffer.mNumberChannels))
            block = mix_buffers(parts)
            if block.size:
                self._callback(block)
        except Exception:
            log.exception("System audio callback failed")
        return 0

    def start(self) -> None:
        _check(self._lib.AudioDeviceStart(self._device, self._proc_id), "start system audio")
        self._running = True

    def stop(self) -> None:
        if self._running:
            self._running = False
            # Synchronous: no IOProc call is in flight once this returns.
            status = self._lib.AudioDeviceStop(self._device, self._proc_id)
            if status:
                log.warning("Stopping system audio failed: %s", status_text(status))

    def close(self) -> None:
        """Destroy the IOProc, the aggregate device and the tap, whatever exists of them."""
        self.stop()
        if self._proc_id.value:
            self._lib.AudioDeviceDestroyIOProcID(self._device, self._proc_id)
            self._proc_id = ctypes.c_void_p()
        if self._device:
            status = self._lib.AudioHardwareDestroyAggregateDevice(self._device)
            if status:
                log.warning("Destroying the system audio device failed: %s", status_text(status))
            self._device = 0
        if self._tap:
            status = self._lib.AudioHardwareDestroyProcessTap(self._tap)
            if status:
                log.warning("Destroying the system audio tap failed: %s", status_text(status))
            self._tap = 0
