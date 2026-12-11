import ctypes

import numpy as np
import pytest

from vibescribe import mac_audio


def test_fourcc():
    assert mac_audio.fourcc("glob") == 0x676C6F62
    assert mac_audio.fourcc("uid ") == 0x75696420


def test_status_text():
    assert mac_audio.status_text(mac_audio.fourcc("who?")) == "'who?'"
    assert mac_audio.status_text(-50) == "-50"
    assert mac_audio.status_text(0x6E6F7065) == "'nope'"


def test_version_gating():
    assert mac_audio.parse_version("14.2.1") == (14, 2, 1)
    assert mac_audio.parse_version("") == (0,)
    assert not mac_audio.version_supported("13.6.7")
    assert not mac_audio.version_supported("14.1.2")
    assert mac_audio.version_supported("14.2")
    assert mac_audio.version_supported("15.0")
    assert mac_audio.version_supported("26.1")
    assert not mac_audio.version_supported("")


def test_no_taps_outside_a_mac(monkeypatch):
    mac_audio.taps_supported.cache_clear()
    monkeypatch.setattr(mac_audio.sys, "platform", "win32")
    try:
        assert not mac_audio.taps_supported()
    finally:
        mac_audio.taps_supported.cache_clear()


def test_no_taps_before_14_2(monkeypatch):
    mac_audio.taps_supported.cache_clear()
    monkeypatch.setattr(mac_audio.sys, "platform", "darwin")
    monkeypatch.setattr(mac_audio.platform, "mac_ver", lambda: ("14.1.2", ("", "", ""), "arm64"))
    try:
        assert not mac_audio.taps_supported()
    finally:
        mac_audio.taps_supported.cache_clear()


def test_mix_one_interleaved_buffer():
    stereo = np.array([1.0, 0.0, 0.5, 0.5], dtype=np.float32)
    assert mac_audio.mix_buffers([(stereo, 2)]).tolist() == [0.5, 0.5]


def test_mix_one_buffer_per_channel():
    left = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    right = np.array([0.0, 0.0], dtype=np.float32)  # a short buffer limits the block
    out = mac_audio.mix_buffers([(left, 1), (right, 1)])
    assert out.dtype == np.float32
    assert out.tolist() == [0.5, 0.5]


def test_mix_nothing():
    assert mac_audio.mix_buffers([]).size == 0
    assert mac_audio.mix_buffers([(np.zeros(0, dtype=np.float32), 2)]).size == 0
    assert mac_audio.mix_buffers([(np.ones(4, dtype=np.float32), 0)]).size == 0


def test_aggregate_device_holds_only_the_tap():
    d = mac_audio.aggregate_description("TAP-UUID")
    assert d["private"] == 1 and d["tapautostart"] == 1
    assert d["taps"] == [{"uid": "TAP-UUID", "drift": 1}]
    # No hardware sub-device, whose inputs (a duplex interface's mic) would be mixed in.
    assert "subdevices" not in d and "master" not in d
    # Each device gets its own UID, so one left over can't clash with the next.
    assert d["uid"] != mac_audio.aggregate_description("TAP-UUID")["uid"]


class FakeCoreAudio:
    def __init__(self, start_status):
        self.start_status = start_status
        self.calls = []

    def AudioDeviceStart(self, device, proc):  # noqa: N802
        self.calls.append("start")
        return self.start_status

    def AudioDeviceStop(self, device, proc):  # noqa: N802
        self.calls.append("stop")
        return 0

    def AudioDeviceDestroyIOProcID(self, device, proc):  # noqa: N802
        self.calls.append("destroy ioproc")
        return 0

    def AudioHardwareDestroyAggregateDevice(self, device):  # noqa: N802
        self.calls.append("destroy device")
        return 0

    def AudioHardwareDestroyProcessTap(self, tap):  # noqa: N802
        self.calls.append("destroy tap")
        return 0


def _opened_tap(lib):
    """A TapStream as it is after _open(), without Core Audio."""
    stream = mac_audio.TapStream.__new__(mac_audio.TapStream)
    stream._lib, stream._tap, stream._device = lib, 7, 8
    stream._proc_id = ctypes.c_void_p(9)
    stream._running = False
    return stream


def test_a_failed_start_destroys_everything():
    lib = FakeCoreAudio(start_status=mac_audio.fourcc("nope"))
    stream = _opened_tap(lib)
    with pytest.raises(RuntimeError, match="'nope'"):
        stream.start()
    assert lib.calls == ["start", "destroy ioproc", "destroy device", "destroy tap"]
    stream.close()  # closing again does nothing more
    assert len(lib.calls) == 4


def test_close_after_recording():
    lib = FakeCoreAudio(start_status=0)
    stream = _opened_tap(lib)
    stream.start()
    stream.stop()
    stream.close()
    assert lib.calls == ["start", "stop", "destroy ioproc", "destroy device", "destroy tap"]
