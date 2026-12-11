import numpy as np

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


def test_aggregate_description():
    d = mac_audio.aggregate_description("TAP-UUID", "BuiltInSpeakerDevice")
    assert d["private"] == 1 and d["tapautostart"] == 1
    assert d["taps"] == [{"uid": "TAP-UUID", "drift": 1}]
    assert d["master"] == "BuiltInSpeakerDevice"
    assert d["subdevices"] == [{"uid": "BuiltInSpeakerDevice"}]
    # Each device gets its own UID, so one left over can't clash with the next.
    assert d["uid"] != mac_audio.aggregate_description("TAP-UUID", None)["uid"]


def test_aggregate_description_without_an_output():
    d = mac_audio.aggregate_description("TAP-UUID", None)
    assert "master" not in d and "subdevices" not in d
