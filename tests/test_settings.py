import json

import pytest

from vibescribe import settings as store
from vibescribe.hotkeys import DEFAULT_HOTKEY
from vibescribe.settings import Settings


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data" / "settings.json"


def test_defaults_when_missing(path):
    s = store.load(path)
    assert s == Settings()
    assert s.hotkey == DEFAULT_HOTKEY
    assert s.engine == "faster-whisper"
    assert s.use_gpu is False


def test_round_trip(path):
    s = Settings(
        hotkey="ctrl+shift+r",
        auto_paste=True,
        model="small",
        language="auto",
        mic_device_name="USB Mic",
        speaker_device_name="Headphones (2)",
        source="speaker",
        vocabulary="PostgreSQL",
    )
    store.save(s, path)
    assert store.load(path) == s


def test_corrupt_file_falls_back_to_defaults(path):
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert store.load(path) == Settings()


def test_invalid_values_are_replaced(path):
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {"hotkey": "+", "model": "huge", "language": "xx", "engine": "magic", "unknown_key": 1}
        )
    )
    s = store.load(path)
    assert s.hotkey == DEFAULT_HOTKEY
    assert s.model == Settings().model
    assert s.language == Settings().language
    assert s.engine == "faster-whisper"


@pytest.mark.parametrize(("saved", "loaded"), [("local", "faster-whisper"), ("cloud", "cloud")])
def test_engine_ids_from_older_versions(saved, loaded):
    assert Settings.from_dict({"engine": saved}).engine == loaded


def test_an_engine_that_is_not_available_falls_back(monkeypatch):
    from vibescribe.engines import CloudEngine

    monkeypatch.setattr(CloudEngine, "available", classmethod(lambda cls: False))
    assert Settings.from_dict({"engine": "cloud"}).engine == "faster-whisper"


def test_migrates_legacy_settings(path, tmp_path):
    legacy = tmp_path / "old" / "settings.json"
    legacy.parent.mkdir()
    # Format written by versions before 0.2.
    legacy.write_text(
        json.dumps({"hotkey": "ctrl+space", "auto_paste": True, "model": "large", "device_id": 1})
    )
    s = store.load(path, legacy_paths=(legacy,))
    assert s.hotkey == "ctrl+space"
    assert s.auto_paste is True
    assert s.model == "large-v3"
    assert s.mic_device_name is None  # old index can't be trusted
    assert path.exists()  # copied to the new location
    assert not hasattr(s, "device_id")


def test_new_file_wins_over_legacy(path, tmp_path):
    store.save(Settings(model="tiny"), path)
    legacy = tmp_path / "settings.json"
    legacy.write_text(json.dumps({"model": "medium"}))
    assert store.load(path, legacy_paths=(legacy,)).model == "tiny"


def test_new_options_default_and_validate(path):
    s = store.load(path)
    assert s.restore_clipboard is True
    assert s.save_history is True
    assert (s.overlay_x, s.overlay_y) == (None, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"overlay_x": "12", "overlay_y": 40, "restore_clipboard": 0}))
    s = store.load(path)
    assert (s.overlay_x, s.overlay_y) == (None, None)  # both or neither
    assert s.restore_clipboard is False
    store.save(Settings(overlay_x=-1200, overlay_y=300), path)
    assert (store.load(path).overlay_x, store.load(path).overlay_y) == (-1200, 300)


def _load(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return store.load(path)


def test_source_defaults_to_microphone(path):
    s = store.load(path)
    assert (s.source, s.mic_device_name, s.speaker_device_name) == ("mic", None, None)
    assert _load(path, {"source": "radio"}).source == "mic"
    assert _load(path, {"mic_device_name": 3, "speaker_device_name": ""}) == Settings()


def test_migrates_a_saved_microphone(path):
    s = _load(path, {"device_name": "USB Mic"})
    assert (s.source, s.mic_device_name, s.speaker_device_name) == ("mic", "USB Mic", None)


def test_migrates_a_saved_system_audio_source(path):
    s = _load(path, {"device_name": "System audio: Headphones (2)"})
    assert (s.source, s.mic_device_name, s.speaker_device_name) == (
        "speaker",
        None,
        "Headphones (2)",
    )
    store.save(s, path)
    saved = json.loads(path.read_text())
    assert "device_name" not in saved
    assert store.load(path) == s


def test_migrates_the_default_device(path):
    assert _load(path, {"device_name": None}) == Settings()


def test_new_settings_win_over_an_old_device_name(path):
    s = _load(path, {"device_name": "System audio: Old", "source": "mic", "mic_device_name": "A"})
    assert (s.source, s.mic_device_name, s.speaker_device_name) == ("mic", "A", "Old")


def test_call_is_a_source(path):
    assert _load(path, {"source": "call"}).source == "call"
