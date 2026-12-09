"""Stopping a call stops both tracks, even if the microphone fails to stop."""

import pytest

# Imports Tk and Pillow's Tk support, but opens no window.
pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")


class Track:
    def __init__(self, fail=False):
        self.is_recording = True
        self.fail = fail
        self.nothing_played = False

    def stop(self):
        self.is_recording = False
        if self.fail:
            raise OSError("device gone")
        import numpy as np

        return np.zeros(0, np.float32)


class Live:
    cancelled = False
    typer = None

    def cancel(self):
        self.cancelled = True


@pytest.mark.parametrize("method", ["stop", "cancel"])
def test_a_failing_mic_still_stops_the_speakers(method):
    from vibescribe.ui.main_window import MainWindow

    win = MainWindow.__new__(MainWindow)
    win._recorder, win._others = Track(fail=True), Track()
    win._recording_call = True
    win._recording_source = "button"
    live = win._live = Live()
    with pytest.raises(OSError):
        if method == "stop":
            MainWindow.stop_recording(win, transcribe=False)
        else:
            MainWindow.cancel_recording(win)
    assert not win._others.is_recording
    assert not win._recording_call
    # The chunks already queued for transcription are dropped too.
    assert live.cancelled
    assert win._live is None


@pytest.mark.parametrize(
    ("source", "kind", "changes", "typed"),
    [
        ("hotkey", "mic", {}, True),
        ("hotkey", "speaker", {}, True),
        ("hotkey", "call", {}, False),  # calls are never typed
        ("button", "mic", {}, False),  # this window has focus
        ("hotkey", "mic", {"toggle_mode": False}, False),  # the hotkey is held down
        ("hotkey", "mic", {"live_typing": False}, False),
        ("hotkey", "mic", {"auto_paste": False}, True),  # its own setting
        ("hotkey", "mic", {"own_window": True}, False),  # keys would press our buttons
    ],
)
def test_when_text_is_typed_while_recording(source, kind, changes, typed, monkeypatch):
    from dataclasses import replace

    from vibescribe import live_typing
    from vibescribe.settings import Settings
    from vibescribe.ui import main_window
    from vibescribe.ui.main_window import MainWindow

    own = changes.pop("own_window", False)
    monkeypatch.setattr(main_window, "foreground_window", lambda: "focused")
    monkeypatch.setattr(live_typing, "is_own_window", lambda window: own)
    win = MainWindow.__new__(MainWindow)
    win.settings = replace(Settings(toggle_mode=True, live_typing=True), **changes)
    assert (MainWindow._new_typer(win, source, kind) is not None) is typed


class Hotkey:
    """A MainWindow with stand-ins for recording, to follow what the hotkey does."""

    def __init__(self):
        from vibescribe.ui.main_window import MainWindow

        win = MainWindow.__new__(MainWindow)
        win._recorder = Track()
        win._recorder.is_recording = False
        win._recording_source = None
        win._press_began = False
        win._tapped = False
        self.log = []

        def start(source):
            win._recorder.is_recording = True
            win._recording_source = source
            win._tapped = False
            self.log.append("start")

        def stop(transcribe=True):
            win._recorder.is_recording = False
            self.log.append("stop")

        def cancel():
            win._recorder.is_recording = False
            self.log.append("cancel")

        win.start_recording, win.stop_recording, win.cancel_recording = start, stop, cancel
        self.win = win

    def __getattr__(self, name):  # held, toggled, released, cancelled
        from vibescribe.ui.main_window import MainWindow

        return lambda: getattr(MainWindow, f"_on_hotkey_{name}")(self.win)


def test_tap_mode_a_quick_tap_starts_and_the_next_stops():
    h = Hotkey()
    h.toggled()  # released before the hold delay
    assert h.log == ["start"] and h.win._tapped
    h.toggled()
    assert h.log == ["start", "stop"]


def test_tap_mode_a_tap_after_the_hold_delay_keeps_recording():
    h = Hotkey()
    h.held()  # recording starts while the key is down
    h.toggled()  # it was a tap after all
    assert h.log == ["start"] and h.win._tapped
    h.held()  # the next press doesn't start another
    h.toggled()
    assert h.log == ["start", "stop"]


def test_tap_mode_holding_is_push_to_talk():
    h = Hotkey()
    h.held()
    h.released()
    assert h.log == ["start", "stop"]
    assert not h.win._tapped


def test_tap_mode_holding_the_key_stops_a_tapped_recording():
    h = Hotkey()
    h.toggled()
    h.held()
    h.released()
    assert h.log == ["start", "stop"]


def test_a_shortcut_only_cancels_the_recording_its_press_started():
    h = Hotkey()
    h.toggled()  # a tapped recording is running
    h.cancelled()  # Right Ctrl+C while dictating
    assert h.log == ["start"]
    h.toggled()
    h.held()  # a new press starts one...
    h.cancelled()  # ...and turns out to be Right Ctrl+C
    assert h.log == ["start", "stop", "start", "cancel"]


def test_a_button_recording_is_left_alone_by_the_hotkey():
    h = Hotkey()
    h.win._recorder.is_recording = True
    h.win._recording_source = "button"
    h.held()
    h.cancelled()
    h.released()
    h.toggled()
    assert h.log == []


@pytest.mark.parametrize(
    ("quiet_for", "tapped", "source", "loopback", "due"),
    [
        (31, True, "hotkey", False, True),
        (29, True, "hotkey", False, False),
        (31, False, "hotkey", False, False),  # held down: the release stops it
        (31, True, "button", False, False),
        (31, True, "hotkey", True, False),  # speakers can be quiet for a while
    ],
)
def test_a_tapped_dictation_stops_after_a_long_pause(quiet_for, tapped, source, loopback, due):
    from types import SimpleNamespace

    from vibescribe.ui.main_window import MainWindow

    win = MainWindow.__new__(MainWindow)
    win._recorder = SimpleNamespace(is_loopback=loopback)
    win._recording_source, win._tapped, win._recording_call = source, tapped, False
    win._last_sound = 100.0
    assert MainWindow._pause_stop_due(win, 100.0 + quiet_for) is due


def test_stopping_a_live_typed_dictation_from_the_window_copies_only_the_rest():
    from types import SimpleNamespace

    from vibescribe.live_typing import LiveTyper
    from vibescribe.ui.main_window import MainWindow

    win = MainWindow.__new__(MainWindow)
    win._typers, win._streams = {}, {}
    win._start_job = lambda: 7
    win._meta = lambda *a, **k: {}
    win._set_status = win._refresh_state = lambda *a: None
    win._transcribing_status = lambda live: ""
    typer = LiveTyper("app")
    typer.add("One.")
    typer.take("app", False)
    stream = SimpleNamespace(request=None, is_call=False, finish=lambda done: None)
    live = SimpleNamespace(typer=typer, stream=stream, duration=3.0, job=None)
    MainWindow._finish_live(win, live, paste=False)  # the Record button
    assert win._typers[7] is typer
    typer.add("Two.")  # the last chunk isn't typed into this window
    end = typer.finish("One. Two.", "VibeScribe", False)
    assert (end.action, end.text, end.reason) == ("copy", " Two.", "focus")
