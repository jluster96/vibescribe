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
        ("hotkey", "mic", {"auto_paste": False}, False),
    ],
)
def test_when_text_is_typed_while_recording(source, kind, changes, typed):
    from dataclasses import replace

    from vibescribe.settings import Settings
    from vibescribe.ui.main_window import MainWindow

    win = MainWindow.__new__(MainWindow)
    win.settings = replace(Settings(toggle_mode=True, live_typing=True), **changes)
    assert (MainWindow._new_typer(win, source, kind) is not None) is typed
