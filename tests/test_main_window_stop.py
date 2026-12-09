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
