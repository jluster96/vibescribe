"""The floating pill on a real macOS window server (CI's macOS runners have one).

Checks what a unit test can't fake: that AppKit finds the pill's window and
that it is on screen, floating, once shown. Skipped elsewhere, and where Tk
can't open a window.
"""

import sys
import tkinter as tk

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    yield root
    root.destroy()


def test_pill_floats_and_is_visible_once_shown(root):
    import AppKit

    from vibescribe.ui import mac_window
    from vibescribe.ui.overlay import WINDOW_TITLE, WaveOverlay

    overlay = WaveOverlay(
        root,
        168,
        40,
        12,
        13,
        None,
        on_open=lambda: None,
        on_exit=lambda: None,
        on_moved=lambda p: None,
    )
    overlay.show()
    root.update()
    window = mac_window._ns_window(WINDOW_TITLE)
    assert window is not None
    assert window.isVisible()
    assert not window.hidesOnDeactivate()
    assert window.level() >= AppKit.NSStatusWindowLevel
    assert window.collectionBehavior() & AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
    overlay.hide()
    root.update()
    assert not window.isVisible()
