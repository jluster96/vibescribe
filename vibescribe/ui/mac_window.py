"""macOS window settings that Tk can't make itself, through AppKit.

PyObjC's AppKit is already installed with pynput on macOS. Every function
here does nothing (and returns False or None) elsewhere, or if AppKit or the
window can't be found, so a failure only means the pill floats less well.
"""

from __future__ import annotations

import logging
import sys

log = logging.getLogger(__name__)


def _ns_window(title: str):  # noqa: ANN202 - an NSWindow, or None
    if sys.platform != "darwin":
        return None
    try:
        import AppKit
    except Exception:
        log.warning("AppKit unavailable", exc_info=True)
        return None
    for window in AppKit.NSApplication.sharedApplication().windows():
        if window.title() == title:
            return window
    log.warning("No macOS window titled %r", title)
    return None


def float_everywhere(title: str) -> bool:
    """Keep the window titled ``title`` in front of every app, on every Space.

    Tk's borderless windows hide while another app is in front (which is
    exactly when the pill is needed: while dictating into another app), stay on
    the Space they were opened on, and don't show over full-screen apps. This
    makes the window float at the status-bar level, join all Spaces, show over
    full-screen apps, and stay visible when VibeScribe isn't the active app.
    """
    window = _ns_window(title)
    if window is None:
        return False
    try:
        import AppKit

        window.setHidesOnDeactivate_(False)
        window.setLevel_(AppKit.NSStatusWindowLevel)
        window.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        window.orderFrontRegardless()
        return True
    except Exception:
        log.warning("Could not make the %r window float", title, exc_info=True)
        return False


def describe(title: str) -> str | None:
    """A line for the log: whether the window is on screen, and where."""
    window = _ns_window(title)
    if window is None:
        return None
    try:
        frame = window.frame()
        return (
            f"visible={bool(window.isVisible())} on_active_space={bool(window.isOnActiveSpace())}"
            f" level={window.level()} alpha={window.alphaValue():.2f}"
            f" hides_on_deactivate={bool(window.hidesOnDeactivate())}"
            f" frame=({frame.origin.x:.0f}, {frame.origin.y:.0f},"
            f" {frame.size.width:.0f}x{frame.size.height:.0f})"
            f" class={type(window).__name__}"
        )
    except Exception:
        log.debug("Could not describe the %r window", title, exc_info=True)
        return None
