"""Typing a dictation into the focused app chunk by chunk, while it's recorded.

``LiveTyper`` decides what to type and when; the window does the typing. It
holds text back while a modifier key is down (typing "hello" with Ctrl held
would send Ctrl+H, Ctrl+E...), and stops for good if the focused window
changes, so later chunks don't land somewhere else. What it types is always
the start of the transcript as the stream joins it (``joining.Joiner``), so at
the end only the rest is left to type, and the result matches the history
entry.

No Tk or pynput here, so it's tested without a display.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)


def foreground_window() -> object:
    """Something that tells the focused window apart: its handle on Windows, and on
    macOS the frontmost window's app and number, so another window of the same app
    counts as a change.

    None where that can't be found out, which still compares equal to itself.
    """
    try:
        if sys.platform == "win32":
            import ctypes

            return ctypes.windll.user32.GetForegroundWindow()
        if sys.platform == "darwin":
            import Quartz

            options = (
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
            )
            windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
            return frontmost_window(windows or [])
    except Exception:
        log.debug("Couldn't find the focused window", exc_info=True)
    return None


def is_own_window(window: object) -> bool:
    """Whether ``window`` (from ``foreground_window``) is one of this app's own."""
    try:
        if sys.platform == "win32" and window:
            import ctypes

            pid = ctypes.c_ulong()
            ctypes.windll.user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            return pid.value == os.getpid()
        if isinstance(window, tuple):
            return window[0] == os.getpid()
    except Exception:
        log.debug("Couldn't tell whose the focused window is", exc_info=True)
    return False


def frontmost_window(windows: list[dict]) -> tuple[int, int] | None:
    """(app's process id, window number) of the frontmost normal window.

    ``windows`` is macOS's on-screen window list, front to back. Menu bar items,
    the Dock and floating panels are on other layers than 0, so they're skipped.
    """
    for window in windows:
        if window.get("kCGWindowLayer", 0) == 0:
            return window.get("kCGWindowOwnerPID"), window.get("kCGWindowNumber")
    return None


@dataclass(frozen=True)
class Finish:
    """What to do with the whole transcript once it's ready.

    ``action`` is ``"type"`` (type ``text``, the part not typed yet),
    ``"wait"`` (a modifier is down: ask again in a moment; ``text`` is what's
    left, to copy if it stays down) or ``"copy"`` (typing can't finish it:
    copy ``text`` instead, ``reason`` says why). What's copied is the part not
    typed yet, with the space that joins it to what was, so pasting it right
    after gives the transcript; or all of it if it doesn't follow on.
    """

    action: str
    text: str = ""
    reason: str = ""


class LiveTyper:
    def __init__(self, window: object) -> None:
        self.window = window  # the focused window when the recording started
        self.typed = ""  # what has been typed so far
        self._pending = ""  # transcribed, waiting for the modifiers to be released
        self.stopped = False
        self.focus_changed = False
        # Nothing is typed until a chunk has worked, so a recording whose chunks
        # all fail (an error, no transcript) doesn't leave failure notes behind.
        self._any_worked = False

    @property
    def has_pending(self) -> bool:
        return bool(self._pending) and not self.stopped and self._any_worked

    def add(self, piece: str, failed: bool = False) -> None:
        """The next piece of the transcript, in order, as the stream joins it
        (with its leading space or a held full stop).

        ``failed``: the piece is a failed chunk's note, held back until a chunk works.
        """
        if not failed and piece.strip():
            self._any_worked = True
        if piece and not self.stopped:
            self._pending += piece

    def take(self, window: object, modifiers_held: bool) -> str:
        """The text to type now, if any. Call with the focused window and the keyboard state."""
        if self.stopped or not self._pending:
            return ""
        if window != self.window:
            log.info(
                "Live typing stopped: the focused window changed (%s to %s)", self.window, window
            )
            self.stop(focus_changed=True)
            return ""
        if modifiers_held or not self._any_worked:
            return ""
        text, self._pending = self._pending, ""
        self.typed += text
        return text

    def not_typed(self, text: str, focus_changed: bool = False) -> None:
        """The end of what was taken, ``text``, couldn't be typed after all: stop,
        and leave it in what's still to do, so it's copied at the end."""
        if text and self.typed.endswith(text):
            self.typed = self.typed[: -len(text)]
        self.stop(focus_changed)

    def rest(self, transcript: str) -> str:
        """What's still to do of ``transcript``: all of it if it doesn't follow on."""
        if transcript.startswith(self.typed):
            return transcript[len(self.typed) :]
        return transcript

    def stop(self, focus_changed: bool = False) -> None:
        """Type nothing more, such as when the recording is cancelled."""
        self.stopped = True
        self._pending = ""
        self.focus_changed = self.focus_changed or focus_changed

    def finish(self, transcript: str, window: object, modifiers_held: bool) -> Finish:
        """What to do with the whole transcript once it's ready."""
        if not transcript.startswith(self.typed):
            # Can't happen if the chunks came in order, but never type a mismatch.
            log.warning("Live typing: the transcript doesn't start with what was typed")
            self.stop()
            return Finish("copy", transcript, reason="mismatch")
        rest = transcript[len(self.typed) :]
        if self.typed and not rest.strip():
            self.stop()
            return Finish("type", "")  # all of it is typed already
        if self.focus_changed or (window != self.window and not self.stopped):
            if not self.focus_changed:
                log.info("Live typing: the focused window changed (%s to %s)", self.window, window)
            self.stop(focus_changed=True)
            return Finish("copy", rest, reason="focus")
        if self.stopped:
            log.info("Live typing: stopped before the end, so the rest is copied")
            return Finish("copy", rest, reason="stopped")
        if modifiers_held:
            return Finish("wait", rest)
        self.typed = transcript
        self._pending = ""
        self.stopped = True
        return Finish("type", rest)


def words(text: str) -> list[str]:
    """``text`` in pieces to type one by one, each a word and the spaces before it."""
    return re.findall(r"\s*\S+|\s+$", text)
