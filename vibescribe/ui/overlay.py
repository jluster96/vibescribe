"""Floating waveform shown while the main window is minimized."""

from __future__ import annotations

import logging
import sys
import tkinter as tk
from collections.abc import Callable

from vibescribe.ui import theme
from vibescribe.ui.waveform import Waveform

log = logging.getLogger(__name__)

# A press that moves less than this is a click, not a drag.
DRAG_THRESHOLD = 4
# Fallback on Windows: this exact color is see-through, so the corners vanish.
TRANSPARENT_KEY = "#010203"
OPACITY = 0.94
# While idle the pill fades back so it doesn't get in the way.
IDLE_OPACITY = 0.45


def _on_a_monitor(root: tk.Misc, x: int, y: int) -> bool:
    """Whether a point is on some connected display."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            monitor_from_point = ctypes.windll.user32.MonitorFromPoint
            monitor_from_point.argtypes = [wintypes.POINT, wintypes.DWORD]
            monitor_from_point.restype = wintypes.HMONITOR
            return bool(monitor_from_point(wintypes.POINT(x, y), 0))  # MONITOR_DEFAULTTONULL
        except Exception:
            log.debug("MonitorFromPoint failed", exc_info=True)
    return 0 <= x < root.winfo_screenwidth() and 0 <= y < root.winfo_screenheight()


class WaveOverlay:
    """Always-on-top pill with the live waveform.

    Faded grey dots when idle, gradient bars while recording, amber bars with
    a sweeping highlight while transcribing, and "Inserted" for a moment after
    the text is pasted: the same colors as the main window. Drag it anywhere;
    click to restore the main window; right-click for a menu.
    """

    def __init__(
        self,
        root: tk.Tk,
        width: int,
        height: int,
        radius: int,
        font_size: int,
        position: tuple[int, int] | None,
        on_open: Callable[[], None],
        on_exit: Callable[[], None],
        on_moved: Callable[[tuple[int, int] | None], None],
    ) -> None:
        self._root = root
        self._width = width
        self._height = height
        self._position = position
        self._on_open = on_open
        self._on_moved = on_moved
        self._press: tuple[int, int, int, int] | None = None
        self._dragging = False
        self._alpha: float | None = None

        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        background = self._transparent_background()
        self.window.configure(bg=background)

        self.wave = Waveform(
            self.window,
            width,
            height,
            bars=max(9, round(width / height * 4)),
            bg=background,
            pad_x=max(radius, height // 3),
            idle_color="#8a8a8a",
            pill=(theme.CARD, "#3a3a3a"),
            radius=radius,
            idle_opacity=IDLE_OPACITY,
            message_font_size=font_size,
            cursor="hand2",
        )
        self.wave.pack()
        self._layered = None
        if sys.platform == "win32":
            self._use_layered_window()

        self.wave.bind("<ButtonPress-1>", self._on_press)
        self.wave.bind("<B1-Motion>", self._on_drag)
        self.wave.bind("<ButtonRelease-1>", self._on_release)

        menu = tk.Menu(self.window, tearoff=0)
        menu.add_command(label="Open VibeScribe", command=on_open)
        menu.add_command(label="Reset position", command=self.reset_position)
        menu.add_separator()
        menu.add_command(label="Exit", command=on_exit)
        # Tk on macOS reports the right button as Button-2.
        right_click = "<Button-2>" if sys.platform == "darwin" else "<Button-3>"
        self.wave.bind(right_click, lambda e: menu.tk_popup(e.x_root, e.y_root))

    # --- transparency --------------------------------------------------------

    def _transparent_background(self) -> str:
        """Background color that shows through around the pill, where supported."""
        if sys.platform == "darwin":
            try:
                self.window.attributes("-transparent", True)
                self.window.attributes("-alpha", OPACITY)
                return "systemTransparent"
            except tk.TclError:
                log.debug("Transparent window unavailable", exc_info=True)
        return theme.BG

    def _use_layered_window(self) -> None:
        """Windows: show frames with per-pixel alpha so the pill's edges are smooth."""
        try:
            from vibescribe.ui.layered import LayeredWindow

            self.window.update_idletasks()
            hwnd = int(self.window.wm_frame(), 16)
            self._layered = LayeredWindow(hwnd, opacity=OPACITY)
        except Exception:
            log.warning("Smooth floating window unavailable", exc_info=True)
            self._use_color_key()
            return
        self.wave.on_render = self._show_layered_frame

    def _show_layered_frame(self, image) -> None:  # noqa: ANN001
        if self._layered is not None and not self._layered.show(image):
            log.warning("UpdateLayeredWindow failed; using a transparent color instead")
            self._layered = None
            self.wave.on_render = None
            self._use_color_key()
            self.wave.redraw()

    def _use_color_key(self) -> None:
        """Windows fallback: corners see-through, but edges not anti-aliased."""
        try:
            self.window.attributes("-transparentcolor", TRANSPARENT_KEY)
            self.window.attributes("-alpha", OPACITY)
            self.window.configure(bg=TRANSPARENT_KEY)
            self.wave.configure(bg=TRANSPARENT_KEY)
        except tk.TclError:
            pass

    # --- state ---------------------------------------------------------------

    def show_idle(self) -> None:
        self.wave.show_idle()
        self._sync_alpha()

    def show_recording(self, level: float, elapsed: float) -> None:
        self.wave.show_recording(level, elapsed)
        self._sync_alpha()

    def show_processing(self, t: float) -> None:
        self.wave.show_processing(t)
        self._sync_alpha()

    def show_inserted(self) -> None:
        self.wave.show_message("Inserted")
        self._sync_alpha()

    def _sync_alpha(self) -> None:
        """Without a layered window the frame's own alpha is ignored; fade the window instead."""
        if self._layered is not None:
            return
        alpha = OPACITY * self.wave.opacity
        if alpha != self._alpha:
            self._alpha = alpha
            try:
                self.window.attributes("-alpha", alpha)
            except tk.TclError:
                pass

    # --- position ----------------------------------------------------------

    def _default_position(self) -> tuple[int, int]:
        x = (self._root.winfo_screenwidth() - self._width) // 2
        # High enough to clear the taskbar / Dock.
        y = self._root.winfo_screenheight() - self._height - int(self._height * 1.6)
        return x, y

    def _place(self) -> None:
        x, y = self._position or self._default_position()
        if self._position is not None and not _on_a_monitor(
            self._root, x + self._width // 2, y + self._height // 2
        ):
            # Saved on a display that's no longer connected.
            x, y = self._default_position()
        self.window.geometry(f"{self._width}x{self._height}+{x}+{y}")

    def reset_position(self) -> None:
        self._position = None
        self._place()
        self._on_moved(None)

    # --- dragging ----------------------------------------------------------

    def _on_press(self, event: tk.Event) -> None:
        self._press = (event.x_root, event.y_root, self.window.winfo_x(), self.window.winfo_y())
        self._dragging = False

    def _on_drag(self, event: tk.Event) -> None:
        if self._press is None:
            return
        px, py, wx, wy = self._press
        dx, dy = event.x_root - px, event.y_root - py
        if not self._dragging and max(abs(dx), abs(dy)) < DRAG_THRESHOLD:
            return
        self._dragging = True
        self.window.geometry(f"+{wx + dx}+{wy + dy}")

    def _on_release(self, _event: tk.Event) -> None:
        if self._press is None:
            return
        self._press = None
        if self._dragging:
            self._dragging = False
            self._position = (self.window.winfo_x(), self.window.winfo_y())
            self._on_moved(self._position)
        else:
            self._on_open()

    # --- visibility --------------------------------------------------------

    def show(self) -> None:
        self._place()
        self.window.deiconify()
        self.window.lift()

    def hide(self) -> None:
        self.window.withdraw()

    def destroy(self) -> None:
        self.window.destroy()
