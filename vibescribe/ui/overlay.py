"""Floating waveform shown while the main window is minimized."""

from __future__ import annotations

import logging
import sys
import tkinter as tk
from collections.abc import Callable

from PIL import Image, ImageDraw

from vibescribe.ui import icons, mac_window, theme
from vibescribe.ui.waveform import Waveform
from vibescribe.ui.widgets import Tooltip

log = logging.getLogger(__name__)

# A press that moves less than this is a click, not a drag.
DRAG_THRESHOLD = 4
# Fallback on Windows: this exact color is see-through, so the corners vanish.
TRANSPARENT_KEY = "#010203"
OPACITY = 0.94
# While idle the pill fades back so it doesn't get in the way.
IDLE_OPACITY = 0.45
# macOS finds the pill's window by its title (never shown: it has no title bar).
WINDOW_TITLE = "VibeScribe pill"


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

    With ``on_toggle_source``, a round button on the left shows the source
    (microphone, speaker or call) and a click on it switches to the next. It's
    drawn into the pill's frames, since the layered window shows only those.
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
        on_toggle_source: Callable[[], None] | None = None,
        source_tooltip: Callable[[], str] | None = None,
        tooltip_font: tuple = ("TkDefaultFont", 9),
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
        self._on_toggle_source = on_toggle_source
        self._source = "mic"
        self._locked = False  # while recording or transcribing
        self._over_button = False
        self._press_on_button = False
        # The source button: a circle at the left end, then a divider.
        self._button: tuple[int, int, int] | None = None  # x, y, diameter
        pad_left = None
        if on_toggle_source is not None:
            d = round(height * 0.7)
            x, gap = round(height * 0.15), round(height * 0.2)
            self._button = (x, (height - d) // 2, d)
            self._divider = x + d + gap
            pad_left = self._divider + max(1, round(height * 0.1))
        self._button_images: dict[tuple[str, str], Image.Image] = {}
        pad_x = max(radius, height // 3)
        bar_room = width - (pad_left if pad_left is not None else pad_x) + pad_x

        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.title(WINDOW_TITLE)
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        background = self._transparent_background()
        self.window.configure(bg=background)

        self.wave = Waveform(
            self.window,
            width,
            height,
            bars=max(9, round(bar_room / height * 4)),
            bg=background,
            pad_x=pad_x,
            pad_left=pad_left,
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
        self.wave.bind("<Enter>", self._on_enter)
        self.wave.bind("<Leave>", lambda _e: self._set_hover(False))
        self._tooltip = None
        if self._button is not None:
            self.wave.decorate = self._draw_button
            self.wave.bind("<Motion>", self._on_motion)
            self._tooltip = Tooltip(self.wave, source_tooltip or "", tooltip_font, bind=False)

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

    def show_call(self, you: float, others: float, elapsed: float) -> None:
        self.wave.show_call(you, others, elapsed)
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

    # --- source button -----------------------------------------------------

    def set_source(self, source: str, locked: bool) -> None:
        """Show ``source`` ("mic", "speaker" or "call") on the button; ``locked`` while busy."""
        if (source, locked) == (self._source, self._locked):
            return
        self._source, self._locked = source, locked
        self.wave.redraw()

    def _in_button(self, x: int, y: int) -> bool:
        if self._button is None:
            return False
        bx, by, d = self._button
        # A little wider than the circle, up to the divider, so it's easy to hit.
        return 0 <= x < self._divider and by - 2 <= y < by + d + 2

    def _set_hover(self, hover: bool) -> None:
        if not hover:
            self._set_over_button(False)
        if hover != self.wave.highlight:
            # Fully visible under the pointer, so the button can be found.
            self.wave.highlight = hover
            self.wave.redraw()
            self._sync_alpha()

    def _on_enter(self, event: tk.Event) -> None:
        self._set_hover(True)
        self._on_motion(event)  # a pointer that arrives and stops sends no <Motion>

    def _on_motion(self, event: tk.Event) -> None:
        if self._press is None:
            self._set_over_button(self._in_button(event.x, event.y))

    def _set_over_button(self, over: bool) -> None:
        if over == self._over_button:
            return
        self._over_button = over
        if self._tooltip is not None and self._button is not None:
            if over:
                bx, _by, d = self._button
                self._tooltip.schedule(bx, d)
            else:
                self._tooltip.hide()
        self.wave.redraw()

    def _draw_button(self, frame: Image.Image) -> None:
        if self._button is None:
            return
        bx, by, d = self._button
        look = "locked" if self._locked else "hover" if self._over_button else "idle"
        key = (self._source, look)
        image = self._button_images.get(key)
        if image is None:
            image = self._button_images[key] = self._render_button(d, self._source, look)
        frame.alpha_composite(image, (bx, by))
        h = frame.height
        line = ImageDraw.Draw(frame)
        line.line(
            [(self._divider, round(h * 0.25)), (self._divider, round(h * 0.75) - 1)],
            fill="#333333",
            width=1,
        )

    @staticmethod
    def _render_button(d: int, source: str, look: str) -> Image.Image:
        s = icons.SUPERSAMPLE
        big = Image.new("RGBA", (d * s, d * s), (0, 0, 0, 0))
        draw = ImageDraw.Draw(big)
        fill = {"idle": "#303030", "hover": "#3a3a3a", "locked": "#2a2a2a"}[look]
        ring = theme.LINK if look == "hover" else None
        draw.ellipse([0, 0, d * s - 1, d * s - 1], fill=ring or fill)
        if ring:
            draw.ellipse([s, s, d * s - 1 - s, d * s - 1 - s], fill=fill)
        out = icons.downsample(big, d, d)
        size = round(d * 0.5)
        color = theme.TEXT_FAINT if look == "locked" else theme.TEXT
        offset = (d - size) // 2
        out.alpha_composite(icons.icon(source, size, color), (offset, offset))
        return out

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
        self._press_on_button = self._in_button(event.x, event.y)
        if self._tooltip is not None:
            self._tooltip.hide()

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
        elif self._press_on_button:
            # A press on the source button that didn't move far enough to drag.
            if not self._locked and self._on_toggle_source is not None:
                self._on_toggle_source()
        else:
            self._on_open()

    # --- visibility --------------------------------------------------------

    def show(self) -> None:
        self._place()
        self.window.deiconify()
        self.window.lift()
        if sys.platform == "darwin":
            self._show_on_macos()

    def _show_on_macos(self) -> None:
        """Make the pill float over other apps, and log where it ended up, so a
        pill that doesn't appear can be told apart from one that wasn't shown."""
        self.window.attributes("-topmost", True)
        self.window.update_idletasks()
        before = mac_window.describe(WINDOW_TITLE)
        floating = mac_window.float_everywhere(WINDOW_TITLE)
        log.info(
            "Pill shown at %s (floating: %s). Before: %s. After: %s",
            self.window.geometry(),
            floating,
            before,
            mac_window.describe(WINDOW_TITLE),
        )

    def hide(self) -> None:
        if self._tooltip is not None:
            self._tooltip.hide()
        self.window.withdraw()

    def destroy(self) -> None:
        self.window.destroy()
