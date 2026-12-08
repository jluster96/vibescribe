"""Animated waveform: live mic level while recording, a ripple while transcribing.

Silence shows as a row of dots. The newest sound appears in the center and
moves outward to both sides. The owner drives it by calling one of the
``show_*`` methods every frame.

Tk's canvas doesn't anti-alias on Windows, so each frame is drawn with Pillow
at a higher resolution and scaled down, which gives smooth edges.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageTk

from vibescribe import levels
from vibescribe.ui import theme

# Left-to-right gradient while recording, matching the VibeScribe title.
GRADIENT = ((74, 158, 255), (255, 105, 180))
IDLE_COLOR = "#5a5a5a"
SUPERSAMPLE = 3


def _blend(start: tuple[int, int, int], end: tuple[int, int, int], t: float) -> str:
    r, g, b = (round(a + (z - a) * t) for a, z in zip(start, end, strict=True))
    return f"#{r:02x}{g:02x}{b:02x}"


def render(
    width: int,
    height: int,
    xs: list[float],
    halves: list[float],
    bar_width: float,
    colors: list[str],
    background: str | None,
    pill: tuple[str, str] | None = None,
) -> Image.Image:
    """One anti-aliased frame as an RGBA image.

    ``xs`` and ``halves`` are each bar's center and half-height in pixels. With
    ``background`` None the image is transparent outside the ``pill`` (fill,
    outline), if there is one.
    """
    s = SUPERSAMPLE
    w, h = width * s, height * s
    fill = background if background is not None else (0, 0, 0, 0)
    img = Image.new("RGBA", (w, h), fill)
    draw = ImageDraw.Draw(img)
    if pill is not None:
        pill_fill, outline = pill
        draw.rounded_rectangle(
            [0, 0, w - 1, h - 1], radius=h / 2, fill=pill_fill, outline=outline, width=s
        )
    cy, r = h / 2, bar_width * s / 2
    for x, half, color in zip(xs, halves, colors, strict=True):
        # A bar of zero height is a round dot.
        draw.rounded_rectangle(
            [x * s - r, cy - half * s - r, x * s + r, cy + half * s + r], radius=r, fill=color
        )
    # Scale with premultiplied alpha so transparent edges don't pick up a dark fringe.
    return img.convert("RGBa").resize((width, height), Image.BOX).convert("RGBA")


class Waveform(tk.Canvas):
    def __init__(
        self,
        parent: tk.Misc,
        width: int,
        height: int,
        bars: int = 31,
        bg: str = theme.BG,
        timer_font: tuple | None = None,
        timer_width: int = 0,
        pad_x: int = 0,
        idle_color: str = IDLE_COLOR,
        pill: tuple[str, str] | None = None,
        cursor: str = "",
    ) -> None:
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=bg,
            bd=0,
            highlightthickness=0,
            cursor=cursor,
        )
        self._bars = bars | 1  # odd, so one bar sits in the center
        self._history = levels.LevelHistory(levels.bar_count_per_side(self._bars))
        self._width = width
        self._height = height
        self._idle_color = idle_color
        self._pill = pill
        # A pill is drawn on a transparent image; otherwise the image is opaque.
        self._background = None if pill is not None else bg
        self._state: str | None = None
        self._frame: tuple[list[float], list[str]] = ([0.0] * self._bars, [idle_color] * self._bars)
        # Set by the floating window to show frames itself (see overlay.py).
        self.on_render: Callable[[Image.Image], None] | None = None

        # Keep the bars centered even when a timer takes space on the right.
        inset = max(timer_width, pad_x)
        step = (width - 2 * inset) / self._bars
        self._bar_width = max(2.0, step * 0.5)
        self._xs = [inset + step / 2 + i * step for i in range(self._bars)]
        self._max_half = height / 2 - self._bar_width / 2 - max(1, height // 8)

        self._colors = [_blend(*GRADIENT, i / max(1, self._bars - 1)) for i in range(self._bars)]
        self._photo = ImageTk.PhotoImage(Image.new("RGBA", (width, height)))
        self.create_image(0, 0, image=self._photo, anchor="nw")
        self._timer = None
        if timer_width:
            self._timer = self.create_text(
                width - timer_width / 2,
                height / 2,
                text="",
                fill=theme.TEXT_MUTED,
                font=timer_font,
            )
        self.show_idle()
        # Frames aren't drawn while hidden, so catch up when shown.
        self.bind("<Map>", lambda _e: self.redraw(), add="+")

    def _draw(self, heights: list[float], colors: list[str] | str) -> None:
        if isinstance(colors, str):
            colors = [colors] * self._bars
        self._frame = (heights, colors)
        self.redraw()

    def redraw(self) -> None:
        """Draw the current frame. Skipped while nothing is showing it."""
        if not self.winfo_viewable():
            return
        heights, colors = self._frame
        halves = [h * self._max_half for h in heights]
        image = render(
            self._width,
            self._height,
            self._xs,
            halves,
            self._bar_width,
            colors,
            self._background,
            self._pill,
        )
        if self.on_render is not None:
            self.on_render(image)
        else:
            self._photo.paste(image)

    def _set_timer(self, text: str) -> None:
        if self._timer is not None:
            self.itemconfigure(self._timer, text=text)

    def show_idle(self) -> None:
        if self._state == "idle":
            return
        self._state = "idle"
        self._history.clear()
        self._draw([0.0] * self._bars, self._idle_color)
        self._set_timer("")

    def show_recording(self, level: float, elapsed: float) -> None:
        if self._state != "recording":
            self._state = "recording"
            self._history.clear()
        self._history.push(level)
        self._draw(levels.recording_heights(self._history.values(), self._bars), self._colors)
        self._set_timer(levels.format_elapsed(elapsed))

    def show_processing(self, t: float) -> None:
        self._state = "processing"
        self._draw(levels.processing_heights(t, self._bars), theme.PROCESSING)
        self._set_timer("")
