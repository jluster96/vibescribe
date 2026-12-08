"""Animated waveform: live mic level while recording, an amber sweep while transcribing.

Silence shows as a row of grey dots. While recording, the newest sound appears
in the center and moves outward to both sides, in the blue-purple-pink
gradient. While transcribing, low amber bars have a highlight sweeping across
them. The owner drives it by calling one of the ``show_*`` methods every frame.

Tk's canvas doesn't anti-alias on Windows, so each frame is drawn with Pillow
at a higher resolution and scaled down, which gives smooth edges.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageTk

from vibescribe import levels
from vibescribe.ui import icons, theme

SUPERSAMPLE = 3
TIMER_IDLE = "#6e6e6e"
TIMER_ACTIVE = "#bdbdbd"


def render(
    width: int,
    height: int,
    xs: list[float],
    halves: list[float],
    bar_width: float,
    colors: list[str],
    background: str | None,
    pill: tuple[str, str] | None = None,
    radius: float | None = None,
    opacity: float = 1.0,
) -> Image.Image:
    """One anti-aliased frame as an RGBA image.

    ``xs`` and ``halves`` are each bar's center and half-height in pixels. With
    ``background`` None the image is transparent outside the ``pill`` (fill,
    outline), if there is one, whose corners have ``radius`` (default: fully
    round ends). ``opacity`` scales the whole image's alpha.
    """
    s = SUPERSAMPLE
    w, h = width * s, height * s
    img = Image.new("RGBA", (w, h), background if background is not None else (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if pill is not None:
        _draw_pill(draw, w, h, pill, radius)
    cy, r = h / 2, bar_width * s / 2
    for x, half, color in zip(xs, halves, colors, strict=True):
        # A bar of zero height is a round dot.
        draw.rounded_rectangle(
            [x * s - r, cy - half * s - r, x * s + r, cy + half * s + r], radius=r, fill=color
        )
    out = icons.downsample(img, width, height) if s != 1 else img
    return _fade(out, opacity)


def render_message(
    width: int,
    height: int,
    text: str,
    font_size: int,
    pill: tuple[str, str],
    radius: float | None = None,
    icon: Image.Image | None = None,
) -> Image.Image:
    """The pill with an icon and a short message, such as "✓ Inserted"."""
    s = SUPERSAMPLE
    img = Image.new("RGBA", (width * s, height * s), (0, 0, 0, 0))
    _draw_pill(ImageDraw.Draw(img), width * s, height * s, pill, radius)
    out = icons.downsample(img, width, height)
    font = icons.load_font(font_size)
    left, top, right, bottom = font.getbbox(text)
    gap = round(font_size * 0.5) if icon is not None else 0
    icon_w = icon.width if icon is not None else 0
    x = (width - (icon_w + gap + right - left)) / 2
    if icon is not None:
        out.alpha_composite(icon, (round(x), (height - icon.height) // 2))
    draw = ImageDraw.Draw(out)
    draw.text(
        (x + icon_w + gap - left, (height - (bottom - top)) / 2 - top),
        text,
        font=font,
        fill=theme.TEXT,
    )
    return out


def _draw_pill(
    draw: ImageDraw.ImageDraw, w: int, h: int, pill: tuple[str, str], radius: float | None
) -> None:
    fill, outline = pill
    r = h / 2 if radius is None else radius * SUPERSAMPLE
    draw.rounded_rectangle(
        [0, 0, w - 1, h - 1], radius=r, fill=fill, outline=outline, width=SUPERSAMPLE
    )


def _fade(img: Image.Image, opacity: float) -> Image.Image:
    if opacity >= 1.0:
        return img
    alpha = img.getchannel("A").point(lambda a: round(a * opacity))
    img.putalpha(alpha)
    return img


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
        pad_left: int | None = None,
        idle_color: str = theme.IDLE,
        pill: tuple[str, str] | None = None,
        radius: float | None = None,
        idle_opacity: float = 1.0,
        message_font_size: int = 13,
        stretch: bool = False,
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
        self._others = levels.LevelHistory(levels.bar_count_per_side(self._bars))
        self._height = height
        self._idle_color = idle_color
        self._pill = pill
        self._radius = radius
        self._idle_opacity = idle_opacity
        self._message_font_size = message_font_size
        self._timer_width = timer_width
        self._pad_x = pad_x
        self._pad_left = pad_x if pad_left is None else pad_left  # room for a button
        # Bars are blended toward this color to dim them.
        self._under = pill[0] if pill is not None else bg
        # A pill is drawn on a transparent image; otherwise the image is opaque.
        self._background = None if pill is not None else bg
        self._state: str | None = None
        self._message = ""
        self._frame: tuple[list[float], list[str]] = ([0.0] * self._bars, [idle_color] * self._bars)
        self._colors = [theme.gradient_at(i / max(1, self._bars - 1)) for i in range(self._bars)]
        center = self._bars // 2
        self._call_colors = (
            [theme.CALL_YOU] * center
            + [theme.gradient_at(0.5)]
            + [theme.CALL_OTHERS] * (self._bars - center - 1)
        )
        # Set by the floating window to show frames itself (see overlay.py).
        self.on_render: Callable[[Image.Image], None] | None = None
        # Draws more onto each frame, such as the floating window's source button.
        self.decorate: Callable[[Image.Image], None] | None = None
        # Shown at full opacity even while idle, as while the pointer is over it.
        self.highlight = False

        self._photo: ImageTk.PhotoImage | None = None
        self._image = self.create_image(0, 0, anchor="nw")
        self._timer = None
        if timer_width:
            self._timer = self.create_text(
                width, height / 2, text="0:00", fill=TIMER_IDLE, font=timer_font, anchor="e"
            )
        self._resize(width)
        self.show_idle()
        # Frames aren't drawn while hidden, so catch up when shown.
        self.bind("<Map>", lambda _e: self.redraw(), add="+")
        if stretch:
            self.bind("<Configure>", self._on_configure, add="+")

    @property
    def state(self) -> str | None:
        return self._state

    @property
    def opacity(self) -> float:
        if self._state == "idle" and not self.highlight:
            return self._idle_opacity
        return 1.0

    def _resize(self, width: int) -> None:
        self._width = width
        # The timer has a fixed slot on the right, so the bars don't move when it changes.
        left = self._pad_left
        right = width - self._pad_x - self._timer_width
        step = max(1.0, (right - left) / self._bars)
        self._bar_width = max(2.0, min(step * 0.45, self._height / 8))
        self._xs = [left + step / 2 + i * step for i in range(self._bars)]
        self._max_half = self._height / 2 - self._bar_width / 2 - max(1, self._height // 10)
        self._photo = ImageTk.PhotoImage(Image.new("RGBA", (width, self._height)))
        self.itemconfigure(self._image, image=self._photo)
        if self._timer is not None:
            self.coords(self._timer, width, self._height / 2)

    def _on_configure(self, event: tk.Event) -> None:
        if event.width != self._width and event.width > 20:
            self._resize(event.width)
            self.redraw()

    def _draw(self, heights: list[float], colors: list[str] | str) -> None:
        if isinstance(colors, str):
            colors = [colors] * self._bars
        self._frame = (heights, colors)
        self.redraw()

    def redraw(self) -> None:
        """Draw the current frame. Skipped while nothing is showing it."""
        if not self.winfo_viewable():
            return
        if self._state == "message" and self._pill is not None:
            size = round(self._height * 0.42)
            image = render_message(
                self._width,
                self._height,
                self._message,
                self._message_font_size,
                self._pill,
                self._radius,
                icons.icon("check", size, theme.LINK),
            )
        else:
            heights, colors = self._frame
            image = render(
                self._width,
                self._height,
                self._xs,
                [h * self._max_half for h in heights],
                self._bar_width,
                colors,
                self._background,
                self._pill,
                self._radius,
            )
        if self.decorate is not None:
            self.decorate(image)
        image = _fade(image, self.opacity)
        if self.on_render is not None:
            self.on_render(image)
        elif self._photo is not None:
            self._photo.paste(image)

    def _set_timer(self, text: str | None, color: str) -> None:
        if self._timer is not None:
            if text is not None:
                self.itemconfigure(self._timer, text=text)
            self.itemconfigure(self._timer, fill=color)

    def show_idle(self) -> None:
        if self._state == "idle":
            return
        self._state = "idle"
        self._history.clear()
        self._draw([0.0] * self._bars, self._idle_color)
        self._set_timer("0:00", TIMER_IDLE)

    def show_recording(self, level: float, elapsed: float) -> None:
        if self._state != "recording":
            self._state = "recording"
            self._history.clear()
        self._history.push(level)
        self._draw(levels.recording_heights(self._history.values(), self._bars), self._colors)
        self._set_timer(levels.format_elapsed(elapsed), TIMER_ACTIVE)

    def show_call(self, you: float, others: float, elapsed: float) -> None:
        """Both sides of a call: you on the left in blue, the others on the right in pink."""
        if self._state != "call":
            self._state = "call"
            self._history.clear()
            self._others.clear()
        self._history.push(you)
        self._others.push(others)
        heights = levels.call_heights(self._history.values(), self._others.values(), self._bars)
        self._draw(heights, self._call_colors)
        self._set_timer(levels.format_elapsed(elapsed), TIMER_ACTIVE)

    def show_processing(self, t: float) -> None:
        self._state = "processing"
        heights, brightness = levels.processing_frame(t, self._bars)
        colors = [theme.mix(self._under, theme.TRANSCRIBING, b) for b in brightness]
        self._draw(heights, colors)
        self._set_timer(None, TIMER_ACTIVE)  # keeps the recording's length

    def show_message(self, text: str) -> None:
        """A check mark and ``text`` in place of the bars. Only for a pill."""
        if self._state == "message" and self._message == text:
            return
        self._state = "message"
        self._message = text
        self.redraw()
