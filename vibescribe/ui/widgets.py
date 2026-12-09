"""Custom widgets: rounded, anti-aliased, and keyboard focusable.

Plain Tk widgets are square and its canvas draws jagged curves on Windows, so
these widgets draw themselves as Pillow images (see icons.py) on a canvas.
Every clickable widget here can be reached with Tab and pressed with Space or
Enter, and shows a focus ring while focused.
"""

from __future__ import annotations

import math
import tkinter as tk
from collections.abc import Callable
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageFilter, ImageTk

from vibescribe.paths import asset
from vibescribe.ui import icons, theme

TOOLTIP_DELAY_MS = 600
FIELD = "#232323"
FIELD_BORDER = "#383838"


def _bind_activate(widget: tk.Misc, invoke: Callable[[], None]) -> None:
    widget.bind("<space>", lambda _e: invoke())
    widget.bind("<Return>", lambda _e: invoke())


class Tooltip:
    """A small label shown after hovering over ``widget`` for a moment.

    ``text`` may be a function, called when the tip is shown, for text that
    changes (such as the device a source will use). With ``bind`` False the
    owner calls ``schedule`` and ``hide`` itself, for a tip on part of a widget.
    """

    def __init__(
        self,
        widget: tk.Misc,
        text: str | Callable[[], str],
        font: tuple,
        bind: bool = True,
    ) -> None:
        self._widget = widget
        self.text = text
        self._font = font
        self._job: str | None = None
        self._tip: tk.Toplevel | None = None
        self._anchor: tuple[int, int] | None = None
        if bind:
            widget.bind("<Enter>", lambda _e: self.schedule(), add="+")
            widget.bind("<Leave>", self.hide, add="+")
            widget.bind("<ButtonPress>", self.hide, add="+")

    def schedule(self, x: int | None = None, width: int | None = None) -> None:
        """Show after a moment, centered under ``x``..``x + width`` of the widget (default: all)."""
        self.hide()
        self._anchor = (x, width) if x is not None and width is not None else None
        self._job = self._widget.after(TOOLTIP_DELAY_MS, self._show)

    def _show(self) -> None:
        self._job = None
        text = self.text() if callable(self.text) else self.text
        if not text or not self._widget.winfo_viewable():
            return
        tip = tk.Toplevel(self._widget)
        tip.overrideredirect(True)
        tip.attributes("-topmost", True)
        tk.Label(
            tip,
            text=text,
            bg="#f0f0f0",
            fg=theme.BG,
            font=self._font,
            padx=8,
            pady=3,
            justify="left",
        ).pack()
        tip.update_idletasks()
        left, width = self._anchor or (0, self._widget.winfo_width())
        x = self._widget.winfo_rootx() + left + (width - tip.winfo_width()) // 2
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 6
        if y + tip.winfo_height() > self._widget.winfo_screenheight():
            # No room below, as for the pill near the bottom of the screen.
            y = self._widget.winfo_rooty() - tip.winfo_height() - 6
        x = max(0, min(x, self._widget.winfo_screenwidth() - tip.winfo_width()))
        tip.geometry(f"+{x}+{y}")
        self._tip = tip

    def hide(self, _event: tk.Event | None = None) -> None:
        if self._job is not None:
            self._widget.after_cancel(self._job)
            self._job = None
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


class _CanvasControl(tk.Canvas):
    """A canvas that tracks hover, press and focus, and redraws when they change."""

    def __init__(self, parent: tk.Misc, width: int, height: int, bg: str, **kw) -> None:
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=bg,
            bd=0,
            highlightthickness=0,
            takefocus=1,
            cursor="hand2",
            **kw,
        )
        self.hover = False
        self.pressed = False
        self.focused = False
        self.enabled = True
        self.bind("<Enter>", lambda _e: self._set(hover=True))
        self.bind("<Leave>", lambda _e: self._set(hover=False, pressed=False))
        self.bind("<ButtonPress-1>", lambda _e: self._on_press())
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<FocusIn>", lambda _e: self._set(focused=True))
        self.bind("<FocusOut>", lambda _e: self._set(focused=False))
        _bind_activate(self, self.invoke)

    def _set(self, **changes: bool) -> None:
        for name, value in changes.items():
            setattr(self, name, value)
        self.redraw()

    def _on_press(self) -> None:
        if self.enabled:
            self.focus_set()
            self._set(pressed=True)

    def _on_release(self, event: tk.Event) -> None:
        was_pressed = self.pressed
        self._set(pressed=False)
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        if was_pressed and inside:
            self.invoke()

    def set_enabled(self, enabled: bool) -> None:
        if enabled == self.enabled:
            return
        self.enabled = enabled
        self.configure(takefocus=1 if enabled else 0, cursor="hand2" if enabled else "")
        self.redraw()

    def invoke(self) -> None:
        raise NotImplementedError

    def redraw(self) -> None:
        raise NotImplementedError


class IconButton(_CanvasControl):
    """A square button showing an icon.

    ``outline`` buttons have a visible background and border when enabled, and
    are dimmed with no hover effect when disabled. ``ghost`` buttons only show
    a background on hover.
    """

    def __init__(
        self,
        parent: tk.Misc,
        icon: str,
        size: int,
        command: Callable[[], None],
        bg: str,
        variant: str = "outline",
        icon_size: int | None = None,
        tooltip: str = "",
        tooltip_font: tuple = ("TkDefaultFont", 9),
        radius: int = 10,
    ) -> None:
        super().__init__(parent, size, size, bg)
        self._icon = icon
        self._size = size
        self._icon_size = icon_size or round(size * 0.42)
        self._command = command
        self._variant = variant
        self._radius = radius
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._item = self.create_image(0, 0, anchor="nw")
        self.tooltip = Tooltip(self, tooltip, tooltip_font) if tooltip else None
        self.redraw()

    def set_icon(self, icon: str, tooltip: str | None = None) -> None:
        self._icon = icon
        if tooltip is not None and self.tooltip is not None:
            self.tooltip.text = tooltip
        self.redraw()

    def invoke(self) -> None:
        if self.enabled:
            self._command()

    def _colors(self) -> tuple[str | None, str | None, str]:
        """Fill, border and icon color for the current state."""
        if not self.enabled:
            if self._variant == "outline":
                return None, theme.PANEL_BORDER, theme.TEXT_DISABLED
            return None, None, theme.TEXT_DISABLED
        if self._variant == "outline":
            fill = (
                "#3a3a3a" if self.pressed else theme.SURFACE_HOVER if self.hover else theme.SURFACE
            )
            border = theme.ACCENT if self.focused else "#4a4a4a" if self.hover else theme.BORDER
            return fill, border, "#e6e6e6" if self.hover else "#dcdcdc"
        fill = "#3a3a3a" if self.pressed else theme.SURFACE_HOVER if self.hover else None
        border = theme.ACCENT if self.focused else None
        return fill, border, theme.TEXT if self.hover else "#bdbdbd"

    def redraw(self) -> None:
        fill, border, color = self._colors()
        key = (self._icon, fill, border, color)
        photo = self._cache.get(key)
        if photo is None:
            s = self._size
            img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
            if fill or border:
                img = icons.rounded_rect(s, s, self._radius, fill or self["bg"], border)
            glyph = icons.icon(self._icon, self._icon_size, color)
            offset = (s - self._icon_size) // 2
            img.alpha_composite(glyph, (offset, offset))
            photo = self._cache[key] = ImageTk.PhotoImage(img)
        self.itemconfigure(self._item, image=photo)


class MicButton(_CanvasControl):
    """The round Record button.

    Idle: blue with the source's icon (a microphone or a speaker). Recording:
    a red stop button with a pulsing ring. Transcribing: disabled, grey, with
    an amber spinner. Call ``tick`` every animation frame while recording or
    transcribing.
    """

    def __init__(self, parent: tk.Misc, diameter: int, command: Callable[[], None], bg: str):
        self._d = diameter
        self._ring = max(4, round(diameter / 8))  # room for the pulse and the focus ring
        size = diameter + 2 * self._ring
        super().__init__(parent, size, size, bg)
        self._size = size
        self._command = command
        self._state = "idle"
        self._glyph = "mic"
        self._t = 0.0
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._photo: ImageTk.PhotoImage | None = None
        self._item = self.create_image(0, 0, anchor="nw")
        self.redraw()

    @property
    def state(self) -> str:
        return self._state

    def set_glyph(self, glyph: str) -> None:
        """The icon shown while idle: "mic" or "speaker"."""
        if glyph != self._glyph:
            self._glyph = glyph
            self.redraw()

    def set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        self.set_enabled(state != "processing")
        self.redraw()

    def tick(self, t: float) -> None:
        self._t = t
        if self._state != "idle":
            self.redraw()

    def invoke(self) -> None:
        if self.enabled:
            self._command()

    def _render(self) -> Image.Image:
        s = icons.SUPERSAMPLE
        size, d, c = self._size * s, self._d * s, self._size * s / 2
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        r = d / 2

        def disc(radius: float, fill: str | tuple) -> None:
            draw.ellipse([c - radius, c - radius, c + radius, c + radius], fill=fill)

        if self._state == "recording":
            pulse = 0.5 + 0.5 * math.sin(self._t * 5.0)
            ring = (0.4 + 0.6 * pulse) * self._ring * s
            red = theme.hex_rgb(theme.STOP)
            disc(r + ring, (*red, 60))
            disc(r, theme.STOP)
            glyph, glyph_size = "stop", round(self._d * 0.34)
            glyph_color = "#ffffff"
        elif self._state == "processing":
            disc(r, "#2e2e2e")
            spin = r * 0.5
            width = max(2, round(self._d / 20)) * s
            box = [c - spin, c - spin, c + spin, c + spin]
            draw.ellipse(box, outline="#444444", width=width)
            start = (self._t * 360) % 360
            draw.arc(box, start, start + 100, fill=theme.TRANSCRIBING, width=width)
            glyph = None
        else:
            glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            ImageDraw.Draw(glow).ellipse(
                [c - r, c - r + 3 * s, c + r, c + r + 3 * s],
                fill=(*theme.hex_rgb(theme.ACCENT), 90),
            )
            img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(5 * s)))
            draw = ImageDraw.Draw(img)
            fill = (
                theme.ACCENT_PRESSED
                if self.pressed
                else theme.ACCENT_HOVER
                if self.hover
                else theme.ACCENT
            )
            disc(r, fill)
            glyph, glyph_size = self._glyph, round(self._d * 0.4)
            glyph_color = "#ffffff"
        if self.focused and self.enabled:
            ring_r = r + 2.5 * s
            draw.ellipse(
                [c - ring_r, c - ring_r, c + ring_r, c + ring_r],
                outline=theme.TEXT_STRONG,
                width=round(1.5 * s),
            )
        out = icons.downsample(img, self._size, self._size)
        if glyph is not None:
            g = icons.icon(glyph, glyph_size, glyph_color)
            offset = (self._size - glyph_size) // 2
            out.alpha_composite(g, (offset, offset))
        return out

    def redraw(self) -> None:
        animated = self._state != "idle"
        key = (self._state, self._glyph, self.hover, self.pressed, self.focused)
        if not animated and key in self._cache:
            photo = self._cache[key]
        else:
            photo = ImageTk.PhotoImage(self._render())
            if not animated:
                self._cache[key] = photo
        self._photo = photo
        self.itemconfigure(self._item, image=photo)


class RoundedPanel(tk.Frame):
    """A rounded box holding a frame, ``inner``, for child widgets.

    The rounded background is an image behind ``inner``; ``padx`` and ``pady``
    keep the children clear of its corners. Sizes itself like any frame.
    """

    def __init__(
        self,
        parent: tk.Misc,
        bg: str,
        fill: str,
        outline: str | None = None,
        radius: int = 10,
        padx: int = 0,
        pady: int = 0,
    ) -> None:
        super().__init__(parent, bg=bg)
        self._fill = fill
        self._outline = outline
        self._radius = radius
        self._size = (0, 0)
        self._photo: ImageTk.PhotoImage | None = None
        self._background = tk.Label(self, bg=bg, bd=0, highlightthickness=0)
        self._background.place(x=0, y=0, relwidth=1, relheight=1)
        self.inner = tk.Frame(self, bg=fill)
        self.inner.pack(fill="both", expand=True, padx=padx, pady=pady)
        self.bind("<Configure>", self._on_resize, add="+")

    def _on_resize(self, event: tk.Event) -> None:
        if (event.width, event.height) != self._size:
            self._size = (event.width, event.height)
            self._paint()

    def set_outline(self, outline: str | None) -> None:
        if outline != self._outline:
            self._outline = outline
            self._paint()

    def _paint(self) -> None:
        width, height = self._size
        if width < 2 or height < 2:
            return
        img = icons.rounded_rect(width, height, self._radius, self._fill, self._outline)
        self._photo = ImageTk.PhotoImage(img)
        self._background.configure(image=self._photo)


class Pill(tk.Canvas):
    """Text on a rounded background: the count badge and the keycap."""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        font: tuple,
        bg: str,
        fill: str,
        fg: str,
        outline: str | None = None,
        padx: int = 8,
        pady: int = 1,
        radius: int | None = None,
        bottom_edge: int = 0,
    ) -> None:
        super().__init__(parent, bg=bg, bd=0, highlightthickness=0)
        self._font = tkfont.Font(font=font)
        self._fill, self._fg, self._outline = fill, fg, outline
        self._padx, self._pady = padx, pady
        self._radius = radius
        self._bottom = bottom_edge  # a thicker bottom border, like a key
        self._photo: ImageTk.PhotoImage | None = None
        self._bg_item = self.create_image(0, 0, anchor="nw")
        self._text = self.create_text(0, 0, text="", fill=fg, font=self._font, anchor="center")
        self.set_text(text)

    def set_text(self, text: str) -> None:
        width = self._font.measure(text) + 2 * self._padx
        height = self._font.metrics("linespace") + 2 * self._pady + self._bottom
        radius = self._radius if self._radius is not None else height / 2
        if self._outline and self._bottom:
            img = icons.rounded_rect(width, height, radius, self._outline)
            face = icons.rounded_rect(width - 2, height - 1 - self._bottom, radius - 1, self._fill)
            img.alpha_composite(face, (1, 1))
        else:
            img = icons.rounded_rect(width, height, radius, self._fill, self._outline)
        self._photo = ImageTk.PhotoImage(img)
        self.itemconfigure(self._bg_item, image=self._photo)
        self.itemconfigure(self._text, text=text)
        self.coords(self._text, width / 2, (height - self._bottom) / 2)
        self.configure(width=width, height=height)


class TextButton(tk.Label):
    """A button that looks like text, such as Clear all."""

    def __init__(
        self, parent: tk.Misc, text: str, command: Callable[[], None], font: tuple, bg: str
    ) -> None:
        super().__init__(
            parent,
            text=text,
            font=font,
            bg=bg,
            fg=theme.TEXT_MUTED,
            cursor="hand2",
            takefocus=1,
            padx=4,
            pady=2,
            highlightthickness=1,
            highlightbackground=bg,
            highlightcolor=theme.ACCENT,
        )
        self._command = command
        self.bind("<Enter>", lambda _e: self.configure(fg=theme.TEXT_STRONG))
        self.bind("<Leave>", lambda _e: self.configure(fg=theme.TEXT_MUTED))
        self.bind("<Button-1>", lambda _e: command())
        _bind_activate(self, command)


class PillButton(_CanvasControl):
    """A small neutral button with a text label and a border, such as Cancel."""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        command: Callable[[], None],
        font: tuple,
        bg: str,
        padx: int = 12,
        pady: int = 3,
        radius: int = 10,
    ) -> None:
        self._font = tkfont.Font(font=font)
        width = self._font.measure(text) + 2 * padx
        height = self._font.metrics("linespace") + 2 * pady
        super().__init__(parent, width, height, bg)
        self._box_w, self._box_h, self._radius = width, height, radius
        self._command = command
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._bg_item = self.create_image(0, 0, anchor="nw")
        self._label = self.create_text(width / 2, height / 2, text=text, font=self._font)
        self.redraw()

    def invoke(self) -> None:
        if self.enabled:
            self._command()

    def redraw(self) -> None:
        fill = "#3a3a3a" if self.pressed else theme.SURFACE_HOVER if self.hover else self["bg"]
        border = theme.ACCENT if self.focused else "#555555" if self.hover else "#444444"
        key = (fill, border)
        if key not in self._cache:
            img = icons.rounded_rect(self._box_w, self._box_h, self._radius, fill, border)
            self._cache[key] = ImageTk.PhotoImage(img)
        self.itemconfigure(self._bg_item, image=self._cache[key])
        self.itemconfigure(self._label, fill=theme.TEXT_STRONG if self.hover else "#c8c8c8")


class SegmentedControl(_CanvasControl):
    """A row of options with one selected, such as Mic | Speaker.

    ``options`` are ``(value, icon, label)``. Clicking an option calls
    ``command(value)``; the owner then shows it with ``set_value``, so a
    refused change leaves the control as it was. Space or Enter picks the next
    option, Left and Right move along. ``tooltip(value)`` gives an option's
    tooltip when it's shown, so it can name a device that changes.
    """

    def __init__(
        self,
        parent: tk.Misc,
        options: list[tuple[str, str, str]],
        value: str,
        command: Callable[[str], None],
        px: Callable[[float], int],
        bg: str,
        font_size: int,
        tooltip: Callable[[str], str] | None = None,
        tooltip_font: tuple = ("TkDefaultFont", 9),
    ) -> None:
        # Not self._options: Tk widgets use that name for a method.
        self._choices = options
        self._value = value
        self._command = command
        self._border, self._pad, self._gap = 1, px(3), px(2)
        self._seg_h, self._seg_pad, self._icon_size = px(28), px(12), px(16)
        self._icon_gap, self._radius = px(6), px(theme.RADIUS)
        self._font = icons.load_font(font_size)
        self._segments: list[tuple[int, int]] = []  # x and width of each option
        x = self._border + self._pad
        for _value, _icon, label in options:
            text_w = round(self._font.getlength(label))
            width = 2 * self._seg_pad + self._icon_size + self._icon_gap + text_w
            self._segments.append((x, width))
            x += width + self._gap
        width = x - self._gap + self._pad + self._border
        height = self._seg_h + 2 * (self._pad + self._border)
        super().__init__(parent, width, height, bg)
        self._width, self._height = width, height
        self._hover_index: int | None = None
        self._press_index: int | None = None
        self._tip_value: str | None = None
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._item = self.create_image(0, 0, anchor="nw")
        self.tooltip = (
            Tooltip(self, lambda: tooltip(self._tip_value or self._value), tooltip_font, bind=False)
            if tooltip
            else None
        )
        # <Enter> too: a pointer that arrives and stops sends no <Motion>.
        self.bind("<Enter>", self._on_motion, add="+")
        self.bind("<Motion>", self._on_motion, add="+")
        self.bind("<Leave>", lambda _e: self._hover_at(None), add="+")
        self.bind("<ButtonPress-1>", self._on_button, add="+")
        self.bind("<Left>", lambda _e: self._step(-1))
        self.bind("<Right>", lambda _e: self._step(1))
        self.redraw()

    @property
    def value(self) -> str:
        return self._value

    def set_value(self, value: str) -> None:
        if value != self._value:
            self._value = value
            self.redraw()

    def _index_at(self, x: int) -> int | None:
        for i, (left, width) in enumerate(self._segments):
            if left - self._gap / 2 <= x < left + width + self._gap / 2:
                return i
        return None

    def _on_motion(self, event: tk.Event) -> None:
        self._hover_at(self._index_at(event.x))

    def _hover_at(self, index: int | None) -> None:
        if index == self._hover_index:
            return
        self._hover_index = index
        if self.tooltip is not None:
            if index is None:
                self.tooltip.hide()
            else:
                self._tip_value = self._choices[index][0]
                self.tooltip.schedule(*self._segments[index])
        self.redraw()

    def _on_button(self, event: tk.Event) -> None:
        self._press_index = self._index_at(event.x)
        if self.tooltip is not None:
            self.tooltip.hide()

    def _on_release(self, event: tk.Event) -> None:
        was_pressed = self.pressed
        self._set(pressed=False)
        index = self._index_at(event.x)
        inside = 0 <= event.y < self.winfo_height()
        if was_pressed and inside and index is not None and index == self._press_index:
            self._choose(self._choices[index][0])

    def _step(self, delta: int) -> None:
        values = [o[0] for o in self._choices]
        i = values.index(self._value) if self._value in values else 0
        j = i + delta
        if 0 <= j < len(values):
            self._choose(values[j])

    def invoke(self) -> None:
        values = [o[0] for o in self._choices]
        i = values.index(self._value) if self._value in values else -1
        self._choose(values[(i + 1) % len(values)])

    def _choose(self, value: str) -> None:
        if self.enabled and value != self._value:
            self._command(value)

    def redraw(self) -> None:
        hover = self._hover_index if self.enabled else None
        key = (self._value, hover, self.focused and self.enabled, self.enabled)
        photo = self._cache.get(key)
        if photo is None:
            photo = self._cache[key] = ImageTk.PhotoImage(self._render(hover))
        self.itemconfigure(self._item, image=photo)

    def _render(self, hover: int | None) -> Image.Image:
        w, h = self._width, self._height
        focused = self.focused and self.enabled
        img = icons.rounded_rect(
            w, h, self._radius, theme.SURFACE, theme.ACCENT if focused else theme.BORDER
        )
        top = self._border + self._pad
        inner_r = max(2, self._radius - self._pad)
        for i, (value, _icon, _label) in enumerate(self._choices):
            x, width = self._segments[i]
            fill = "#454545" if value == self._value else "#333333" if i == hover else None
            if fill:
                img.alpha_composite(icons.rounded_rect(width, self._seg_h, inner_r, fill), (x, top))
        draw = ImageDraw.Draw(img)
        for i, (value, icon_name, label) in enumerate(self._choices):
            x, _width = self._segments[i]
            color = theme.TEXT_STRONG if value == self._value or i == hover else theme.TEXT_MUTED
            glyph = icons.icon(icon_name, self._icon_size, color)
            ix = x + self._seg_pad
            img.alpha_composite(glyph, (ix, top + (self._seg_h - self._icon_size) // 2))
            tx = ix + self._icon_size + self._icon_gap
            draw.text((tx, top + self._seg_h / 2), label, font=self._font, fill=color, anchor="lm")
        if not self.enabled:
            # Faded toward the background, like the mockup's locked switch.
            under = Image.new("RGBA", img.size, self["bg"])
            img = Image.blend(under, Image.alpha_composite(under, img), 0.45)
        return img


class ThinScrollbar(tk.Canvas):
    """A thin, dark scrollbar that only shows while ``set_visible(True)``.

    Works like a ttk scrollbar: give its ``set`` to a canvas's
    ``yscrollcommand`` and the canvas's ``yview`` as ``command``.
    """

    def __init__(self, parent: tk.Misc, command: Callable, width: int, bg: str) -> None:
        super().__init__(parent, width=width, bg=bg, bd=0, highlightthickness=0)
        self._command = command
        self._first, self._last = 0.0, 1.0
        self._visible = False
        self._hover = False
        self._drag: tuple[int, float] | None = None
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._thumb = self.create_image(0, 0, anchor="nw")
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set(self, first: str | float, last: str | float) -> None:
        self._first, self._last = float(first), float(last)
        self._draw()

    def set_visible(self, visible: bool) -> None:
        if visible != self._visible:
            self._visible = visible
            self._draw()

    def _set_hover(self, hover: bool) -> None:
        self._hover = hover
        self._draw()

    def _thumb_box(self) -> tuple[int, int]:
        height = self.winfo_height()
        top = round(self._first * height)
        bottom = max(top + int(self["width"]) * 3, round(self._last * height))
        return top, min(height, bottom)

    def _draw(self) -> None:
        scrollable = self._last - self._first < 0.999
        if not (scrollable and (self._visible or self._drag is not None)):
            self.itemconfigure(self._thumb, state="hidden")
            return
        top, bottom = self._thumb_box()
        width = int(self["width"])
        bar = max(4, round(width * 0.6))
        color = "#5e5e5e" if self._hover or self._drag is not None else "#4a4a4a"
        key = (bar, bottom - top, color)
        if key not in self._cache:
            if len(self._cache) > 16:
                self._cache.clear()
            img = icons.rounded_rect(bar, max(bar, bottom - top), bar / 2, color)
            self._cache[key] = ImageTk.PhotoImage(img)
        self.itemconfigure(self._thumb, image=self._cache[key], state="normal")
        self.coords(self._thumb, (width - bar) // 2, top)

    def _on_press(self, event: tk.Event) -> None:
        top, bottom = self._thumb_box()
        if top <= event.y <= bottom:
            self._drag = (event.y, self._first)
        else:
            self._command("scroll", -1 if event.y < top else 1, "pages")

    def _on_drag(self, event: tk.Event) -> None:
        if self._drag is None:
            return
        start_y, start_first = self._drag
        height = max(1, self.winfo_height())
        self._command("moveto", start_first + (event.y - start_y) / height)

    def _on_release(self, _event: tk.Event) -> None:
        self._drag = None
        self._draw()


class SearchBox(RoundedPanel):
    """A rounded text field with a search icon and a placeholder."""

    def __init__(
        self,
        parent: tk.Misc,
        width: int,
        height: int,
        font: tuple,
        bg: str,
        on_change: Callable[[str], None],
        placeholder: str = "Search",
        radius: int = 8,
    ) -> None:
        super().__init__(
            parent, bg=bg, fill=FIELD, outline=FIELD_BORDER, radius=radius, padx=1, pady=1
        )
        self.configure(width=width, height=height)
        self.pack_propagate(False)
        self._on_change = on_change
        icon_size = round(height * 0.44)
        self._icon = ImageTk.PhotoImage(icons.icon("search", icon_size, "#8a8a8a"))
        tk.Label(self.inner, image=self._icon, bg=FIELD).pack(
            side="left", padx=(round(height * 0.28), round(height * 0.18))
        )
        self.var = tk.StringVar()
        self.entry = tk.Entry(
            self.inner,
            textvariable=self.var,
            font=font,
            bd=0,
            bg=FIELD,
            fg=theme.TEXT,
            insertbackground=theme.TEXT,
            selectbackground=theme.ACCENT,
            selectforeground=theme.TEXT,
            highlightthickness=0,
            relief="flat",
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, round(height * 0.28)))
        # Drawn over the empty field rather than typed into it, so it's never searched for.
        self._placeholder = tk.Label(
            self.inner, text=placeholder, font=font, bg=FIELD, fg=theme.TEXT_FAINT, cursor="xterm"
        )
        self.entry.bind("<FocusIn>", lambda _e: self._sync(focused=True))
        self.entry.bind("<FocusOut>", lambda _e: self._sync(focused=False))
        self.entry.bind("<Escape>", lambda _e: self.clear())
        self.var.trace_add("write", lambda *_: self._changed())
        # Tk leaves focus where it is when you click something that doesn't take
        # it, such as the list; so a click anywhere else leaves the field.
        self.bind_all("<Button-1>", self._on_click_anywhere, add="+")
        self._sync(focused=False)

    def _on_click_anywhere(self, event: tk.Event) -> None:
        widget = event.widget
        inside = isinstance(widget, tk.Misc) and str(widget).startswith(str(self))
        if inside:
            if widget is not self.entry:  # the icon, the placeholder or the padding
                self.entry.focus_set()
        elif self.focus_get() is self.entry:
            self.winfo_toplevel().focus_set()

    @property
    def query(self) -> str:
        return self.var.get()

    def clear(self) -> None:
        self.var.set("")

    def _changed(self) -> None:
        self._sync(focused=self.focus_get() is self.entry)
        self._on_change(self.var.get())

    def _sync(self, focused: bool) -> None:
        self.set_outline(theme.ACCENT if focused else FIELD_BORDER)
        if self.var.get() or focused:
            self._placeholder.place_forget()
        else:
            self._placeholder.place(in_=self.entry, x=0, rely=0.5, anchor="w")


class Toast(tk.Canvas):
    """A short message at the bottom of a window, with an optional Undo button."""

    def __init__(self, parent: tk.Misc, font: tuple, bold_font: tuple, px: Callable) -> None:
        super().__init__(parent, bg=theme.BG, bd=0, highlightthickness=0)
        self._font = tkfont.Font(font=font)
        self._bold = tkfont.Font(font=bold_font)
        self._px = px
        self._job: str | None = None
        self._undo: Callable[[], None] | None = None
        self._photos: list[ImageTk.PhotoImage] = []
        self.tag_bind("undo", "<Enter>", lambda _e: self._hover_undo(True))
        self.tag_bind("undo", "<Leave>", lambda _e: self._hover_undo(False))
        # Run after the click is handled: Undo redraws the list under the pointer.
        self.tag_bind("undo", "<Button-1>", lambda _e: self.after_idle(self.undo))
        self._undo_bg: int | None = None
        self._undo_images: tuple[ImageTk.PhotoImage, ImageTk.PhotoImage] | None = None

    @property
    def can_undo(self) -> bool:
        return self._undo is not None

    def show(self, text: str, undo: Callable[[], None] | None = None, ms: int = 3500) -> None:
        px = self._px
        self.delete("all")
        self._photos.clear()
        self._undo = undo
        height = px(34)
        pad = px(16)
        text_w = self._font.measure(text)
        undo_w = self._bold.measure("Undo") + px(24) if undo else 0
        gap = px(10) if undo else 0
        width = pad + text_w + gap + undo_w + (px(5) if undo else pad)
        bg = icons.rounded_rect(width, height, px(theme.RADIUS), "#f0f0f0")
        self._photos.append(ImageTk.PhotoImage(bg))
        self.create_image(0, 0, image=self._photos[-1], anchor="nw")
        self.create_text(pad, height / 2, text=text, font=self._font, fill=theme.BG, anchor="w")
        self._undo_bg = None
        if undo:
            # Both looks are made once here; hovering only swaps between them.
            ux, uy = pad + text_w + gap, px(5)
            uh = height - px(10)
            radius = px(theme.RADIUS) - px(4)
            self._undo_images = (
                ImageTk.PhotoImage(icons.rounded_rect(undo_w, uh, radius, theme.BG)),
                ImageTk.PhotoImage(icons.rounded_rect(undo_w, uh, radius, "#3a3a3a")),
            )
            self._undo_bg = self.create_image(
                ux, uy, image=self._undo_images[0], anchor="nw", tags="undo"
            )
            self.create_text(
                ux + undo_w / 2,
                uy + uh / 2,
                text="Undo",
                font=self._bold,
                fill="#ffffff",
                tags="undo",
            )
        self.configure(width=width, height=height)
        self.place(relx=0.5, rely=1.0, y=-px(20), anchor="s")
        tk.Misc.lift(self)  # Canvas.lift raises canvas items, not the widget
        if self._job is not None:
            self.after_cancel(self._job)
        self._job = self.after(ms, self.hide)

    def _hover_undo(self, hover: bool) -> None:
        if self._undo_bg is None or self._undo_images is None:
            return
        self.itemconfigure(self._undo_bg, image=self._undo_images[1 if hover else 0])
        self.configure(cursor="hand2" if hover else "")

    def undo(self) -> None:
        undo, self._undo = self._undo, None
        self.hide()
        if undo is not None:
            undo()

    def hide(self) -> None:
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self._undo = None
        self.configure(cursor="")
        self.place_forget()


class ToggleSwitch(tk.Frame):
    """An on/off switch with a label, drawn from the bundled toggle images."""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        value: bool = False,
        command: Callable[[bool], None] | None = None,
        size: int = 36,
        font: tuple | None = None,
        bg: str = theme.BG,
    ) -> None:
        super().__init__(parent, bg=bg)
        self.value = value
        self.enabled = True
        self._command = command
        on, off = _load_toggle("toggle_on.png", size), _load_toggle("toggle_off.png", size)
        self._images = {
            (True, True): ImageTk.PhotoImage(on),
            (False, True): ImageTk.PhotoImage(off),
            (True, False): ImageTk.PhotoImage(_faded(on)),
            (False, False): ImageTk.PhotoImage(_faded(off)),
        }
        self._button = tk.Button(
            self,
            image=self._current_image(),
            command=self.toggle,
            bd=0,
            bg=bg,
            activebackground=bg,
            highlightthickness=1,
            highlightbackground=bg,
            highlightcolor=theme.ACCENT,
            cursor="hand2",
        )
        self._button.pack(side="left")
        self._label = tk.Label(self, text=text, bg=bg, fg=theme.TEXT, font=font, cursor="hand2")
        self._label.pack(side="left", padx=(8, 0))
        self._label.bind("<Button-1>", lambda _e: self.toggle())

    def _current_image(self) -> ImageTk.PhotoImage:
        return self._images[(self.value, self.enabled)]

    def toggle(self) -> None:
        if not self.enabled:
            return
        self.value = not self.value
        self._button.configure(image=self._current_image())
        if self._command:
            self._command(self.value)

    def set_value(self, value: bool) -> None:
        """Show ``value`` without calling the command."""
        self.value = value
        self._button.configure(image=self._current_image())

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        cursor = "hand2" if enabled else ""
        self._button.configure(
            image=self._current_image(), cursor=cursor, takefocus=1 if enabled else 0
        )
        self._label.configure(fg=theme.TEXT if enabled else theme.TEXT_DISABLED, cursor=cursor)


def _faded(img: Image.Image) -> Image.Image:
    """A disabled switch: the same image at a third of its opacity."""
    faded = img.copy()
    faded.putalpha(faded.getchannel("A").point(lambda a: a // 3))
    return faded


class SidebarItem(_CanvasControl):
    """One section in the Settings sidebar: its name, and a hint under it.

    The selected item has a tinted background and an accent bar on the left.
    """

    def __init__(
        self,
        parent: tk.Misc,
        label: str,
        hint: str,
        command: Callable[[], None],
        width: int,
        height: int,
        font: tuple,
        hint_font: tuple,
        bg: str,
        radius: int = 8,
    ) -> None:
        super().__init__(parent, width, height, bg)
        self._box = (width, height)
        self._radius = radius
        self._command = command
        self.selected = False
        self._cache: dict[tuple, ImageTk.PhotoImage] = {}
        self._bg_item = self.create_image(0, 0, anchor="nw")
        pad = round(height * 0.24)
        self._label = self.create_text(
            pad, height * 0.36, text=label, font=font, anchor="w", fill=theme.TEXT
        )
        self._hint = self.create_text(
            pad, height * 0.70, text=hint, font=hint_font, anchor="w", fill=theme.TEXT_FAINT
        )
        self.redraw()

    def set_hint(self, hint: str) -> None:
        self.itemconfigure(self._hint, text=hint)

    def set_selected(self, selected: bool) -> None:
        if selected != self.selected:
            self.selected = selected
            self.redraw()

    def invoke(self) -> None:
        if self.enabled:
            self._command()

    def redraw(self) -> None:
        if self.selected:
            fill = "#2f3b52"
        elif self.pressed:
            fill = "#333333"
        elif self.hover:
            fill = theme.CARD_HOVER
        else:
            fill = None
        border = theme.ACCENT if self.focused else None
        key = (fill, border, self.selected)
        if key not in self._cache:
            w, h = self._box
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            if fill or border:
                img = icons.rounded_rect(w, h, self._radius, fill or self["bg"], border)
            if self.selected:
                bar = icons.rounded_rect(3, h - 2 * self._radius, 1.5, theme.ACCENT)
                img.alpha_composite(bar, (0, self._radius))
            self._cache[key] = ImageTk.PhotoImage(img)
        self.itemconfigure(self._bg_item, image=self._cache[key])
        strong = self.selected or self.hover
        self.itemconfigure(self._label, fill=theme.TEXT_STRONG if strong else "#c8c8c8")


def _load_toggle(name: str, size: int) -> Image.Image:
    return Image.open(asset(name)).convert("RGBA").resize((size, size), Image.LANCZOS)
