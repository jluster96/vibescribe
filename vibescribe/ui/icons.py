"""Images drawn with Pillow: icons, rounded shapes, the tray mic and the gradient title.

Tk's canvas doesn't anti-alias on Windows, so everything with curves is drawn
here at a higher resolution and scaled down. Icons are drawn on a 24-unit grid,
like an SVG viewBox, with round line ends.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageFont

from vibescribe.ui import theme

SUPERSAMPLE = 4

Stops = tuple[tuple[int, int, int], ...]


def downsample(img: Image.Image, width: int, height: int) -> Image.Image:
    """Scale down with premultiplied alpha, so transparent edges don't get a dark fringe."""
    return img.convert("RGBa").resize((width, height), Image.BOX).convert("RGBA")


def horizontal_gradient(width: int, height: int, stops: Stops) -> Image.Image:
    img = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(img)
    for x in range(width):
        color = theme.gradient_at(x / max(1, width - 1), stops)
        draw.line([(x, 0), (x, height)], fill=color)
    return img


class _Pen:
    """Strokes on a 24-unit grid, drawn at SUPERSAMPLE times the final size."""

    def __init__(self, size: int, color: str, stroke: float = 2.0) -> None:
        self.size = size
        self.unit = size * SUPERSAMPLE / 24
        self.img = Image.new("RGBA", (size * SUPERSAMPLE,) * 2, (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.img)
        self.color = color
        self.width = stroke * self.unit

    def _p(self, x: float, y: float) -> tuple[float, float]:
        return x * self.unit, y * self.unit

    def _cap(self, x: float, y: float) -> None:
        r = self.width / 2
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=self.color)

    def line(self, *points: tuple[float, float]) -> None:
        pts = [self._p(*p) for p in points]
        self.draw.line(pts, fill=self.color, width=round(self.width), joint="curve")
        self._cap(*pts[0])
        self._cap(*pts[-1])

    def arc(self, cx: float, cy: float, r: float, start: float, end: float) -> None:
        """Clockwise from ``start`` to ``end`` degrees, 0 at three o'clock."""
        x, y = self._p(cx, cy)
        # Pillow strokes inward from the box; center the stroke on the radius.
        rr = r * self.unit + self.width / 2
        self.draw.arc([x - rr, y - rr, x + rr, y + rr], start, end, self.color, round(self.width))
        for angle in (start, end):
            a = math.radians(angle)
            self._cap(x + r * self.unit * math.cos(a), y + r * self.unit * math.sin(a))

    def circle(self, cx: float, cy: float, r: float) -> None:
        x, y = self._p(cx, cy)
        rr = r * self.unit + self.width / 2
        self.draw.ellipse(
            [x - rr, y - rr, x + rr, y + rr], outline=self.color, width=round(self.width)
        )

    def rect(
        self, x1: float, y1: float, x2: float, y2: float, r: float, fill: bool = False
    ) -> None:
        half = 0 if fill else self.width / 2
        box = [*self._p(x1, y1), *self._p(x2, y2)]
        box = [box[0] - half, box[1] - half, box[2] + half, box[3] + half]
        radius = r * self.unit + half
        if fill:
            self.draw.rounded_rectangle(box, radius=radius, fill=self.color)
        else:
            self.draw.rounded_rectangle(
                box, radius=radius, outline=self.color, width=round(self.width)
            )

    def polygon(self, *points: tuple[float, float]) -> None:
        self.draw.polygon([self._p(*p) for p in points], fill=self.color)

    def outline(self, points: list[tuple[float, float]]) -> None:
        pts = [self._p(*p) for p in points]
        self.draw.line(
            [*pts, pts[0], pts[1]], fill=self.color, width=round(self.width), joint="curve"
        )

    def image(self) -> Image.Image:
        return downsample(self.img, self.size, self.size)


def _mic(pen: _Pen) -> None:
    pen.rect(9, 3, 15, 14, 3)
    pen.arc(12, 11, 7, 0, 180)
    pen.line((12, 18), (12, 21))


def _speaker(pen: _Pen) -> None:
    pen.outline([(4, 9), (4, 15), (8, 15), (13, 19), (13, 5), (8, 9)])
    pen.arc(13, 12, 5, -45, 45)
    pen.arc(13, 12, 8.5, -45, 45)


def _call(pen: _Pen) -> None:
    """A headset: both sides of a call."""
    pen.arc(12, 13, 8, 180, 360)
    pen.rect(3.5, 13, 7, 19, 1.5)
    pen.rect(17, 13, 20.5, 19, 1.5)
    pen.line((19, 19), (19, 20.5), (14, 21.5))


def _download(pen: _Pen) -> None:
    pen.line((12, 4), (12, 15))
    pen.line((7, 10.5), (12, 15.5), (17, 10.5))
    pen.line((5, 16), (5, 20), (19, 20), (19, 16))


def _people(pen: _Pen) -> None:
    """Two people: the speakers of a call."""
    pen.circle(9, 8, 3.2)
    pen.arc(9, 20, 6.5, 180, 360)
    pen.arc(16.5, 7, 2.8, 270, 100)
    pen.arc(16.5, 18, 5.5, 270, 360)


def _stop(pen: _Pen) -> None:
    pen.rect(5, 5, 19, 19, 3, fill=True)


def _play(pen: _Pen) -> None:
    pen.polygon((7, 4.5), (7, 19.5), (20, 12))
    pen.line((7, 4.5), (7, 19.5), (20, 12), (7, 4.5))


def _refresh(pen: _Pen) -> None:
    pen.arc(12, 12, 8, 0, 315)
    pen.line((20, 4), (20, 8.5), (15.5, 8.5))


def _gear(pen: _Pen) -> None:
    points = []
    for k in range(8):
        a = k * 45
        for r, da in ((7.2, -17), (9.6, -8), (9.6, 8), (7.2, 17)):
            t = math.radians(a + da)
            points.append((12 + r * math.cos(t), 12 + r * math.sin(t)))
    pen.outline(points)
    pen.circle(12, 12, 3)


def _copy(pen: _Pen) -> None:
    pen.rect(9, 9, 20, 20, 2)
    pen.line((5, 15), (5, 5))
    pen.arc(7, 5, 2, 180, 270)
    pen.line((7, 3), (15, 3))


def _trash(pen: _Pen) -> None:
    pen.line((4, 7), (20, 7))
    pen.line((10, 11), (10, 17))
    pen.line((14, 11), (14, 17))
    pen.line((6, 7), (7, 20), (17, 20), (18, 7))
    pen.line((9, 7), (9, 4), (15, 4), (15, 7))


def _search(pen: _Pen) -> None:
    pen.circle(11, 11, 7)
    pen.line((20, 20), (16.5, 16.5))


def _check(pen: _Pen) -> None:
    pen.line((5, 12.5), (9.5, 17), (19, 7.5))


_ICONS: dict[str, tuple[Callable[[_Pen], None], float]] = {
    "mic": (_mic, 2.0),
    "speaker": (_speaker, 2.0),
    "call": (_call, 2.0),
    "download": (_download, 2.0),
    "people": (_people, 2.0),
    "stop": (_stop, 2.0),
    "play": (_play, 1.5),
    "refresh": (_refresh, 2.0),
    "gear": (_gear, 1.8),
    "copy": (_copy, 2.0),
    "trash": (_trash, 2.0),
    "search": (_search, 2.2),
    "check": (_check, 2.5),
}

ICON_NAMES = tuple(_ICONS)


def icon(name: str, size: int, color: str) -> Image.Image:
    """A ``size`` x ``size`` RGBA icon, transparent around the strokes."""
    draw, stroke = _ICONS[name]
    pen = _Pen(size, color, stroke)
    draw(pen)
    return pen.image()


def rounded_rect(
    width: int,
    height: int,
    radius: float,
    fill: str,
    outline: str | None = None,
    background: str | None = None,
    stroke: float = 1.0,
) -> Image.Image:
    """An anti-aliased rounded rectangle; transparent outside unless ``background`` is set."""
    s = SUPERSAMPLE
    img = Image.new("RGBA", (width * s, height * s), background or (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    box = [0, 0, width * s - 1, height * s - 1]
    if outline:
        draw.rounded_rectangle(box, radius=radius * s, fill=outline)
        inset = stroke * s
        box = [inset, inset, width * s - 1 - inset, height * s - 1 - inset]
        draw.rounded_rectangle(box, radius=max(0, (radius - stroke) * s), fill=fill)
    else:
        draw.rounded_rectangle(box, radius=radius * s, fill=fill)
    return downsample(img, width, height)


def radio_dot(size: int, gap: int, selected: bool, enabled: bool = True) -> Image.Image:
    """A radio button's indicator, ``size`` pixels wide, with ``gap`` clear pixels after it.

    Off: a grey ring. On: an accent circle with a light dot in the middle.
    """
    s = SUPERSAMPLE
    big = Image.new("RGBA", (size * s, size * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    edge = size * s - 1
    if selected:
        draw.ellipse((0, 0, edge, edge), fill=theme.ACCENT)
        inset = size * s * 0.3
        draw.ellipse((inset, inset, edge - inset, edge - inset), fill=theme.TEXT_STRONG)
    else:
        width = max(s, round(size * s * 0.1))
        draw.ellipse((0, 0, edge, edge), fill=theme.SURFACE, outline=theme.TEXT_FAINT, width=width)
    dot = downsample(big, size, size)
    if not enabled:
        dot.putalpha(dot.getchannel("A").point(lambda a: a * 2 // 5))
    out = Image.new("RGBA", (size + gap, size), (0, 0, 0, 0))
    out.paste(dot, (0, 0))
    return out


def mic_icon(size: int, color: str | Stops, background: str = "#2b2b2b") -> Image.Image:
    """A circular badge with a microphone, used for the tray. ``color`` may be gradient stops."""
    s = SUPERSAMPLE
    big = size * s
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = max(1, big // 32)
    draw.ellipse([pad, pad, big - pad, big - pad], fill=background)

    mask = Image.new("L", (big, big), 0)
    m = ImageDraw.Draw(mask)
    body_w, body_h = big * 0.3, big * 0.4
    x1, y1 = (big - body_w) / 2, big * 0.18
    m.rounded_rectangle([x1, y1, x1 + body_w, y1 + body_h], radius=body_w / 2, fill=255)
    stand_w, stand_h = big * 0.07, big * 0.16
    x2, y2 = (big - stand_w) / 2, y1 + body_h
    m.rectangle([x2, y2, x2 + stand_w, y2 + stand_h], fill=255)
    base_w, base_h = big * 0.36, big * 0.07
    x3, y3 = (big - base_w) / 2, y2 + stand_h - base_h / 2
    m.rounded_rectangle([x3, y3, x3 + base_w, y3 + base_h], radius=base_h / 2, fill=255)

    if isinstance(color, str):
        paint = Image.new("RGBA", (big, big), color)
    else:
        paint = horizontal_gradient(big, big, color)
    img.paste(paint, (0, 0), mask)
    return downsample(img, size, size)


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ("segoeuib.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf")
    if not bold:
        names = ("segoeui.ttf", "arial.ttf", "Arial.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def gradient_text(text: str, size: int, stops: Stops = theme.GRADIENT) -> Image.Image:
    """Bold text filled with a left-to-right gradient.

    The string is drawn once as a mask (so kerning is preserved) and a
    gradient is composited through it.
    """
    font = load_font(size, bold=True)
    left, top, right, bottom = font.getbbox(text)
    width, height = right - left + 4, bottom - top + 4

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((2 - left, 2 - top), text, font=font, fill=255)

    result = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    result.paste(horizontal_gradient(width, height, stops), (0, 0), mask)
    return result
