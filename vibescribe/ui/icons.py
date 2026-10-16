"""Images drawn with Pillow: the microphone icon and the gradient title."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def mic_icon(size: int, color: str, background: str = "#2b2b2b") -> Image.Image:
    """A circular badge with a microphone, used for the tray and the overlay."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = max(1, size // 32)
    draw.ellipse([pad, pad, size - pad, size - pad], fill=background)

    body_w, body_h = int(size * 0.3), int(size * 0.4)
    x1, y1 = (size - body_w) // 2, int(size * 0.2)
    draw.rounded_rectangle(
        [x1, y1, x1 + body_w, y1 + body_h], radius=max(2, size // 20), fill=color
    )
    stand_w, stand_h = max(2, int(size * 0.06)), int(size * 0.18)
    x2, y2 = (size - stand_w) // 2, y1 + body_h
    draw.rectangle([x2, y2, x2 + stand_w, y2 + stand_h], fill=color)
    base_w, base_h = int(size * 0.38), max(2, int(size * 0.06))
    x3, y3 = (size - base_w) // 2, y2 + stand_h - base_h // 2
    draw.rectangle([x3, y3, x3 + base_w, y3 + base_h], fill=color)
    return img


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in (
        "segoeuib.ttf",
        "segoeui.ttf",
        "arialbd.ttf",
        "Arial Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def gradient_text(
    text: str,
    size: int,
    start: tuple[int, int, int],
    end: tuple[int, int, int],
) -> Image.Image:
    """Text filled with a left-to-right gradient.

    The string is drawn once as a mask (so kerning is preserved) and a
    gradient is composited through it.
    """
    font = _load_font(size)
    left, top, right, bottom = font.getbbox(text)
    width, height = right - left + 4, bottom - top + 4

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((2 - left, 2 - top), text, font=font, fill=255)

    gradient = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(gradient)
    for x in range(width):
        t = x / max(1, width - 1)
        color = tuple(int(a + (b - a) * t) for a, b in zip(start, end, strict=True))
        draw.line([(x, 0), (x, height)], fill=(*color, 255))

    result = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    result.paste(gradient, (0, 0), mask)
    return result
