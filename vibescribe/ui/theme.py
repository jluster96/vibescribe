"""Colors, sizes and the dark ttk theme."""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from tkinter import font as tkfont
from tkinter import ttk

# Surfaces, darkest first.
BG = "#1c1c1c"
PANEL = "#242424"
PANEL_BORDER = "#2f2f2f"
CARD = "#262626"
CARD_HOVER = "#2c2c2c"
SURFACE = "#2a2a2a"  # buttons and fields
SURFACE_HOVER = "#333333"
BORDER = "#3c3c3c"

TEXT = "#e8e8e8"
TEXT_STRONG = "#f2f2f2"
TEXT_MUTED = "#a3a3a3"
TEXT_FAINT = "#8f8f8f"
TEXT_DISABLED = "#5c5c5c"

ACCENT = "#3b7bf0"  # the Record button and focus rings
ACCENT_HOVER = "#4f8ef7"
ACCENT_PRESSED = "#2f6ad8"
LINK = "#6aa1ff"

# One color per state, the same in the main window, the overlay and the tray.
IDLE = "#555555"
GRADIENT = ((79, 142, 247), (155, 127, 224), (236, 95, 168))  # recording: blue, purple, pink
TRANSCRIBING = "#f5a524"
# A call's two lanes in the waveform: you (the mic) and the others (the speakers).
CALL_YOU = "#4f8ef7"
CALL_OTHERS = "#ec5fa8"
STOP = "#e5484d"  # only the stop button and the recording dot

STATE_COLORS = {"idle": "#8a8a8a", "recording": GRADIENT, "processing": TRANSCRIBING}

# Every button, card, field and the overlay share this corner radius (CSS px).
RADIUS = 10


def hex_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def rgb_hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c))):02x}" for c in rgb)


def mix(a: str, b: str, t: float) -> str:
    """The color ``t`` of the way from ``a`` to ``b``."""
    ra, rb = hex_rgb(a), hex_rgb(b)
    return rgb_hex(tuple(x + (y - x) * t for x, y in zip(ra, rb, strict=True)))


def gradient_at(t: float, stops: tuple[tuple[int, int, int], ...] = GRADIENT) -> str:
    """A color along a multi-stop gradient, ``t`` from 0 to 1."""
    t = min(1.0, max(0.0, t))
    segments = len(stops) - 1
    i = min(segments - 1, int(t * segments))
    local = t * segments - i
    a, b = stops[i], stops[i + 1]
    return rgb_hex(tuple(x + (y - x) * local for x, y in zip(a, b, strict=True)))


@dataclass(frozen=True)
class Fonts:
    """The main window's fonts. Sizes are in pixels (negative in Tk), scaled for the display."""

    body: tuple  # transcription text
    label: tuple  # buttons, search, toasts
    label_bold: tuple
    small: tuple  # card details, hints
    tiny: tuple  # keycap
    group: tuple  # Today, Yesterday
    heading: tuple  # Transcriptions
    status: tuple  # Ready, Recording


def make_fonts(family: str, px: Callable[[float], int]) -> Fonts:
    def font(size: float, *style: str) -> tuple:
        return (family, -px(size), *style)

    return Fonts(
        body=font(14),
        label=font(13),
        label_bold=font(13, "bold"),
        small=font(12),
        tiny=font(11),
        group=font(11, "bold"),
        heading=font(14, "bold"),
        status=font(15, "bold"),
    )


def ui_font_family(root: tk.Misc) -> str:
    preferred = ["Segoe UI"] if sys.platform == "win32" else []
    preferred += ["SF Pro Text", "Helvetica Neue", "Inter", "DejaVu Sans"]
    available = set(tkfont.families(root))
    return next((f for f in preferred if f in available), "TkDefaultFont")


def apply_theme(root: tk.Tk) -> str:
    """Style ttk widgets; returns the UI font family."""
    family = ui_font_family(root)
    base = (family, 10)
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure(
        ".",
        background=BG,
        foreground=TEXT,
        fieldbackground=SURFACE,
        troughcolor=SURFACE,
        selectbackground=ACCENT,
        selectforeground=TEXT,
        font=base,
    )
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=TEXT, font=base)
    style.configure("Muted.TLabel", foreground=TEXT_MUTED)
    style.configure("Section.TLabel", font=(family, 10, "bold"))
    style.configure("TLabelframe", background=BG, borderwidth=0, relief="flat")
    style.configure("TLabelframe.Label", background=BG, foreground=TEXT, font=base)

    button = {"borderwidth": 1, "focuscolor": "none", "padding": (14, 6), "relief": "flat"}
    style.configure(
        "TButton",
        background=SURFACE,
        foreground=TEXT,
        bordercolor=BORDER,
        lightcolor=SURFACE,
        darkcolor=SURFACE,
        **button,
    )
    style.map(
        "TButton",
        background=[("disabled", BG), ("active", SURFACE_HOVER)],
        foreground=[("disabled", TEXT_DISABLED)],
        bordercolor=[("disabled", PANEL_BORDER), ("focus", ACCENT)],
    )
    style.configure(
        "Accent.TButton",
        background=ACCENT,
        bordercolor=ACCENT,
        lightcolor=ACCENT,
        darkcolor=ACCENT,
        font=(family, 10, "bold"),
        **button,
    )
    style.map("Accent.TButton", background=[("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)])

    style.configure(
        "TEntry",
        fieldbackground=SURFACE,
        foreground=TEXT,
        insertcolor=TEXT,
        bordercolor=BORDER,
        lightcolor=SURFACE,
        darkcolor=SURFACE,
        padding=6,
    )
    style.map("TEntry", bordercolor=[("focus", ACCENT)])
    style.configure(
        "TCombobox",
        fieldbackground=SURFACE,
        background=SURFACE,
        foreground=TEXT,
        arrowcolor=TEXT_MUTED,
        bordercolor=BORDER,
        lightcolor=SURFACE,
        darkcolor=SURFACE,
        padding=6,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", SURFACE)],
        selectbackground=[("readonly", SURFACE)],
        selectforeground=[("readonly", TEXT)],
        bordercolor=[("focus", ACCENT)],
    )
    root.option_add("*TCombobox*Listbox*background", SURFACE)
    root.option_add("*TCombobox*Listbox*foreground", TEXT)
    root.option_add("*TCombobox*Listbox*selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox*selectForeground", TEXT)

    style.configure("TRadiobutton", background=BG, foreground=TEXT)
    style.map("TRadiobutton", background=[("active", BG)])
    _radio_indicator(root, style)
    # Dropdown lists still use ttk's scrollbar; the history list draws its own.
    style.configure(
        "Vertical.TScrollbar",
        background="#4a4a4a",
        troughcolor=BG,
        bordercolor=BG,
        lightcolor="#4a4a4a",
        darkcolor="#4a4a4a",
        arrowcolor=TEXT_MUTED,
        borderwidth=0,
        width=8,
    )
    return family


def _radio_indicator(root: tk.Tk, style: ttk.Style) -> None:
    """Radio buttons with smooth circles: clam's indicator is jagged and, on a dark
    background, its empty circle looks filled in."""
    from PIL import ImageTk

    from vibescribe.ui import icons

    if "Dot.indicator" in style.element_names():
        return
    scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
    size, gap = round(15 * scale), round(7 * scale)

    def image(selected: bool, enabled: bool = True) -> ImageTk.PhotoImage:
        return ImageTk.PhotoImage(icons.radio_dot(size, gap, selected, enabled), master=root)

    images = {
        "off": image(False),
        "on": image(True),
        "off_disabled": image(False, False),
        "on_disabled": image(True, False),
    }
    root._radio_images = images  # Tk keeps only a name: hold on to the images
    style.element_create(
        "Dot.indicator",
        "image",
        images["off"],
        ("disabled", "selected", images["on_disabled"]),
        ("disabled", images["off_disabled"]),
        ("selected", images["on"]),
        sticky="",
    )
    style.layout(
        "TRadiobutton",
        [
            (
                "Radiobutton.padding",
                {
                    "sticky": "nswe",
                    "children": [
                        ("Dot.indicator", {"side": "left", "sticky": ""}),
                        (
                            "Radiobutton.focus",
                            {
                                "side": "left",
                                "sticky": "",
                                "children": [("Radiobutton.label", {"sticky": "nswe"})],
                            },
                        ),
                    ],
                },
            )
        ],
    )
