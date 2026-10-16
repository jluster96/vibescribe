"""Dark theme for ttk widgets."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

BG = "#1e1e1e"
SURFACE = "#2d2d2d"
SURFACE_HOVER = "#3d3d3d"
BORDER = "#383838"
TEXT = "#ffffff"
TEXT_MUTED = "#9a9a9a"
ACCENT = "#4a9eff"
ACCENT_HOVER = "#5abaff"
ACCENT_PRESSED = "#3a8eef"
RECORDING = "#ff4a4a"
PINK = "#ff69b4"
PROCESSING = "#ffb347"

# Overlay and tray mic colors per app state.
STATE_COLORS = {"idle": ACCENT, "recording": PINK, "processing": PROCESSING}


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
    style.configure("Status.TLabel", font=(family, 12))
    style.configure("Section.TLabel", font=(family, 10, "bold"))
    style.configure("TLabelframe", background=BG, borderwidth=0, relief="flat")
    style.configure("TLabelframe.Label", background=BG, foreground=TEXT, font=base)

    button = {"borderwidth": 0, "focuscolor": "none", "padding": (14, 8), "relief": "flat"}
    style.configure("TButton", background=SURFACE, foreground=TEXT, **button)
    style.map(
        "TButton",
        background=[("disabled", BG), ("active", SURFACE_HOVER)],
        foreground=[("disabled", "#5a5a5a")],
    )
    style.configure("Accent.TButton", background=ACCENT, font=(family, 10, "bold"), **button)
    style.map("Accent.TButton", background=[("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)])
    style.configure("Recording.TButton", background=RECORDING, font=(family, 10, "bold"), **button)
    style.map("Recording.TButton", background=[("pressed", "#ff3a3a"), ("active", "#ff5a5a")])
    style.configure(
        "Icon.TButton",
        background=BG,
        foreground="#888888",
        borderwidth=0,
        focuscolor="none",
        padding=4,
        font=(family, 14),
    )
    style.map("Icon.TButton", background=[("active", BG)], foreground=[("active", TEXT)])

    style.configure(
        "TEntry",
        fieldbackground=SURFACE,
        foreground=TEXT,
        insertcolor=TEXT,
        bordercolor=BORDER,
        padding=6,
    )
    style.configure(
        "TCombobox",
        fieldbackground=SURFACE,
        background=SURFACE,
        foreground=TEXT,
        arrowcolor=ACCENT,
        bordercolor=SURFACE,
        padding=6,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", SURFACE)],
        selectbackground=[("readonly", SURFACE)],
        selectforeground=[("readonly", TEXT)],
    )
    root.option_add("*TCombobox*Listbox*background", SURFACE)
    root.option_add("*TCombobox*Listbox*foreground", TEXT)
    root.option_add("*TCombobox*Listbox*selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox*selectForeground", TEXT)

    style.configure("TRadiobutton", background=BG, foreground=TEXT, indicatorcolor=SURFACE)
    style.map("TRadiobutton", background=[("active", BG)], indicatorcolor=[("selected", ACCENT)])
    style.configure(
        "Vertical.TScrollbar",
        background=SURFACE,
        troughcolor=BG,
        borderwidth=0,
        arrowcolor=ACCENT,
        width=8,
    )
    return family
