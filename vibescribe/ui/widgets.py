"""Small custom widgets."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable

from PIL import Image, ImageTk

from vibescribe.paths import asset
from vibescribe.ui import theme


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
    ) -> None:
        super().__init__(parent, bg=theme.BG)
        self.value = value
        self._command = command
        self._on = ImageTk.PhotoImage(_load_toggle("toggle_on.png", size))
        self._off = ImageTk.PhotoImage(_load_toggle("toggle_off.png", size))
        self._button = tk.Button(
            self,
            image=self._current_image(),
            command=self.toggle,
            bd=0,
            bg=theme.BG,
            activebackground=theme.BG,
            highlightthickness=0,
            cursor="hand2",
        )
        self._button.pack(side="left")
        label = tk.Label(self, text=text, bg=theme.BG, fg=theme.TEXT, font=font, cursor="hand2")
        label.pack(side="left", padx=(8, 0))
        label.bind("<Button-1>", lambda _e: self.toggle())

    def _current_image(self) -> ImageTk.PhotoImage:
        return self._on if self.value else self._off

    def toggle(self) -> None:
        self.value = not self.value
        self._button.configure(image=self._current_image())
        if self._command:
            self._command(self.value)


def _load_toggle(name: str, size: int) -> Image.Image:
    return Image.open(asset(name)).convert("RGBA").resize((size, size), Image.LANCZOS)
