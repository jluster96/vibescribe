"""Floating microphone shown while the main window is minimized."""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable

from PIL import ImageTk

from vibescribe.ui import theme
from vibescribe.ui.icons import mic_icon


class MicOverlay:
    """Always-on-top mic badge that changes color with the app state.

    Blue when idle, pink while recording, amber while transcribing. Click to
    restore the main window; right-click for a menu.
    """

    def __init__(
        self,
        root: tk.Tk,
        size: int,
        on_open: Callable[[], None],
        on_exit: Callable[[], None],
    ) -> None:
        self._size = size
        self._state = "idle"
        self._images: dict[str, ImageTk.PhotoImage] = {}

        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        try:
            self.window.attributes("-alpha", 0.92)
        except tk.TclError:
            pass

        self._label = tk.Label(self.window, bg=theme.BG, bd=0, cursor="hand2")
        self._label.pack()
        self._label.bind("<Button-1>", lambda _e: on_open())

        menu = tk.Menu(self.window, tearoff=0)
        menu.add_command(label="Open VibeScribe", command=on_open)
        menu.add_separator()
        menu.add_command(label="Exit", command=on_exit)
        # Tk on macOS reports the right button as Button-2.
        right_click = "<Button-2>" if sys.platform == "darwin" else "<Button-3>"
        self._label.bind(right_click, lambda e: menu.tk_popup(e.x_root, e.y_root))

        self.set_state("idle")
        x = (root.winfo_screenwidth() - size) // 2
        y = root.winfo_screenheight() - size - int(size * 1.2)
        self.window.geometry(f"{size}x{size}+{x}+{y}")

    def _image(self, state: str) -> ImageTk.PhotoImage:
        if state not in self._images:
            self._images[state] = ImageTk.PhotoImage(
                mic_icon(self._size, theme.STATE_COLORS[state], background=theme.BG)
            )
        return self._images[state]

    def set_state(self, state: str) -> None:
        self._state = state
        self._label.configure(image=self._image(state))

    def show(self) -> None:
        self.window.deiconify()
        self.window.lift()

    def hide(self) -> None:
        self.window.withdraw()

    def destroy(self) -> None:
        self.window.destroy()
