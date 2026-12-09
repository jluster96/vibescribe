"""Renaming the speakers of a call transcript ("Speaker 1" -> "Alex")."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from vibescribe import calls
from vibescribe.ui import theme


class RenameSpeakersDialog:
    """One field per speaker, filled with their current name.

    ``on_save`` gets {old name: new name} for the names that changed. Giving
    two speakers the same name merges them.
    """

    def __init__(
        self,
        parent: tk.Misc,
        names: list[str],
        on_save: Callable[[dict[str, str]], None],
        set_icon: Callable[[tk.Misc], None] = lambda _w: None,
    ) -> None:
        self._names = names
        self._on_save = on_save
        self.win = tk.Toplevel(parent)
        self.win.title("Rename speakers")
        self.win.configure(bg=theme.BG)
        self.win.transient(parent)
        self.win.resizable(False, False)
        set_icon(self.win)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.bind("<Escape>", lambda _e: self.close())
        self.win.bind("<Return>", lambda _e: self.save())

        body = ttk.Frame(self.win, padding=20)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        ttk.Label(
            body,
            text="Names apply to the whole transcript and its exports. "
            "Give two speakers the same name to merge them.",
            style="Muted.TLabel",
            wraplength=320,
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        self.vars: dict[str, tk.StringVar] = {}
        self.entries: list[ttk.Entry] = []
        for row, name in enumerate(names, 1):
            ttk.Label(body, text=name).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
            var = tk.StringVar(value=name)
            entry = ttk.Entry(body, textvariable=var, width=28)
            entry.grid(row=row, column=1, sticky="ew", pady=4)
            self.vars[name] = var
            self.entries.append(entry)
        buttons = ttk.Frame(body)
        buttons.grid(row=len(names) + 1, column=0, columnspan=2, sticky="e", pady=(14, 0))
        ttk.Button(buttons, text="Cancel", command=self.close).pack(side="right")
        ttk.Button(buttons, text="Save", style="Accent.TButton", command=self.save).pack(
            side="right", padx=(0, 8)
        )
        if self.entries:
            self.entries[0].focus_set()
            self.entries[0].select_range(0, "end")

    def changes(self) -> dict[str, str]:
        """{old: new} for the names that were changed to something usable."""
        out = {}
        for old, var in self.vars.items():
            new = calls.clean_name(var.get())
            if new and new != old:
                out[old] = new
        return out

    def save(self) -> None:
        changes = self.changes()
        self.close()
        if changes:
            self._on_save(changes)

    def close(self) -> None:
        if self.win.winfo_exists():
            self.win.destroy()
