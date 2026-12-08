"""Scrollable list of past transcriptions, newest first, with Copy and Delete."""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from vibescribe.history import Entry, format_time
from vibescribe.ui import theme

PAGE_SIZE = 50  # entries drawn at a time; "Show older" draws the next page


def _details(entry: Entry) -> str:
    parts = [format_time(entry.timestamp)]
    if entry.duration >= 1:
        parts.append(f"{round(entry.duration)}s")
    if entry.model:
        parts.append(entry.model)
    return "  ·  ".join(parts)


class HistoryView(ttk.Frame):
    def __init__(
        self,
        parent: tk.Misc,
        font_family: str,
        px: Callable[[float], int],
        on_copy: Callable[[Entry], None],
        on_delete: Callable[[Entry], None],
    ) -> None:
        super().__init__(parent)
        self._font = font_family
        self._px = px
        self._on_copy = on_copy
        self._on_delete = on_delete
        self._entries: list[Entry] = []  # newest first
        self._rows: dict[str, tk.Frame] = {}
        self._text_labels: list[tk.Label] = []
        self._shown = 0
        self._wrap = 400

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._canvas = tk.Canvas(self, bg=theme.BG, bd=0, highlightthickness=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(px(6), 0))
        self._canvas.configure(yscrollcommand=scrollbar.set)

        self._inner = tk.Frame(self._canvas, bg=theme.BG)
        self._window = self._canvas.create_window(0, 0, window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", lambda _e: self._update_scrollregion())
        self._canvas.bind("<Configure>", self._on_resize)

        self._empty = tk.Label(
            self._inner,
            text="Your transcriptions will appear here.",
            bg=theme.BG,
            fg=theme.TEXT_MUTED,
            font=(font_family, 10),
        )
        self._more = ttk.Button(self._inner, text="Show older", command=self._show_more)

        # Scroll with the wheel whenever the pointer is over the list.
        if sys.platform.startswith("linux"):
            self.bind_all("<Button-4>", lambda e: self._scroll(e, -1), add="+")
            self.bind_all("<Button-5>", lambda e: self._scroll(e, 1), add="+")
        else:
            self.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self._refresh_empty()

    # --- public ------------------------------------------------------------

    def set_entries(self, entries_oldest_first: list[Entry]) -> None:
        for row in self._rows.values():
            row.destroy()
        self._rows.clear()
        self._text_labels.clear()
        self._entries = list(reversed(entries_oldest_first))
        self._shown = 0
        self._show_more()
        self._canvas.yview_moveto(0)

    def add(self, entry: Entry) -> None:
        self._entries.insert(0, entry)
        first = next(iter(self._rows.values()), None)
        self._rows = {entry.id: self._make_row(entry, before=first), **self._rows}
        self._shown += 1
        self._refresh_empty()
        self._canvas.yview_moveto(0)

    def remove(self, entry_id: str) -> None:
        self._entries = [e for e in self._entries if e.id != entry_id]
        row = self._rows.pop(entry_id, None)
        if row is not None:
            self._text_labels = [lbl for lbl in self._text_labels if lbl.master is not row]
            row.destroy()
            self._shown -= 1
        self._refresh_empty()

    def clear(self) -> None:
        self.set_entries([])

    # --- rows --------------------------------------------------------------

    def _show_more(self) -> None:
        for entry in self._entries[self._shown : self._shown + PAGE_SIZE]:
            self._rows[entry.id] = self._make_row(entry)
        self._shown = len(self._rows)
        self._refresh_empty()

    def _make_row(self, entry: Entry, before: tk.Widget | None = None) -> tk.Frame:
        px, f = self._px, self._font
        row = tk.Frame(self._inner, bg=theme.SURFACE, padx=px(12), pady=px(8))
        pack = {"fill": "x", "pady": (0, px(8))}
        if before is not None:
            pack["before"] = before
        row.pack(**pack)

        header = tk.Frame(row, bg=theme.SURFACE)
        header.pack(fill="x")
        tk.Label(
            header, text=_details(entry), bg=theme.SURFACE, fg=theme.TEXT_MUTED, font=(f, 9)
        ).pack(side="left")
        delete = self._link(header, "Delete", lambda: self._on_delete(entry))
        delete.pack(side="right")
        copy = self._link(header, "Copy", lambda: None)
        copy.configure(cursor="hand2")
        copy.bind("<Button-1>", lambda _e: self._copy(entry, copy))
        copy.pack(side="right", padx=(0, px(12)))

        text = tk.Label(
            row,
            text=entry.text,
            bg=theme.SURFACE,
            fg=theme.TEXT,
            font=(f, 11),
            justify="left",
            anchor="w",
            wraplength=self._wrap,
        )
        text.pack(fill="x", pady=(px(4), 0))
        self._text_labels.append(text)
        return row

    def _link(self, parent: tk.Misc, label: str, command: Callable[[], None]) -> tk.Label:
        link = tk.Label(
            parent,
            text=label,
            bg=theme.SURFACE,
            fg=theme.TEXT_MUTED,
            font=(self._font, 9),
            cursor="hand2",
        )
        link.bind("<Enter>", lambda _e: link.configure(fg=theme.ACCENT))
        link.bind("<Leave>", lambda _e: link.configure(fg=theme.TEXT_MUTED))
        link.bind("<Button-1>", lambda _e: command())
        return link

    def _copy(self, entry: Entry, link: tk.Label) -> None:
        self._on_copy(entry)
        link.configure(text="Copied")
        link.after(1200, lambda: link.winfo_exists() and link.configure(text="Copy"))

    def _refresh_empty(self) -> None:
        if self._entries:
            self._empty.pack_forget()
        else:
            self._empty.pack(pady=self._px(24))
        if self._shown < len(self._entries):
            self._more.pack_forget()
            self._more.pack(pady=(0, self._px(8)))
        else:
            self._more.pack_forget()

    # --- layout and scrolling ----------------------------------------------

    def _update_scrollregion(self) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_resize(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._window, width=event.width)
        wrap = max(100, event.width - self._px(24) - 4)
        if wrap != self._wrap:
            self._wrap = wrap
            for label in self._text_labels:
                label.configure(wraplength=wrap)

    def _is_over_list(self, event: tk.Event) -> bool:
        widget = self.winfo_containing(event.x_root, event.y_root)
        return widget is not None and str(widget).startswith(str(self._canvas))

    def _scroll(self, event: tk.Event, units: int) -> None:
        if not self._is_over_list(event):
            return
        if self._inner.winfo_height() <= self._canvas.winfo_height():
            return  # everything fits; don't let the list drift
        self._canvas.yview_scroll(units, "units")

    def _on_wheel(self, event: tk.Event) -> None:
        if sys.platform == "darwin":
            units = -event.delta
        else:
            units = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        self._scroll(event, units)
