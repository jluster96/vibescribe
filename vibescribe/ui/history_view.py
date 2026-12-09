"""The Transcriptions list: newest first, grouped by day, searchable.

Each transcription is a card. Its Copy and Delete buttons (and Rename speakers
and Export, on a call) show while the pointer is over it or it has keyboard
focus. With a card focused, Up and Down move between cards, C or Enter copies,
R renames a call's speakers, E exports a call, and Delete removes it. A call
shows its first lines until it's expanded.
"""

from __future__ import annotations

import sys
import time
import tkinter as tk
from collections.abc import Callable

from PIL import ImageTk

from vibescribe.history import Entry, call_preview, day_label, describe
from vibescribe.ui import icons, theme
from vibescribe.ui.widgets import Pill, SearchBox, TextButton, ThinScrollbar

PAGE_SIZE = 50  # cards drawn at a time; "Show older" draws the next page
COPIED_MS = 1200


class _CardImages:
    """Icon images shared by every card."""

    def __init__(self, px: Callable[[float], int]) -> None:
        size = px(15)
        self.button = (px(30), px(28))
        self.copy = ImageTk.PhotoImage(icons.icon("copy", size, "#c4c4c4"))
        self.trash = ImageTk.PhotoImage(icons.icon("trash", size, "#c4c4c4"))
        self.export = ImageTk.PhotoImage(icons.icon("download", size, "#c4c4c4"))
        self.rename = ImageTk.PhotoImage(icons.icon("people", size, "#c4c4c4"))
        self.check = ImageTk.PhotoImage(icons.icon("check", size, theme.LINK))
        self.hover = ImageTk.PhotoImage(
            icons.rounded_rect(*self.button, px(6), theme.SURFACE_HOVER)
        )


class Card(tk.Canvas):
    def __init__(
        self,
        parent: tk.Misc,
        entry: Entry,
        fonts: theme.Fonts,
        px: Callable[[float], int],
        images: _CardImages,
        on_copy: Callable[[Entry], None],
        on_delete: Callable[[Entry], None],
        on_export: Callable[[Entry], None],
        on_focus: Callable[[Card], None],
        on_move: Callable[[Card, int], None],
        on_rename: Callable[[Entry], None] = lambda _e: None,
    ) -> None:
        super().__init__(parent, bg=theme.BG, bd=0, highlightthickness=0, takefocus=1, height=1)
        self.entry = entry
        self._px = px
        self._images = images
        self._on_copy = on_copy
        self._on_delete = on_delete
        self._on_export = on_export
        self._on_rename = on_rename
        self._expanded = False
        self._preview, self._hidden_lines = (
            call_preview(entry.text) if entry.is_call else (entry.text, 0)
        )
        self._hover = False
        self._focused = False
        self._width = 0
        self._height = 0
        self._bg_photo: ImageTk.PhotoImage | None = None
        self._copied_job: str | None = None

        self._bg = self.create_image(0, 0, anchor="nw")
        self._meta = self.create_text(
            0, 0, text=describe(entry), font=fonts.small, fill="#9e9e9e", anchor="w"
        )
        self._text = self.create_text(
            0, 0, text=self._preview, font=fonts.body, fill=theme.TEXT, anchor="nw"
        )
        # "Show all": expands a long call transcript in place.
        self._more = self.create_text(
            0, 0, text="", font=fonts.small, fill=theme.LINK, anchor="nw", tags=("more",)
        )
        self.tag_bind("more", "<Button-1>", lambda _e: self.toggle_expanded())
        self.tag_bind("more", "<Enter>", lambda _e: self.configure(cursor="hand2"))
        self.tag_bind("more", "<Leave>", lambda _e: self.configure(cursor=""))
        self._buttons = {}
        actions = [("copy", images.copy), ("delete", images.trash)]
        if entry.is_call:
            actions[:0] = [("rename", images.rename), ("export", images.export)]
        for name, image in actions:
            hover = self.create_image(
                0, 0, image=images.hover, anchor="nw", state="hidden", tags=(name, "action")
            )
            glyph = self.create_image(0, 0, image=image, anchor="center", tags=(name, "action"))
            self._buttons[name] = (hover, glyph)
            self.tag_bind(name, "<Enter>", lambda _e, h=hover: self._hover_button(h, True))
            self.tag_bind(name, "<Leave>", lambda _e, h=hover: self._hover_button(h, False))
            self.tag_bind(name, "<Button-1>", lambda _e, n=name: self._press(n))

        self.bind("<Enter>", lambda _e: self._set(hover=True))
        self.bind("<Leave>", lambda _e: self._set(hover=False))
        self.bind("<FocusIn>", lambda _e: (self._set(focused=True), on_focus(self)))
        self.bind("<FocusOut>", lambda _e: self._set(focused=False))
        for key in ("<Delete>", "<BackSpace>"):
            self.bind(key, lambda _e: self._press("delete"))
        for key in ("c", "<Control-c>", "<Command-c>", "<Return>"):
            try:
                self.bind(key, lambda _e: self._press("copy"))
            except tk.TclError:  # <Command-…> exists only on macOS
                pass
        if entry.is_call:
            self.bind("e", lambda _e: self._press("export"))
            self.bind("r", lambda _e: self._press("rename"))
            self.bind("<space>", lambda _e: self.toggle_expanded())
        self.bind("<Up>", lambda _e: on_move(self, -1))
        self.bind("<Down>", lambda _e: on_move(self, 1))
        self._show_actions()

    # --- layout --------------------------------------------------------------

    def toggle_expanded(self) -> None:
        if not self._hidden_lines:
            return
        self._expanded = not self._expanded
        self.itemconfigure(self._text, text=self.entry.text if self._expanded else self._preview)
        self.layout(self._width, force=True)

    def layout(self, width: int, force: bool = False) -> None:
        if (width == self._width and not force) or width < 40:
            return
        px = self._px
        self._width = width
        left, right, top = px(14), px(12), px(10)
        bw, bh = self._images.button
        self.coords(self._meta, left, top + bh / 2)
        x = width - right + px(4)
        for name in ("delete", "copy", "export", "rename"):
            if name not in self._buttons:
                continue
            hover, glyph = self._buttons[name]
            x -= bw
            self.coords(hover, x, top)
            self.coords(glyph, x + bw / 2, top + bh / 2)
            x -= px(2)
        self.itemconfigure(self._text, width=width - left - right)
        self.coords(self._text, left, top + bh + px(4))
        bottom = self.bbox(self._text)[3]
        if self._hidden_lines:
            lines = self._hidden_lines
            more = "Show less" if self._expanded else f"Show all ({lines} more lines)"
            self.itemconfigure(self._more, text=more, state="normal")
            self.coords(self._more, left, bottom + px(6))
            bottom = self.bbox(self._more)[3]
        else:
            self.itemconfigure(self._more, state="hidden")
        self._height = bottom + px(12)
        self.configure(height=self._height)
        self._paint()

    def _paint(self) -> None:
        if not self._width:
            return
        fill = theme.CARD_HOVER if self._hover else theme.CARD
        outline = theme.ACCENT if self._focused else None
        img = icons.rounded_rect(self._width, self._height, self._px(theme.RADIUS), fill, outline)
        self._bg_photo = ImageTk.PhotoImage(img)
        self.itemconfigure(self._bg, image=self._bg_photo)

    # --- state ---------------------------------------------------------------

    def _set(self, hover: bool | None = None, focused: bool | None = None) -> None:
        if hover is not None:
            self._hover = hover
        if focused is not None:
            self._focused = focused
        self._paint()
        self._show_actions()

    def _show_actions(self) -> None:
        visible = self._hover or self._focused
        for hover, glyph in self._buttons.values():
            self.itemconfigure(glyph, state="normal" if visible else "hidden")
            if not visible:
                self.itemconfigure(hover, state="hidden")
        self.configure(cursor="")

    def _hover_button(self, hover_item: int, on: bool) -> None:
        self.itemconfigure(hover_item, state="normal" if on else "hidden")
        self.configure(cursor="hand2" if on else "")

    def _press(self, name: str) -> None:
        if name == "copy":
            self._on_copy(self.entry)
            self._show_copied()
        elif name == "export":
            self._on_export(self.entry)
        elif name == "rename":
            self._on_rename(self.entry)
        else:
            self._on_delete(self.entry)

    def _show_copied(self) -> None:
        _hover, glyph = self._buttons["copy"]
        self.itemconfigure(glyph, image=self._images.check)
        if self._copied_job is not None:
            self.after_cancel(self._copied_job)

        def restore() -> None:
            self._copied_job = None
            if self.winfo_exists():
                self.itemconfigure(glyph, image=self._images.copy)

        self._copied_job = self.after(COPIED_MS, restore)


class HistoryView(tk.Frame):
    def __init__(
        self,
        parent: tk.Misc,
        fonts: theme.Fonts,
        px: Callable[[float], int],
        on_copy: Callable[[Entry], None],
        on_delete: Callable[[Entry], None],
        on_clear: Callable[[], None],
        on_export: Callable[[Entry], None] = lambda _e: None,
        on_rename: Callable[[Entry], None] = lambda _e: None,
    ) -> None:
        super().__init__(parent, bg=theme.BG)
        self._fonts = fonts
        self._px = px
        self._on_copy = on_copy
        self._on_delete = on_delete
        self._on_export = on_export
        self._on_rename = on_rename
        self._entries: list[Entry] = []  # newest first
        self._cards: dict[str, Card] = {}
        self._extras: list[tk.Widget] = []  # day headings, drawn fresh each time
        self._limit = PAGE_SIZE
        self._query = ""
        self._width = 0
        self._images = _CardImages(px)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_header(on_clear)

        body = tk.Frame(self, bg=theme.BG)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self._body = body
        self._canvas = tk.Canvas(body, bg=theme.BG, bd=0, highlightthickness=0, takefocus=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._scrollbar = ThinScrollbar(body, self._canvas.yview, px(8), theme.BG)
        # The same gap between the cards and the scrollbar, whether it shows or not.
        self._scrollbar.grid(row=0, column=1, sticky="ns", padx=(px(4), 0))
        self._canvas.configure(yscrollcommand=self._scrollbar.set)

        self._inner = tk.Frame(self._canvas, bg=theme.BG)
        self._window = self._canvas.create_window(0, 0, window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", lambda _e: self._update_scrollregion())
        self._canvas.bind("<Configure>", self._on_resize)

        self._empty = tk.Label(
            self._inner, bg=theme.BG, fg=theme.TEXT_FAINT, font=fonts.label, pady=px(32)
        )
        self._more = TextButton(self._inner, "Show older", self._show_more, fonts.label, theme.BG)

        # Scroll with the wheel whenever the pointer is over the list.
        if sys.platform.startswith("linux"):
            self.bind_all("<Button-4>", lambda e: self._scroll(e, -1), add="+")
            self.bind_all("<Button-5>", lambda e: self._scroll(e, 1), add="+")
        else:
            self.bind_all("<MouseWheel>", self._on_wheel, add="+")
        # The scrollbar shows only while the pointer is over the list.
        self.bind_all("<Motion>", lambda _e: self._update_scrollbar(), add="+")
        self.winfo_toplevel().bind(
            "<Leave>", lambda _e: self.after(50, self._update_scrollbar), add="+"
        )

    def _build_header(self, on_clear: Callable[[], None]) -> None:
        px, fonts = self._px, self._fonts
        header = tk.Frame(self, bg=theme.BG)
        header.grid(row=0, column=0, sticky="ew", pady=(0, px(8)))
        tk.Label(
            header, text="Transcriptions", font=fonts.heading, bg=theme.BG, fg=theme.TEXT_STRONG
        ).pack(side="left")
        self._count = Pill(
            header, "0", fonts.tiny, theme.BG, "#2c2c2c", "#bdbdbd", padx=px(8), pady=px(1)
        )
        self._count.pack(side="left", padx=(px(10), 0))
        # Right to left: Clear all lines up with the right edge of the cards.
        TextButton(header, "Clear all", on_clear, fonts.label, theme.BG).pack(
            side="right", padx=(px(8), px(10))
        )
        self.search = SearchBox(
            header,
            px(200),
            px(32),
            fonts.label,
            theme.BG,
            self._on_search,
            radius=px(theme.RADIUS) - px(2),
        )
        self.search.pack(side="right")

    # --- public ------------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self._entries)

    def set_entries(self, entries_oldest_first: list[Entry]) -> None:
        self._entries = list(reversed(entries_oldest_first))
        self._limit = PAGE_SIZE
        self._render()
        self._canvas.yview_moveto(0)

    def add(self, entry: Entry) -> None:
        self._entries.insert(0, entry)
        self._limit += 1
        self._render()
        self._canvas.yview_moveto(0)

    def remove(self, entry_id: str) -> None:
        index = next((i for i, e in enumerate(self._entries) if e.id == entry_id), None)
        if index is None:
            return
        del self._entries[index]
        card = self._cards.get(entry_id)
        had_focus = card is not None and self.focus_get() is card
        # Its place among the cards on screen, which a search may have filtered.
        shown = self._ordered_cards()
        position = shown.index(card) if card in shown else 0
        self._render()
        if had_focus:
            self._focus_index(position)

    def replace(self, entry: Entry) -> None:
        """Show a changed entry (the same id) in place, e.g. after renaming speakers."""
        index = next((i for i, e in enumerate(self._entries) if e.id == entry.id), None)
        if index is None:
            return
        self._entries[index] = entry
        card = self._cards.pop(entry.id, None)
        had_focus = card is not None and self.focus_get() is card
        if card is not None:
            card.destroy()
        self._render()
        new = self._cards.get(entry.id)
        if had_focus and new is not None:
            new.focus_set()

    def restore(self, entry: Entry) -> None:
        """Put back an entry removed a moment ago (Undo)."""
        if any(e.id == entry.id for e in self._entries):
            return
        self._entries.append(entry)
        self._entries.sort(key=lambda e: e.timestamp, reverse=True)
        self._render()

    def clear(self) -> None:
        self.search.clear()
        self.set_entries([])

    # --- drawing -------------------------------------------------------------

    def _visible(self) -> tuple[list[Entry], int]:
        """The entries to draw, and how many match the search in all."""
        q = self._query.strip().lower()
        matches = [e for e in self._entries if q in e.text.lower()] if q else self._entries
        return matches[: self._limit], len(matches)

    def _render(self) -> None:
        px = self._px
        shown, total = self._visible()
        for widget in self._inner.pack_slaves():
            widget.pack_forget()
        for widget in self._extras:
            widget.destroy()
        self._extras.clear()

        keep = {e.id for e in shown}
        for entry_id in [i for i in self._cards if i not in keep]:
            self._cards.pop(entry_id).destroy()

        now = time.time()
        previous = None
        for entry in shown:
            label = day_label(entry.timestamp, now)
            if label != previous:
                heading = tk.Label(
                    self._inner,
                    text=label.upper(),
                    font=self._fonts.group,
                    bg=theme.BG,
                    fg=theme.TEXT_FAINT,
                    anchor="w",
                )
                top = 0 if previous is None else px(10)
                heading.pack(fill="x", padx=px(2), pady=(top, px(6)))
                self._extras.append(heading)
                previous = label
            card = self._cards.get(entry.id)
            if card is None:
                card = self._make_card(entry)
            card.pack(fill="x", pady=(0, px(6)))

        if not shown:
            if self._query.strip():
                self._empty.configure(text=f"No transcriptions match “{self._query.strip()}”")
            else:
                self._empty.configure(text="Your transcriptions will appear here.")
            self._empty.pack(fill="x")
        if total > len(shown):
            self._more.pack(pady=(px(2), px(8)))
        self._count.set_text(str(total))
        self._update_scrollregion()

    def _make_card(self, entry: Entry) -> Card:
        card = Card(
            self._inner,
            entry,
            self._fonts,
            self._px,
            self._images,
            on_copy=self._on_copy,
            on_delete=self._on_delete,
            on_export=self._on_export,
            on_rename=self._on_rename,
            on_focus=self._see,
            on_move=self._move_focus,
        )
        if self._width:
            card.layout(self._width)
        self._cards[entry.id] = card
        return card

    def _show_more(self) -> None:
        self._limit += PAGE_SIZE
        self._render()

    def _on_search(self, query: str) -> None:
        self._query = query
        self._limit = PAGE_SIZE
        self._render()
        self._canvas.yview_moveto(0)

    # --- keyboard ----------------------------------------------------------

    def _ordered_cards(self) -> list[Card]:
        return [w for w in self._inner.pack_slaves() if isinstance(w, Card)]

    def _move_focus(self, card: Card, step: int) -> None:
        cards = self._ordered_cards()
        i = cards.index(card) + step
        if 0 <= i < len(cards):
            cards[i].focus_set()

    def _focus_index(self, index: int) -> None:
        cards = self._ordered_cards()
        if cards:
            cards[min(index, len(cards) - 1)].focus_set()

    def _see(self, card: Card) -> None:
        """Scroll so a focused card is in view."""
        self.update_idletasks()
        total = max(1, self._inner.winfo_height())
        view = self._canvas.winfo_height()
        top, bottom = card.winfo_y(), card.winfo_y() + card.winfo_height()
        first = self._canvas.canvasy(0)
        if top < first:
            self._canvas.yview_moveto(top / total)
        elif bottom > first + view:
            self._canvas.yview_moveto((bottom - view) / total)

    # --- layout and scrolling ----------------------------------------------

    def _update_scrollregion(self) -> None:
        self._canvas.configure(scrollregion=(0, 0, self._width, self._inner.winfo_reqheight()))

    def _on_resize(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._window, width=event.width)
        if event.width != self._width:
            self._width = event.width
            for card in self._cards.values():
                card.layout(event.width)
        self._update_scrollregion()

    def _update_scrollbar(self) -> None:
        try:
            x, y = self.winfo_pointerxy()
            bx, by = self._body.winfo_rootx(), self._body.winfo_rooty()
            inside = (
                bx <= x < bx + self._body.winfo_width() and by <= y < by + self._body.winfo_height()
            )
        except tk.TclError:
            return
        self._scrollbar.set_visible(inside)

    def _is_over_list(self, event: tk.Event) -> bool:
        widget = self.winfo_containing(event.x_root, event.y_root)
        return widget is not None and str(widget).startswith(str(self._canvas))

    def _scroll(self, event: tk.Event, units: int) -> None:
        if not self._is_over_list(event):
            return
        if self._inner.winfo_reqheight() <= self._canvas.winfo_height():
            return  # everything fits; don't let the list drift
        self._canvas.yview_scroll(units, "units")

    def _on_wheel(self, event: tk.Event) -> None:
        if sys.platform == "darwin":
            units = -event.delta
        else:
            units = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        self._scroll(event, units)
