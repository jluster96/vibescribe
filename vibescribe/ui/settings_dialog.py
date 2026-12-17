"""Settings window. Every change applies and saves immediately.

A sidebar on the left lists the sections; the one picked is shown on the
right. The window keeps one size, the size of its tallest section, so it
doesn't jump when switching sections.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

from vibescribe import audio, cloud, downloads, engines, gpu_options, model_files, startup
from vibescribe.engines import local_whisper, whisper_cpp
from vibescribe.hotkeys import PAUSE_STOP_SECONDS, display_hotkey
from vibescribe.models import LANGUAGES, MODELS, Model
from vibescribe.paths import visible_app_data_dir
from vibescribe.settings import Settings
from vibescribe.ui import theme
from vibescribe.ui.widgets import IconButton, SidebarItem, ToggleSwitch

if TYPE_CHECKING:
    from vibescribe.ui.main_window import MainWindow

DEFAULT_MICROPHONE = "Default microphone"
DEFAULT_SPEAKERS = "Default speakers"
CUSTOM_PROVIDER = "Custom"
# Recordings from the microphone started by a tap stop by themselves after this.

SIDEBAR_BG = "#202020"
ROW_BG = theme.CARD
ROW_SELECTED = "#22304a"
HEADER_BG = "#202020"

# id, name, hint. The Model section's hint says what's picked (see model_hint).
SECTIONS = (
    ("general", "General", "Paste, startup, history"),
    ("recording", "Recording", "Hotkey and devices"),
    ("calls", "Calls", "Speakers on calls"),
    ("transcription", "Transcription", "Engine and language"),
    ("model", "Model", ""),
)


def section_ids(speakers: bool) -> list[str]:
    """The sections this computer shows: Calls only where speakers can be recorded."""
    return [s for s, _, _ in SECTIONS if s != "calls" or speakers]


def gpu_status(engine_status: str, downloading: float | None, note: str | None, thing: str) -> str:
    """The line under the GPU switch: the download's progress, why the GPU is off, or
    what the model runs on. ``thing`` is what's downloaded: "NVIDIA's GPU libraries"."""
    if downloading is not None:
        return f"Downloading {thing}… {round(downloading * 100)}%"
    return note or engine_status


def model_hint(settings: Settings, gpu: bool) -> str:
    """The Model section's hint: "base · GPU", "small · CPU", "base" (macOS) or "Cloud API"."""
    kind = engines.engine_class(settings.engine)
    if kind is None or not kind.local:
        return "Cloud API"
    if not gpu:
        return settings.model
    return f"{settings.model} · {'GPU' if settings.use_gpu else 'CPU'}"


def model_status(downloaded: bool, selected: bool, downloading: bool) -> str:
    """The "On this computer" column for a model."""
    if downloaded:
        return "In use" if selected else "Downloaded"
    if selected:
        return "Downloading…" if downloading else "Downloads when used"
    return "Not downloaded"


def open_folder(path: Path) -> None:
    """Open a folder in Explorer / Finder / the file manager."""
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class _ModelRow:
    """One model in the picker: a radio button, its sizes, and whether it's downloaded."""

    def __init__(self, dialog: SettingsDialog, parent: tk.Misc, model: Model, row: int) -> None:
        self.dialog = dialog
        self.model = model
        px = dialog.px
        self.frame = tk.Frame(parent, bg=ROW_BG, padx=px(14), pady=px(6))
        self.frame.grid(row=row, column=0, sticky="ew", pady=(1, 0))
        dialog.model_columns(self.frame)

        name = tk.Frame(self.frame, bg=ROW_BG)
        name.grid(row=0, column=0, sticky="w")
        self.radio = ttk.Radiobutton(
            name,
            text=model.name,
            value=model.name,
            variable=dialog.model_var,
            command=dialog._on_model,
            style="Model.TRadiobutton",
        )
        self.radio.grid(row=0, column=0, sticky="w")
        self.desc = tk.Label(
            name, text=model.description, bg=ROW_BG, fg=theme.TEXT_MUTED, font=dialog.small_font
        )
        self.desc.grid(row=1, column=0, sticky="w", padx=(px(26), 0))

        label = {"bg": ROW_BG, "fg": "#d4d4d4", "font": dialog.body_font, "anchor": "w"}
        size = model_files.format_size(model.download_mb * 1_000_000)
        self.cells = [name, self.desc, tk.Label(self.frame, text=size, **label)]
        self.cells[-1].grid(row=0, column=1, sticky="w")
        if dialog.gpu_memory:
            self.cells.append(tk.Label(self.frame, text=f"~{model.gpu_gb:g} GB", **label))
            self.cells[-1].grid(row=0, column=2, sticky="w")

        status = tk.Frame(self.frame, bg=ROW_BG)
        status.grid(row=0, column=3, sticky="w")
        self.cells.append(status)
        self.status = tk.Label(status, bg=ROW_BG, font=dialog.body_font)
        self.status.pack(side="left")
        self.delete = IconButton(
            status,
            "trash",
            px(30),
            self._on_delete,
            bg=ROW_BG,
            variant="outline",
            icon_size=px(15),
            tooltip=f"Delete the {model.name} model",
            tooltip_font=dialog.app.fonts.small,
            radius=px(8),
        )
        for widget in (self.frame, name, self.desc, *self.cells[2:]):
            widget.bind("<Button-1>", lambda _e: self._pick(), add="+")

    def _pick(self) -> None:
        if self.dialog.model_var.get() != self.model.name:
            self.dialog.model_var.set(self.model.name)
            self.dialog._on_model()

    def refresh(self, downloaded: bool, selected: bool, downloading: bool) -> None:
        bg = ROW_SELECTED if selected else ROW_BG
        style = "ModelOn.TRadiobutton" if selected else "Model.TRadiobutton"
        self.radio.configure(style=style)
        for widget in (self.frame, self.desc, *self.cells):
            widget.configure(bg=bg)
        self.radio.master.configure(bg=bg)
        self.status.configure(
            text=model_status(downloaded, selected, downloading),
            bg=bg,
            fg="#7dd3a0" if downloaded and not selected else theme.TEXT_FAINT,
        )
        if downloaded and not selected:
            self.delete.pack(side="left", padx=(self.dialog.px(8), 0))
        else:
            self.delete.pack_forget()

    def _on_delete(self) -> None:
        self.dialog._delete_model(self.model)


class SettingsDialog:
    def __init__(self, app: MainWindow) -> None:
        self.app = app
        self.px = app._px
        # The GPU switch: NVIDIA's, Apple Silicon's, or none (an Intel Mac).
        self.gpu_option = app.gpu
        self.gpu = self.gpu_option is not None
        # Graphics memory per model, for NVIDIA cards. A Mac's GPU shares the memory.
        self.gpu_memory = self.gpu_option is gpu_options.NVIDIA
        self.win = tk.Toplevel(app.root)
        # Hidden while it's built, measured and centered, so it appears once, in place.
        self.win.withdraw()
        self.win.title("VibeScribe Settings")
        self.win.configure(bg=theme.BG)
        self.win.transient(app.root)
        self.win.resizable(False, False)
        app.set_window_icon(self.win)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.bind("<Escape>", lambda _e: self._on_escape())
        self._capturing = False
        self._capture_ended = 0.0

        family = app.font_family
        self.body_font = (family, 10)
        self.small_font = (family, 9)
        style = ttk.Style(self.win)
        style.configure("Heading.TLabel", font=(family, 13, "bold"), foreground=theme.TEXT_STRONG)
        for name, bg in (("Model.TRadiobutton", ROW_BG), ("ModelOn.TRadiobutton", ROW_SELECTED)):
            style.configure(name, background=bg, font=(family, 10, "bold"))
            style.map(name, background=[("active", bg)])
        self.wrap = self.px(540)

        # Sidebar | separator | the section shown.
        self.sidebar = tk.Frame(self.win, bg=SIDEBAR_BG, padx=self.px(10), pady=self.px(16))
        self.sidebar.pack(side="left", fill="y")
        tk.Frame(self.win, bg=theme.PANEL_BORDER, width=1).pack(side="left", fill="y")
        self.content = ttk.Frame(self.win, padding=(self.px(28), self.px(22)))
        self.content.pack(side="left", fill="both", expand=True)
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)

        self.sections: dict[str, ttk.Frame] = {}
        self.items: dict[str, SidebarItem] = {}
        builders = {
            "general": self._build_general,
            "recording": self._build_recording,
            "calls": self._build_calls,
            "transcription": self._build_transcription,
            "model": self._build_model,
        }
        hints = {sid: hint for sid, _, hint in SECTIONS}
        names = {sid: name for sid, name, _ in SECTIONS}
        self.order = section_ids(app.speakers_supported)
        for sid in self.order:
            item = SidebarItem(
                self.sidebar,
                names[sid],
                hints[sid],
                lambda sid=sid: self.show_section(sid),
                width=self.px(180),
                height=self.px(48),
                font=(family, 10),
                hint_font=(family, 8),
                bg=SIDEBAR_BG,
                radius=self.px(8),
            )
            item.pack(pady=(0, self.px(2)))
            item.bind("<Up>", lambda _e, sid=sid: self._step(sid, -1))
            item.bind("<Down>", lambda _e, sid=sid: self._step(sid, 1))
            self.items[sid] = item
        for sid in self.order:
            frame = ttk.Frame(self.content)
            frame.columnconfigure(1, weight=1)
            self.sections[sid] = frame
            builders[sid](frame)

        self._refresh_models()
        self._refresh_key_status()
        self.refresh_engine_status()
        self._show_engine_options()
        self._refresh_mode()
        self._fix_size()
        self.show_section(app.settings_section if app.settings_section in self.order else "general")
        self._center()
        # Not modal: every change applies at once, and the main window stays usable
        # (recording, history) while it's open, say during a long download.
        self.win.deiconify()
        self.items[self.current].focus_set()

    # --- layout helpers ---------------------------------------------------

    def _heading(self, frame: ttk.Frame, text: str) -> int:
        ttk.Label(frame, text=text, style="Heading.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, self.px(10))
        )
        return 1

    def _note(self, frame: tk.Misc, text: str, row: int, column: int = 1, **grid) -> ttk.Label:
        label = ttk.Label(
            frame, text=text, style="Muted.TLabel", wraplength=self.wrap - self.px(140)
        )
        label.configure(justify="left")
        grid = {"columnspan": 2, "sticky": "w", **grid}
        label.grid(row=row, column=column, **grid)
        return label

    def _switch(self, frame: tk.Misc, text: str, value: bool, command, row: int, **grid):  # noqa: ANN001, ANN201
        switch = ToggleSwitch(frame, text, value=value, command=command, font=self.body_font)
        switch.grid(row=row, column=0, columnspan=3, sticky="w", **{"pady": 4, **grid})
        return switch

    def _field(self, frame: tk.Misc, label: str, widget: tk.Widget, row: int, extra=None) -> None:  # noqa: ANN001
        ttk.Label(frame, text=label).grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, self.px(12))
        )
        widget.grid(row=row, column=1, sticky="ew", pady=4)
        if extra is not None:
            extra.grid(row=row, column=2, sticky="w", pady=4, padx=(self.px(8), 0))

    def _label_column(self, frame: tk.Misc) -> None:
        frame.columnconfigure(0, minsize=self.px(130))

    def model_columns(self, frame: tk.Misc) -> None:
        """The model table's columns, the same in its header and every row."""
        px = self.px
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, minsize=px(84))
        frame.columnconfigure(2, minsize=px(96) if self.gpu_memory else 0)
        frame.columnconfigure(3, minsize=px(160))

    # --- sections ---------------------------------------------------------

    def _build_general(self, f: ttk.Frame) -> None:
        s = self.app.settings
        row = self._heading(f, "General")
        self._switch(
            f, "Paste transcription into the active app", s.auto_paste, self._on_auto_paste, row
        )
        self._switch(
            f,
            "Put back what was on the clipboard after pasting",
            s.restore_clipboard,
            self._on_restore_clipboard,
            row + 1,
        )
        self.history_switch = self._switch(
            f,
            "Keep transcription history on this computer",
            s.save_history,
            self._on_save_history,
            row + 2,
        )
        row += 3
        self.startup_switch = None
        if startup.is_supported():
            self.startup_switch = self._switch(
                f, "Start VibeScribe when I log in", startup.is_enabled(), self._on_startup, row
            )
            row += 1

        ttk.Separator(f).grid(row=row, column=0, columnspan=3, sticky="ew", pady=self.px(12))
        row += 1
        self._label_column(f)
        data_dir = visible_app_data_dir()
        ttk.Label(f, text="Data folder").grid(row=row, column=0, sticky="w", padx=(0, 12))
        ttk.Label(f, text=str(data_dir), style="Muted.TLabel", wraplength=self.px(320)).grid(
            row=row, column=1, sticky="w", pady=4
        )
        ttk.Button(f, text="Open", command=lambda: open_folder(data_dir)).grid(
            row=row, column=2, sticky="e", padx=(self.px(8), 0)
        )

    def _build_recording(self, f: ttk.Frame) -> None:
        s, app = self.app.settings, self.app
        row = self._heading(f, "Recording")
        self._label_column(f)
        self.hotkey_var = tk.StringVar(value=display_hotkey(s.hotkey))
        self.hotkey_button = ttk.Button(f, text="Change", command=self._toggle_capture)
        self._field(
            f,
            "Push-to-talk key",
            ttk.Entry(f, textvariable=self.hotkey_var, state="readonly", width=24),
            row,
            self.hotkey_button,
        )
        self.hotkey_note = self._note(f, "", row + 1)
        row += 2

        self.toggle_switch = self._switch(
            f,
            "Tap the key to start and stop",
            s.toggle_mode,
            self._on_toggle_mode,
            row,
            pady=(self.px(12), 4),
        )
        self._note(
            f,
            "Holding it still records until you let go. A tapped dictation stops by itself "
            f"after {PAUSE_STOP_SECONDS:.0f} seconds without speech, in case you forget it.",
            row + 1,
        )
        self.live_switch = self._switch(
            f,
            "Type the text while I speak (experimental)",
            s.live_typing,
            lambda value: self._update(live_typing=value),
            row + 2,
            pady=(self.px(8), 4),
        )
        self._note(
            f,
            "With tapping on, each part is typed into the app as soon as it's transcribed, "
            "without using the clipboard. Cancelling can't take back what's already typed. "
            "Calls are never typed. Still being tuned: punctuation between parts may be off.",
            row + 3,
        )
        row += 4

        def device_row(label, default, names, saved, on_change, row):  # noqa: ANN001, ANN202
            var = tk.StringVar(value=saved if saved in names else default)
            if not names:
                # Nothing to choose between (a Mac's one system audio source): plain text.
                self._field(f, label, ttk.Label(f, text=default), row)
                return var
            box = ttk.Combobox(
                f, textvariable=var, values=[default, *names], state="readonly", width=36
            )
            box.bind("<<ComboboxSelected>>", lambda _e: on_change())
            self._field(f, label, box, row)
            box.grid_configure(columnspan=2)  # device names can be long
            return var

        ttk.Frame(f, height=self.px(8)).grid(row=row, column=0)
        self.mic_var = device_row(
            "Microphone",
            DEFAULT_MICROPHONE,
            [d.name for d in app.microphones()],
            s.mic_device_name,
            self._on_microphone,
            row + 1,
        )
        switching = (
            "Switch between Mic, Speaker and Call in the main window or on the floating pill."
        )
        if app.speakers_supported:
            mac = sys.platform == "darwin"
            self.speaker_var = device_row(
                "Speaker",
                audio.MAC_SYSTEM_AUDIO if mac else DEFAULT_SPEAKERS,
                [d.name for d in app.speakers()],
                s.speaker_device_name,
                self._on_speaker,
                row + 2,
            )
            if mac:
                explain = (
                    "Speaker records everything the Mac plays except VibeScribe itself. "
                    "Allow System Audio Recording in System Settings > Privacy & Security > "
                    "Screen & System Audio Recording."
                )
            else:
                explain = (
                    "Default speakers follows the output Windows is using when a recording starts."
                )
            self._note(f, f"{explain} {switching}", row + 3)
        elif sys.platform == "darwin":
            self._note(
                f,
                "Recording what the Mac plays needs macOS 14.2 or later, or a device or app "
                "that passes it to VibeScribe as a microphone.",
                row + 2,
            )

    def _build_calls(self, f: ttk.Frame) -> None:
        s = self.app.settings
        row = self._heading(f, "Calls")
        ttk.Label(
            f,
            text=(
                "Call records both: you from the microphone, the others from the speaker. "
                "Use headphones, since sound from speakers reaches the microphone too. "
                "Recording other people may require their consent."
            ),
            style="Muted.TLabel",
            wraplength=self.wrap,
            justify="left",
        ).grid(row=row, column=0, columnspan=3, sticky="w")
        self._switch(
            f,
            "Tell apart the people on the other side of a call",
            s.call_speakers,
            lambda value: self._update(call_speakers=value),
            row + 1,
            pady=(self.px(12), 4),
        )
        ttk.Label(
            f,
            text=(
                "Their turns are labelled Speaker 1, Speaker 2… by voice, on this computer. "
                "Rename them from the call's card. The first call downloads a 26 MB "
                "speaker model."
            ),
            style="Muted.TLabel",
            wraplength=self.wrap - self.px(44),
            justify="left",
        ).grid(row=row + 2, column=0, columnspan=3, sticky="w", padx=(self.px(44), 0))

    def _build_transcription(self, f: ttk.Frame) -> None:
        s = self.app.settings
        row = self._heading(f, "Transcription")
        self._label_column(f)
        self.engine_var = tk.StringVar(value=s.engine)
        engine_frame = ttk.Frame(f)
        for engine in engines.available_engines():
            ttk.Radiobutton(
                engine_frame,
                text=engine.label,
                value=engine.id,
                variable=self.engine_var,
                command=self._on_engine,
            ).pack(side="left", padx=(0, self.px(16)))
        self._field(f, "Engine", engine_frame, row)
        self.engine_note = self._note(f, "", row + 1)

        self.language_var = tk.StringVar(value=LANGUAGES[s.language])
        language_box = ttk.Combobox(
            f, textvariable=self.language_var, values=list(LANGUAGES.values()), state="readonly"
        )
        language_box.bind("<<ComboboxSelected>>", lambda _e: self._on_language())
        self._field(f, "Language", language_box, row + 2)

        self.vocab_var = tk.StringVar(value=s.vocabulary)
        vocab = ttk.Entry(f, textvariable=self.vocab_var)
        vocab.bind("<FocusOut>", lambda _e: self._on_vocabulary())
        vocab.bind("<Return>", lambda _e: self._on_vocabulary())
        self._field(f, "Custom words", vocab, row + 3)
        self._note(f, 'Names or terms to spell correctly, e.g. "PostgreSQL, Kubernetes"', row + 4)

    def _build_model(self, f: ttk.Frame) -> None:
        f.columnconfigure(0, weight=1)
        self.local_frame = ttk.Frame(f)
        self.local_frame.columnconfigure(0, weight=1)
        self.cloud_frame = ttk.Frame(f)
        self.cloud_frame.columnconfigure(1, weight=1)
        self._build_local_model(self.local_frame)
        self._build_cloud_model(self.cloud_frame)

    def _build_local_model(self, f: ttk.Frame) -> None:
        px = self.px
        top = ttk.Frame(f)
        top.grid(row=0, column=0, sticky="ew", pady=(0, px(4)))
        top.columnconfigure(0, weight=1)
        ttk.Label(top, text="Model", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        self.disk_used = ttk.Label(top, style="Muted.TLabel")
        self.disk_used.grid(row=0, column=1, sticky="e")
        link = tk.Label(
            top,
            text="Open folder",
            bg=theme.BG,
            fg=theme.LINK,
            font=(self.app.font_family, 10, "underline"),
            cursor="hand2",
            takefocus=1,
            highlightthickness=1,
            highlightbackground=theme.BG,
            highlightcolor=theme.ACCENT,
        )
        link.grid(row=0, column=2, sticky="e", padx=(px(6), 0))
        link.bind("<Button-1>", lambda _e: open_folder(model_files.models_dir()))
        link.bind("<space>", lambda _e: open_folder(model_files.models_dir()))
        link.bind("<Return>", lambda _e: open_folder(model_files.models_dir()))
        ttk.Label(
            f,
            text="Runs on this computer. Audio never leaves it. "
            "Bigger models are more accurate but slower.",
            style="Muted.TLabel",
            wraplength=self.wrap,
        ).grid(row=1, column=0, sticky="w", pady=(0, px(10)))

        # The table: a 1 px border around a header row and one row per model.
        border = tk.Frame(f, bg=theme.PANEL_BORDER, padx=1, pady=1)
        border.grid(row=2, column=0, sticky="ew")
        border.columnconfigure(0, weight=1)
        header = tk.Frame(border, bg=HEADER_BG, padx=px(14), pady=px(6))
        header.grid(row=0, column=0, sticky="ew")
        self.model_columns(header)
        titles = ["MODEL", "DOWNLOAD", "GPU MEMORY" if self.gpu_memory else "", "ON THIS COMPUTER"]
        for column, title in enumerate(titles):
            tk.Label(
                header, text=title, bg=HEADER_BG, fg=theme.TEXT_FAINT, font=self.small_font
            ).grid(row=0, column=column, sticky="w")
        self.model_var = tk.StringVar(value=self.app.settings.model)
        self.model_rows = [
            _ModelRow(self, border, model, i) for i, model in enumerate(MODELS.values(), 1)
        ]

        self.device_info = ttk.Label(f, style="Muted.TLabel", wraplength=self.wrap - px(52))
        option = self.gpu_option
        if option is not None:
            box = tk.Frame(f, bg=theme.PANEL, padx=px(12), pady=px(10))
            box.grid(row=3, column=0, sticky="ew", pady=(px(12), 0))
            self.gpu_switch = ToggleSwitch(
                box,
                option.switch_label,
                value=self.app.settings.use_gpu or self.app.gpu_download is not None,
                command=self._on_gpu,
                font=self.body_font,
                bg=theme.PANEL,
            )
            self.gpu_switch.grid(row=0, column=0, sticky="w")
            self.device_info = tk.Label(
                box,
                bg=theme.PANEL,
                fg=theme.TEXT_MUTED,
                font=self.body_font,
                wraplength=self.wrap - px(52),
                justify="left",
            )
            self.device_info.grid(row=1, column=0, sticky="w", padx=(px(44), 0))
            buttons = tk.Frame(box, bg=theme.PANEL)
            buttons.grid(row=2, column=0, sticky="w", padx=(px(44), 0))
            self.gpu_download_button = ttk.Button(
                buttons, text=f"Download the {option.short}", command=self._on_download_gpu
            )
            self.gpu_remove_button = ttk.Button(
                buttons, text=f"Remove the {option.short}", command=self._on_remove_gpu
            )

    def _build_cloud_model(self, f: ttk.Frame) -> None:
        s = self.app.settings
        ttk.Label(f, text="Model", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, self.px(10))
        )
        self._label_column(f)
        ttk.Label(
            f,
            text="The engine is set to Cloud API in Transcription, so this section shows the "
            "provider. Recordings are sent to it for transcription and billed to your key.",
            style="Muted.TLabel",
            wraplength=self.wrap,
            justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, self.px(8)))
        self.provider_var = tk.StringVar(value=self._provider_name(s.cloud_base_url))
        provider_box = ttk.Combobox(
            f,
            textvariable=self.provider_var,
            state="readonly",
            values=[p.name for p in cloud.PROVIDERS] + [CUSTOM_PROVIDER],
        )
        provider_box.bind("<<ComboboxSelected>>", lambda _e: self._on_provider())
        self.url_var = tk.StringVar(value=s.cloud_base_url)
        self.cloud_model_var = tk.StringVar(value=s.cloud_model)
        self.key_var = tk.StringVar()
        url_entry = ttk.Entry(f, textvariable=self.url_var)
        cloud_model_entry = ttk.Entry(f, textvariable=self.cloud_model_var)
        for entry in (url_entry, cloud_model_entry):
            entry.bind("<FocusOut>", lambda _e: self._on_cloud_fields())
            entry.bind("<Return>", lambda _e: self._on_cloud_fields())
        key_row = ttk.Frame(f)
        key_row.columnconfigure(0, weight=1)
        ttk.Entry(key_row, textvariable=self.key_var, show="•").grid(row=0, column=0, sticky="ew")
        ttk.Button(key_row, text="Save key", command=self._on_save_key).grid(
            row=0, column=1, padx=(self.px(8), 0)
        )
        rows = [
            ("Provider", provider_box),
            ("API base URL", url_entry),
            ("Model", cloud_model_entry),
            ("API key", key_row),
        ]
        for i, (label, widget) in enumerate(rows, 2):
            self._field(f, label, widget, i)
        self.key_status = ttk.Label(f, style="Muted.TLabel")
        self.key_status.grid(row=len(rows) + 2, column=1, sticky="w")
        ttk.Label(
            f,
            wraplength=self.wrap - self.px(140),
            style="Muted.TLabel",
            text="The key is stored in Windows Credential Manager, not in a file."
            if sys.platform == "win32"
            else "The key is stored in the system keychain, not in a file.",
        ).grid(row=len(rows) + 3, column=1, sticky="w", pady=(self.px(4), 0))

    # --- showing sections -------------------------------------------------

    def _fix_size(self) -> None:
        """Size the content area for the tallest and widest section, both engines' Model."""
        width = height = 0
        local = self._is_local()
        if self.gpu:
            # The tallest the GPU box gets: a two-line note and a button under it.
            self.device_info.configure(text="Running on the CPU. " + "x " * 120)
            self.gpu_download_button.pack(side="left", pady=(self.px(8), 0))
        for sid, frame in self.sections.items():
            variants = [True, False] if sid == "model" else [local]
            for variant in variants:
                if sid == "model":
                    self._show_engine_options(variant)
                frame.grid(row=0, column=0, sticky="nsew")
                frame.update_idletasks()
                width = max(width, frame.winfo_reqwidth())
                height = max(height, frame.winfo_reqheight())
                frame.grid_remove()
        self._show_engine_options()
        if self.gpu:
            self.gpu_download_button.pack_forget()
            self.refresh_engine_status()
        pad_x, pad_y = self.px(28) * 2, self.px(22) * 2
        self.content.configure(width=width + pad_x, height=height + pad_y)
        self.content.pack_propagate(False)
        self.content.grid_propagate(False)

    def show_section(self, sid: str) -> None:
        self.current = sid
        self.app.settings_section = sid  # opens here again, this session
        for other, frame in self.sections.items():
            if other == sid:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_remove()
        for other, item in self.items.items():
            item.set_selected(other == sid)

    def _step(self, sid: str, delta: int) -> str:
        i = self.order.index(sid) + delta
        if 0 <= i < len(self.order):
            target = self.order[i]
            self.show_section(target)
            self.items[target].focus_set()
        return "break"

    def _center(self) -> None:
        self.win.update_idletasks()
        root = self.app.root
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        if root.state() == "normal":
            x = root.winfo_rootx() + (root.winfo_width() - w) // 2
            y = root.winfo_rooty() + (root.winfo_height() - h) // 2
        else:
            x = (root.winfo_screenwidth() - w) // 2
            y = (root.winfo_screenheight() - h) // 2
        self.win.geometry(f"+{max(0, x)}+{max(0, y)}")

    # --- refreshing -------------------------------------------------------

    def _is_local(self) -> bool:
        kind = engines.engine_class(self.engine_var.get())
        return kind is not None and kind.local

    def refresh_engine_status(self) -> None:
        """Say what the local model runs on; called again when the engine's status changes."""
        app = self.app
        status = local_whisper.device_status(app.engine)
        thing = self.gpu_option.thing if self.gpu_option else ""
        self.device_info.configure(text=gpu_status(status, app.gpu_download, app.gpu_note, thing))
        if self.gpu:
            self._refresh_gpu_buttons()
        self._refresh_models()

    def _refresh_gpu_buttons(self) -> None:
        app = self.app
        option = self.gpu_option
        downloading = app.gpu_download is not None
        self.gpu_switch.set_value(app.settings.use_gpu or downloading)
        # On, but on the CPU for want of the download (removed, or a new version).
        engine = app.engine
        missing = (
            app.settings.use_gpu
            and not downloading
            and getattr(engine, "gpu_error", None) == option.missing_error
            and option.hardware()  # no point downloading anything without a GPU
        )
        downloaded = downloads.installed(option.pack)
        px = self.px
        for button, show in (
            (self.gpu_download_button, missing),
            (self.gpu_remove_button, downloaded is not None and not downloading),
        ):
            if show:
                button.pack(side="left", padx=(0, px(8)), pady=(px(8), 0))
            else:
                button.pack_forget()
        if downloaded is not None:
            size = model_files.format_size(model_files.folder_size(downloaded))
            self.gpu_remove_button.configure(text=f"Remove the {option.short} ({size})")

    def _show_engine_options(self, local: bool | None = None) -> None:
        local = self._is_local() if local is None else local
        (self.cloud_frame if local else self.local_frame).grid_remove()
        (self.local_frame if local else self.cloud_frame).grid(row=0, column=0, sticky="nsew")
        self.engine_note.configure(
            text="Pick the model in the Model section."
            if local
            else "Set up the provider in the Model section."
        )

    def _refresh_hints(self) -> None:
        self.items["model"].set_hint(model_hint(self.app.settings, self.gpu))

    def _refresh_models(self) -> None:
        engine = self.app.engine
        downloading = (
            isinstance(engine, local_whisper.FasterWhisperEngine)
            and not engine.loaded
            and not engine.load_error
        )
        # The copy of each model the local engine uses: faster-whisper's, or
        # whisper.cpp's on an Apple Silicon GPU. The total counts both.
        local = engine if isinstance(engine, local_whisper.FasterWhisperEngine) else None
        selected = self.model_var.get()
        total = 0
        for row in self.model_rows:
            name = row.model.name
            total += model_files.model_size(row.model.repo)
            total += sum(p.stat().st_size for p in whisper_cpp.ggml_files(name))
            if local is not None:
                size = local.model_size(name)
            else:
                size = model_files.model_size(row.model.repo)
            is_selected = name == selected
            row.refresh(size > 0, is_selected, downloading and is_selected)
        self.disk_used.configure(text=f"{model_files.format_size(total)} on this computer ·")
        self._refresh_hints()

    def _refresh_mode(self) -> None:
        """The hotkey's note, and live typing only offered when tapping."""
        toggle = self.app.settings.toggle_mode
        self.hotkey_note.configure(
            text=(
                "Tap to start recording and again to transcribe, or hold it while you speak."
                if toggle
                else "Hold to record, release to transcribe."
            )
            + " Esc cancels a change."
        )
        self.live_switch.set_enabled(toggle)

    def _refresh_key_status(self) -> None:
        has_key = bool(cloud.get_api_key(self.url_var.get()))
        self.key_status.configure(
            text="A key is saved for this provider."
            if has_key
            else "No key saved for this provider yet."
        )

    @staticmethod
    def _provider_name(base_url: str) -> str:
        for provider in cloud.PROVIDERS:
            if provider.base_url == base_url:
                return provider.name
        return CUSTOM_PROVIDER

    def _update(self, **changes) -> None:
        self.app.update_settings(**changes)

    # --- handlers ----------------------------------------------------------

    def _on_auto_paste(self, value: bool) -> None:
        self._update(auto_paste=value)

    def _on_restore_clipboard(self, value: bool) -> None:
        self._update(restore_clipboard=value)

    def _on_save_history(self, value: bool) -> None:
        self._update(save_history=value)
        if not value and self.app.history.path.exists():
            if messagebox.askyesno(
                "VibeScribe",
                "Also delete the history already saved on this computer?\n\n"
                "This session's transcriptions stay in the list until you close VibeScribe.",
                parent=self.win,
            ):
                self.app.history.delete_file()

    def _on_startup(self, value: bool) -> None:
        try:
            startup.set_enabled(value)
        except Exception as exc:
            messagebox.showerror(
                "VibeScribe", f"Couldn't change starting at login:\n{exc}", parent=self.win
            )
        # Show what the OS has now, whether that worked or not.
        enabled = startup.is_enabled()
        self.startup_switch.set_value(enabled)
        if value and not enabled and sys.platform == "darwin":
            # Switched off in System Settings: only the user can turn it back on there.
            messagebox.showinfo(
                "VibeScribe",
                "VibeScribe is switched off in System Settings. Turn it on under "
                "General > Login Items.",
                parent=self.win,
            )
            startup.open_login_items()

    def _on_toggle_mode(self, value: bool) -> None:
        self._update(toggle_mode=value)
        self._refresh_mode()

    def _on_microphone(self) -> None:
        name = self.mic_var.get()
        self._update(mic_device_name=None if name == DEFAULT_MICROPHONE else name)

    def _on_speaker(self) -> None:
        name = self.speaker_var.get()
        default = name in (DEFAULT_SPEAKERS, audio.MAC_SYSTEM_AUDIO)
        self._update(speaker_device_name=None if default else name)

    def _on_engine(self) -> None:
        self._show_engine_options()
        self._update(engine=self.engine_var.get())
        self._refresh_models()

    def _on_language(self) -> None:
        label = self.language_var.get()
        code = next(c for c, name in LANGUAGES.items() if name == label)
        self._update(language=code)

    def _on_vocabulary(self) -> None:
        if self.vocab_var.get() != self.app.settings.vocabulary:
            self._update(vocabulary=self.vocab_var.get())

    def _on_model(self) -> None:
        self._update(model=self.model_var.get())
        self.refresh_engine_status()

    def _on_gpu(self, value: bool) -> None:
        app = self.app
        option = self.gpu_option
        app.gpu_note = None
        if not value:
            app.cancel_gpu_download()
            self._update(use_gpu=False)
        elif option.ready():
            self._update(use_gpu=True)
        elif not option.hardware():
            app.gpu_note = option.no_hardware
        elif self._ask_gpu_download():
            app.download_gpu_libraries()
        # Not now: the switch goes back off, and nothing is downloaded.
        self.refresh_engine_status()

    def _ask_gpu_download(self) -> bool:
        return messagebox.askyesno(
            "VibeScribe", self.gpu_option.download_prompt(), icon="question", parent=self.win
        )

    def _on_download_gpu(self) -> None:
        if self._ask_gpu_download():
            self.app.download_gpu_libraries()
        self.refresh_engine_status()

    def _on_remove_gpu(self) -> None:
        option = self.gpu_option
        folder = downloads.installed(option.pack)
        if folder is None:
            return
        size = model_files.format_size(model_files.folder_size(folder))
        if not messagebox.askyesno(
            "VibeScribe",
            f"Remove {option.thing}?\n\nThis frees {size}, and VibeScribe runs on the "
            "CPU. If you turn the GPU on again, VibeScribe asks before downloading again.",
            icon="warning",
            parent=self.win,
        ):
            return
        self.app.remove_gpu_libraries()
        self.refresh_engine_status()

    def _delete_model(self, model: Model) -> None:
        if model.name == self.app.settings.model:
            return  # the model in use; its row has no delete button
        size = model_files.format_size(
            model_files.model_size(model.repo)
            + sum(p.stat().st_size for p in whisper_cpp.ggml_files(model.name))
        )
        if not messagebox.askyesno(
            "VibeScribe",
            f"Delete the {model.name} model?\n\nThis frees {size}. "
            "If you pick it again later, it's downloaded again.",
            icon="warning",
            parent=self.win,
        ):
            return
        try:
            model_files.delete_model(model.repo)
            whisper_cpp.delete_model(model.name)  # its copy for the Apple Silicon GPU
        except OSError as exc:
            messagebox.showerror(
                "VibeScribe", f"Couldn't delete the {model.name} model:\n{exc}", parent=self.win
            )
        self._refresh_models()

    def _on_provider(self) -> None:
        name = self.provider_var.get()
        provider = next((p for p in cloud.PROVIDERS if p.name == name), None)
        if provider is not None:
            self.url_var.set(provider.base_url)
            self.cloud_model_var.set(provider.model)
            self._on_cloud_fields()

    def _on_cloud_fields(self) -> None:
        url, model = self.url_var.get().strip(), self.cloud_model_var.get().strip()
        if not url or not model:
            return
        s = self.app.settings
        if (url, model) != (s.cloud_base_url, s.cloud_model):
            self.provider_var.set(self._provider_name(url))
            self._update(cloud_base_url=url, cloud_model=model)
        self._refresh_key_status()

    def _on_save_key(self) -> None:
        self._on_cloud_fields()
        key = self.key_var.get().strip()
        try:
            cloud.set_api_key(self.url_var.get().strip(), key or None)
        except Exception as exc:
            messagebox.showerror("VibeScribe", f"Couldn't save the API key: {exc}", parent=self.win)
            return
        self.key_var.set("")
        self._refresh_key_status()

    def _toggle_capture(self) -> None:
        if self._capturing:
            self.app.cancel_hotkey_capture()
            return
        self._capturing = True
        self.hotkey_var.set("Press keys or a mouse button…")
        self.hotkey_button.configure(text="Cancel")
        self.app.begin_hotkey_capture(
            on_update=self._on_capture_update, on_done=self._on_capture_done
        )

    def _on_capture_update(self, hotkey: str) -> None:
        self.hotkey_var.set(display_hotkey(hotkey))

    def _on_capture_done(self, hotkey: str | None) -> None:
        self._capturing = False
        self._capture_ended = time.monotonic()
        if self.win.winfo_exists():
            self.hotkey_button.configure(text="Change")
            self.hotkey_var.set(display_hotkey(hotkey or self.app.settings.hotkey))

    def _on_escape(self) -> None:
        # While recording a new hotkey, Esc cancels that (the capture sees it too).
        if not self._capturing and time.monotonic() - self._capture_ended > 0.5:
            self.close()

    def close(self) -> None:
        if self._capturing:
            self.app.cancel_hotkey_capture()
        self._on_vocabulary()
        self._on_cloud_fields()
        self.win.destroy()
