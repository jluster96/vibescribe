"""Settings window. Every change applies and saves immediately."""

from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

from vibescribe import cloud, engines
from vibescribe.engines import local_whisper
from vibescribe.hotkeys import display_hotkey
from vibescribe.models import LANGUAGES, MODELS
from vibescribe.paths import visible_app_data_dir
from vibescribe.ui import theme
from vibescribe.ui.widgets import ToggleSwitch

if TYPE_CHECKING:
    from vibescribe.ui.main_window import MainWindow

DEFAULT_MICROPHONE = "Default microphone"
DEFAULT_SPEAKERS = "Default speakers"
CUSTOM_PROVIDER = "Custom"


def open_folder(path: Path) -> None:
    """Open a folder in Explorer / Finder / the file manager."""
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class SettingsDialog:
    def __init__(self, app: MainWindow) -> None:
        self.app = app
        s = app.settings
        self.win = tk.Toplevel(app.root)
        self.win.title("VibeScribe Settings")
        self.win.configure(bg=theme.BG)
        self.win.transient(app.root)
        self.win.resizable(False, False)
        app.set_window_icon(self.win)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self._capturing = False

        body = ttk.Frame(self.win, padding=24)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        row = 0

        def section(title: str) -> None:
            nonlocal row
            pady = (0, 8) if row == 0 else (18, 8)
            ttk.Label(body, text=title, style="Section.TLabel").grid(
                row=row, column=0, columnspan=3, sticky="w", pady=pady
            )
            row += 1

        def field(label: str, widget: tk.Widget, extra: tk.Widget | None = None) -> None:
            nonlocal row
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
            widget.grid(row=row, column=1, sticky="ew", pady=4)
            if extra is not None:
                extra.grid(row=row, column=2, sticky="w", pady=4, padx=(8, 0))
            row += 1

        # --- General ---------------------------------------------------------
        section("General")
        ToggleSwitch(
            body,
            "Paste transcription into the active app",
            value=s.auto_paste,
            command=self._on_auto_paste,
            font=(app.font_family, 10),
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=4)
        row += 1
        ToggleSwitch(
            body,
            "Put back what was on the clipboard after pasting",
            value=s.restore_clipboard,
            command=self._on_restore_clipboard,
            font=(app.font_family, 10),
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=4)
        row += 1
        self.history_switch = ToggleSwitch(
            body,
            "Keep transcription history on this computer",
            value=s.save_history,
            command=self._on_save_history,
            font=(app.font_family, 10),
        )
        self.history_switch.grid(row=row, column=0, columnspan=3, sticky="w", pady=4)
        row += 1

        self.hotkey_var = tk.StringVar(value=display_hotkey(s.hotkey))
        self.hotkey_button = ttk.Button(body, text="Change", command=self._toggle_capture)
        field(
            "Push-to-talk key",
            ttk.Entry(body, textvariable=self.hotkey_var, state="readonly", width=24),
            self.hotkey_button,
        )
        ttk.Label(
            body,
            text="Hold to record, release to transcribe. Esc cancels a change.",
            style="Muted.TLabel",
        ).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        def device_row(
            label: str, default: str, names: list[str], saved: str | None, on_change
        ) -> tk.StringVar:
            var = tk.StringVar(value=saved if saved in names else default)
            box = ttk.Combobox(
                body, textvariable=var, values=[default, *names], state="readonly", width=36
            )
            box.bind("<<ComboboxSelected>>", lambda _e: on_change())
            field(label, box)
            # Device names can be long: use the full width, like Provider.
            box.grid_configure(columnspan=2)
            return var

        self.mic_var = device_row(
            "Microphone",
            DEFAULT_MICROPHONE,
            [d.name for d in app.microphones()],
            s.mic_device_name,
            self._on_microphone,
        )
        if app.speakers_supported:
            self.speaker_var = device_row(
                "Speaker",
                DEFAULT_SPEAKERS,
                [d.name for d in app.speakers()],
                s.speaker_device_name,
                self._on_speaker,
            )
            ttk.Label(
                body,
                text=(
                    "Default speakers follows the output Windows is using when a recording "
                    "starts. Switch between Mic, Speaker and Call in the main window or on "
                    "the floating pill.\n\n"
                    "Call records both: you from the microphone, the others from the speaker. "
                    "Use headphones, since sound from speakers reaches the microphone too. "
                    "Recording other people may require their consent."
                ),
                style="Muted.TLabel",
                wraplength=380,
                justify="left",
            ).grid(row=row, column=1, columnspan=2, sticky="w")
            row += 1
            ToggleSwitch(
                body,
                "Tell apart the people on the other side of a call",
                value=s.call_speakers,
                command=lambda value: self._update(call_speakers=value),
                font=(app.font_family, 10),
            ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(10, 4))
            row += 1
            ttk.Label(
                body,
                text=(
                    "Their turns are labelled Speaker 1, Speaker 2… by voice, on this computer. "
                    "Rename them from the call's card. The first call downloads a 26 MB "
                    "speaker model."
                ),
                style="Muted.TLabel",
                wraplength=380,
                justify="left",
            ).grid(row=row, column=1, columnspan=2, sticky="w")
            row += 1

        data_dir = visible_app_data_dir()
        ttk.Label(body, text=str(data_dir), style="Muted.TLabel", wraplength=300).grid(
            row=row, column=1, sticky="w", pady=4
        )
        ttk.Label(body, text="Data folder").grid(row=row, column=0, sticky="w", padx=(0, 12))
        ttk.Button(body, text="Open", command=lambda: open_folder(data_dir)).grid(
            row=row, column=2, sticky="w", padx=(8, 0)
        )
        row += 1

        # --- Transcription ---------------------------------------------------
        section("Transcription")
        self.engine_var = tk.StringVar(value=s.engine)
        engine_frame = ttk.Frame(body)
        for engine in engines.available_engines():
            ttk.Radiobutton(
                engine_frame,
                text=engine.label,
                value=engine.id,
                variable=self.engine_var,
                command=self._on_engine,
            ).pack(side="left", padx=(0, 16))
        field("Engine", engine_frame)

        self.language_var = tk.StringVar(value=LANGUAGES[s.language])
        language_box = ttk.Combobox(
            body, textvariable=self.language_var, values=list(LANGUAGES.values()), state="readonly"
        )
        language_box.bind("<<ComboboxSelected>>", lambda _e: self._on_language())
        field("Language", language_box)

        self.vocab_var = tk.StringVar(value=s.vocabulary)
        vocab = ttk.Entry(body, textvariable=self.vocab_var)
        vocab.bind("<FocusOut>", lambda _e: self._on_vocabulary())
        vocab.bind("<Return>", lambda _e: self._on_vocabulary())
        field("Custom words", vocab)
        ttk.Label(
            body,
            text='Names or terms to spell correctly, e.g. "PostgreSQL, Kubernetes"',
            style="Muted.TLabel",
        ).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        # Local engine options
        self.local_frame = ttk.Frame(body)
        self.local_frame.columnconfigure(1, weight=1)
        self.model_var = tk.StringVar(value=s.model)
        model_box = ttk.Combobox(
            self.local_frame,
            textvariable=self.model_var,
            values=list(MODELS),
            state="readonly",
            width=12,
        )
        model_box.bind("<<ComboboxSelected>>", lambda _e: self._on_model())
        ttk.Label(self.local_frame, text="Model").grid(
            row=0, column=0, sticky="w", padx=(0, 12), pady=4
        )
        model_box.grid(row=0, column=1, sticky="w", pady=4)
        self.model_info = ttk.Label(self.local_frame, style="Muted.TLabel")
        self.model_info.grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Label(
            self.local_frame,
            text="Runs on this computer. Audio never leaves it.",
            style="Muted.TLabel",
        ).grid(row=2, column=1, sticky="w")
        self.device_info = ttk.Label(self.local_frame, style="Muted.TLabel", wraplength=380)
        if local_whisper.gpu_supported():  # no CUDA on macOS
            ToggleSwitch(
                self.local_frame,
                "Use NVIDIA GPU (much faster with larger models)",
                value=s.use_gpu,
                command=lambda value: self._update(use_gpu=value),
                font=(app.font_family, 10),
            ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))
            self.device_info.grid(row=4, column=1, sticky="w", pady=(2, 0))

        # Cloud engine options
        self.cloud_frame = ttk.Frame(body)
        self.cloud_frame.columnconfigure(1, weight=1)
        self.provider_var = tk.StringVar(value=self._provider_name(s.cloud_base_url))
        provider_box = ttk.Combobox(
            self.cloud_frame,
            textvariable=self.provider_var,
            state="readonly",
            values=[p.name for p in cloud.PROVIDERS] + [CUSTOM_PROVIDER],
        )
        provider_box.bind("<<ComboboxSelected>>", lambda _e: self._on_provider())
        self.url_var = tk.StringVar(value=s.cloud_base_url)
        self.cloud_model_var = tk.StringVar(value=s.cloud_model)
        self.key_var = tk.StringVar()
        url_entry = ttk.Entry(self.cloud_frame, textvariable=self.url_var)
        cloud_model_entry = ttk.Entry(self.cloud_frame, textvariable=self.cloud_model_var)
        for entry in (url_entry, cloud_model_entry):
            entry.bind("<FocusOut>", lambda _e: self._on_cloud_fields())
            entry.bind("<Return>", lambda _e: self._on_cloud_fields())
        key_row = ttk.Frame(self.cloud_frame)
        key_row.columnconfigure(0, weight=1)
        ttk.Entry(key_row, textvariable=self.key_var, show="•").grid(row=0, column=0, sticky="ew")
        ttk.Button(key_row, text="Save key", command=self._on_save_key).grid(
            row=0, column=1, padx=(8, 0)
        )
        cloud_rows = [
            ("Provider", provider_box),
            ("API base URL", url_entry),
            ("Model", cloud_model_entry),
            ("API key", key_row),
        ]
        for i, (label, widget) in enumerate(cloud_rows):
            ttk.Label(self.cloud_frame, text=label).grid(
                row=i, column=0, sticky="w", padx=(0, 12), pady=4
            )
            widget.grid(row=i, column=1, sticky="ew", pady=4)
        self.key_status = ttk.Label(self.cloud_frame, style="Muted.TLabel")
        self.key_status.grid(row=len(cloud_rows), column=1, sticky="w")
        ttk.Label(
            self.cloud_frame,
            wraplength=380,
            style="Muted.TLabel",
            text=(
                "Recordings are sent to this provider for transcription and billed to your key. "
                "The key is stored in Windows Credential Manager, not in a file."
            ),
        ).grid(row=len(cloud_rows) + 1, column=1, sticky="w", pady=(4, 0))

        self.engine_row = row
        row += 1

        # Line up the label column of the main grid and both engine sections.
        label_font = tkfont.nametofont("TkDefaultFont")
        try:
            label_font = tkfont.Font(font=ttk.Style().lookup("TLabel", "font"))
        except tk.TclError:
            pass
        labels = ("Push-to-talk key", "Custom words", "API base URL", "Microphone")
        label_width = max(label_font.measure(t) for t in labels) + 16
        for grid in (body, self.local_frame, self.cloud_frame):
            grid.columnconfigure(0, minsize=label_width)

        ttk.Button(body, text="Close", command=self.close).grid(
            row=row, column=0, columnspan=3, pady=(20, 0)
        )

        self._refresh_model_info()
        self._refresh_key_status()
        self.refresh_engine_status()
        self._show_engine_options()
        self.win.update_idletasks()
        self._center()
        self.win.grab_set()
        self.win.focus_set()

    # --- helpers -----------------------------------------------------------

    def _center(self) -> None:
        root = self.app.root
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        if root.state() == "normal":
            x = root.winfo_rootx() + (root.winfo_width() - w) // 2
            y = root.winfo_rooty() + (root.winfo_height() - h) // 2
        else:
            x = (root.winfo_screenwidth() - w) // 2
            y = (root.winfo_screenheight() - h) // 2
        self.win.geometry(f"+{max(0, x)}+{max(0, y)}")

    def refresh_engine_status(self) -> None:
        """Say what the local model runs on; called again when the engine's status changes."""
        self.device_info.configure(text=local_whisper.device_status(self.app.engine))

    def _show_engine_options(self) -> None:
        kind = engines.engine_class(self.engine_var.get())
        local = kind is not None and kind.local
        (self.cloud_frame if local else self.local_frame).grid_remove()
        (self.local_frame if local else self.cloud_frame).grid(
            row=self.engine_row, column=0, columnspan=3, sticky="ew"
        )

    def _refresh_model_info(self) -> None:
        self.model_info.configure(text=MODELS.get(self.model_var.get(), ""))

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

    def _on_microphone(self) -> None:
        name = self.mic_var.get()
        self._update(mic_device_name=None if name == DEFAULT_MICROPHONE else name)

    def _on_speaker(self) -> None:
        name = self.speaker_var.get()
        self._update(speaker_device_name=None if name == DEFAULT_SPEAKERS else name)

    def _on_engine(self) -> None:
        self._show_engine_options()
        self._update(engine=self.engine_var.get())

    def _on_language(self) -> None:
        label = self.language_var.get()
        code = next(c for c, name in LANGUAGES.items() if name == label)
        self._update(language=code)

    def _on_vocabulary(self) -> None:
        if self.vocab_var.get() != self.app.settings.vocabulary:
            self._update(vocabulary=self.vocab_var.get())

    def _on_model(self) -> None:
        self._refresh_model_info()
        self._update(model=self.model_var.get())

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
        self.hotkey_var.set("Press keys…")
        self.hotkey_button.configure(text="Cancel")
        self.app.begin_hotkey_capture(
            on_update=self._on_capture_update, on_done=self._on_capture_done
        )

    def _on_capture_update(self, hotkey: str) -> None:
        self.hotkey_var.set(display_hotkey(hotkey))

    def _on_capture_done(self, hotkey: str | None) -> None:
        self._capturing = False
        if self.win.winfo_exists():
            self.hotkey_button.configure(text="Change")
            self.hotkey_var.set(display_hotkey(hotkey or self.app.settings.hotkey))

    def close(self) -> None:
        if self._capturing:
            self.app.cancel_hotkey_capture()
        self._on_vocabulary()
        self._on_cloud_fields()
        self.win.grab_release()
        self.win.destroy()
