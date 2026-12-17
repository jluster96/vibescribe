"""Main window and the app's control flow.

Threading model: Tk is only touched on the main thread. The hotkey listener,
the transcription worker and the tray icon run on their own threads and hand
work over with ``post()``, which queues a callable for the main loop.

On macOS there is no tray icon: AppKit only runs on the main thread, which Tk
already owns. The Dock icon and the app menu take its place.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
import tkinter as tk
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import ImageTk

from vibescribe import (
    audio,
    calls,
    chunker,
    downloads,
    engines,
    gpu_options,
    levels,
    live_typing,
)
from vibescribe import settings as settings_store
from vibescribe.engines import whisper_cpp
from vibescribe.history import Entry, History
from vibescribe.hotkeys import (
    PAUSE_STOP_SECONDS,
    HotkeyCapture,
    HotkeyError,
    HotkeyListener,
    accessibility_trusted,
    display_hotkey,
    open_accessibility_settings,
)
from vibescribe.live import LiveRecording
from vibescribe.live_typing import LiveTyper, foreground_window
from vibescribe.paths import asset
from vibescribe.settings import Settings
from vibescribe.transcriber import Request, Stream, Transcriber
from vibescribe.ui import theme
from vibescribe.ui.history_view import HistoryView
from vibescribe.ui.icons import gradient_text, mic_icon
from vibescribe.ui.overlay import WaveOverlay
from vibescribe.ui.waveform import Waveform
from vibescribe.ui.widgets import (
    IconButton,
    MicButton,
    Pill,
    PillButton,
    RoundedPanel,
    SegmentedControl,
    TextButton,
    Toast,
)

log = logging.getLogger(__name__)

POLL_MS = 30
FRAME_MS = 40  # waveform animation, about 25 frames a second
# How long the target app gets to read the clipboard before it's put back.
CLIPBOARD_RESTORE_MS = 500
# Warn if the mic has been silent this long into a recording.
SILENT_MIC_SECONDS = 2.5
# How long the overlay shows "Inserted" after a paste.
INSERTED_SECONDS = 1.0
# How often the recording so far is handed on for transcription in chunks.
PUMP_SECONDS = 0.5
# Progress is shown in the status row for recordings at least this long.
PROGRESS_MIN_SECONDS = 30.0
# Live typing: how often to try again while a modifier key is held down, and
# for how long at the end before copying the text instead.
TYPING_RETRY_MS = 100
TYPING_WAIT_TRIES = 50
# How long after typing the hotkey listener still ignores keys sent by a program.
TYPING_IGNORE_SECONDS = 0.5
# macOS: how often to check whether Accessibility has been allowed, so the
# hotkey starts working without a restart.
ACCESS_CHECK_MS = 2000
# After the window is hidden, when to check whether it was minimized (and so
# show the pill), in ms. macOS says so only after the Dock animation.
MINIMIZE_CHECK_MS = (100, 300, 600, 1000)
SOURCE_NAMES = {"mic": "Microphone", "speaker": "Speaker", "call": "Call"}
SOURCE_ORDER = ("mic", "speaker", "call")
HINTS = {"mic": "to dictate", "speaker": "to transcribe what plays", "call": "to record a call"}


class MainWindow:
    def __init__(self, root: tk.Tk, settings: Settings, scale: float = 1.0) -> None:
        self.root = root
        self.settings = settings
        self.scale = scale
        self.font_family = theme.apply_theme(root)
        self.fonts = theme.make_fonts(self.font_family, self._px)

        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._recorder = audio.Recorder()
        # A call records the speakers too, as a second track (the others).
        self._others = audio.Recorder()
        self._recording_call = False
        self._player = audio.Player()
        self._last_audio: np.ndarray | None = None
        # The last call's two tracks (you, the others); _last_audio is them mixed.
        self._last_call: tuple[np.ndarray, np.ndarray] | None = None
        # The recording in progress, transcribed in chunks while it's made.
        self._live: LiveRecording | None = None
        self._last_pump = 0.0
        self._streams: dict[int, Stream] = {}  # job id -> its stream, to cancel it
        self._recording_source: str | None = None  # "button" or "hotkey"
        self._press_began = False  # the hotkey press going on started the recording
        self._tapped = False  # the recording was started with a tap: no key is held
        self._last_sound = 0.0  # seconds into the recording that speech was last heard
        self._typer: LiveTyper | None = None  # typing the recording in progress as it goes
        self._typers: dict[int, LiveTyper] = {}  # job id -> its typer, for the end
        self.settings_section = "general"  # where Settings opens, this session
        self._capture: HotkeyCapture | None = None
        self._settings_dialog = None
        # What the GPU switch needs (NVIDIA's libraries, or whisper.cpp on Apple
        # Silicon): how much is downloaded while that's going on (0 to 1), and
        # why the GPU isn't on when it was asked for (no GPU, a failed
        # download). Both are shown under the GPU switch in Settings.
        self.gpu = gpu_options.current()
        self.gpu_download: float | None = None
        self.gpu_note: str | None = None
        self._gpu_cancel: threading.Event | None = None
        self._tray = None
        self._closing = False
        self._next_job = 0
        self._jobs: set[int] = set()  # transcriptions in flight
        self._cancelled: set[int] = set()  # in flight, but the result will be ignored
        self._inserted_until = 0.0  # monotonic time the overlay stops showing "Inserted"
        self._frame_job: str | None = None
        self._heard_sound = False
        self._warned_silent = False
        self._restore_job: str | None = None
        self._clipboard_to_restore: str | None = None
        self._pasted_text: str | None = None
        self.history = History(persist=settings.save_history)
        # macOS: hotkey and auto-paste need Accessibility permission. Asking
        # shows the system dialog the first time.
        self._needs_accessibility = not accessibility_trusted(prompt=True)
        self._hotkey_ok = True
        # Speakers can be recorded on Windows, and on macOS 14.2+ with a process tap.
        self._speakers = audio.speakers_supported()
        self._shown_source: str | None = None  # what the tray menu last showed

        root.title("VibeScribe")
        root.geometry(f"{self._px(760)}x{self._px(560)}")
        root.minsize(self._px(520), self._px(420))
        self.set_window_icon(root)
        self._build()

        overlay_position = None
        if settings.overlay_x is not None and settings.overlay_y is not None:
            overlay_position = (settings.overlay_x, settings.overlay_y)
        self.overlay = WaveOverlay(
            root,
            self._px(204 if self._speakers else 168),
            self._px(40),
            self._px(theme.RADIUS),
            self._px(13),
            overlay_position,
            on_open=self.show_window,
            on_exit=self.quit,
            on_moved=self._on_overlay_moved,
            on_toggle_source=self.toggle_source if self._speakers else None,
            source_tooltip=self._overlay_source_tip,
            tooltip_font=self.fonts.small,
        )
        root.bind("<Unmap>", self._on_unmap)
        root.bind("<Map>", self._on_map)
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.transcriber = Transcriber(
            on_status=lambda t: self.post(lambda: self._on_engine_status(t))
        )
        if self.gpu is not None:
            try:
                downloads.tidy(self.gpu.pack)  # a removal or download an earlier run left
                if self.gpu is gpu_options.APPLE:
                    whisper_cpp.tidy()  # model downloads the app quit during
            except Exception:
                log.warning("Couldn't tidy the %s folder", self.gpu.short, exc_info=True)
        self._engines = engines.EngineCache()
        # The engine new recordings use; a new one when its settings change.
        self.engine = self._engines.get(settings)
        self.transcriber.use(self.engine)

        self.hotkeys = HotkeyListener(
            settings.hotkey,
            on_start=lambda: self.post(self._on_hotkey_held),
            on_stop=lambda: self.post(self._on_hotkey_released),
            on_cancel=lambda: self.post(self._on_hotkey_cancelled),
            on_toggle=lambda: self.post(self._on_hotkey_toggled),
            toggle=settings.toggle_mode,
        )
        try:
            self.hotkeys.start()
        except Exception:
            log.exception("Could not start the global hotkey listener")
            self._set_status("Global hotkey unavailable; use the Record button")
            self._hotkey_ok = False

        if sys.platform == "darwin":
            self._setup_macos_app_menu()
        else:
            self._start_tray()
        self._refresh_state()
        root.after(POLL_MS, self._drain_ui_queue)

    # --- threading -------------------------------------------------------

    def post(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the Tk main thread. Safe to call from any thread."""
        self._ui_queue.put(fn)

    def _drain_ui_queue(self) -> None:
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception:
                log.exception("UI callback failed")
        if not self._closing:
            self.root.after(POLL_MS, self._drain_ui_queue)

    # --- layout ----------------------------------------------------------

    def _px(self, value: float) -> int:
        return int(round(value * self.scale))

    def set_window_icon(self, window: tk.Misc) -> None:
        try:
            self._icon_photo = getattr(self, "_icon_photo", None) or tk.PhotoImage(
                file=str(asset("vibescribe.png"))
            )
            window.iconphoto(False, self._icon_photo)
        except tk.TclError:
            log.debug("Could not set window icon", exc_info=True)

    def _build(self) -> None:
        px, fonts = self._px, self.fonts
        radius = px(theme.RADIUS)
        main = tk.Frame(self.root, bg=theme.BG, padx=px(20), pady=px(12))
        main.pack(fill="both", expand=True)

        # Title row: the wordmark on the left, Settings on the right.
        title = tk.Frame(main, bg=theme.BG)
        title.pack(fill="x")
        self._title_img = ImageTk.PhotoImage(gradient_text("VibeScribe", px(20)))
        tk.Label(title, image=self._title_img, bg=theme.BG).pack(side="left")
        IconButton(
            title,
            "gear",
            px(40),
            self.open_settings,
            bg=theme.BG,
            variant="ghost",
            icon_size=px(20),
            tooltip="Settings",
            tooltip_font=fonts.small,
            radius=radius,
        ).pack(side="right")
        self.source_switch: SegmentedControl | None = None
        if self._speakers:
            self.source_switch = SegmentedControl(
                title,
                [
                    ("mic", "mic", "Mic"),
                    ("speaker", "speaker", "Speaker"),
                    ("call", "call", "Call"),
                ],
                self.source,
                self.set_source,
                px,
                bg=theme.BG,
                font_size=px(13),
                tooltip=self._source_tip,
                tooltip_font=fonts.small,
            )
            self.source_switch.pack(side="right", padx=(0, px(8)))

        # One panel with the controls, status, waveform and timer.
        panel = RoundedPanel(
            main,
            bg=theme.BG,
            fill=theme.PANEL,
            outline=theme.PANEL_BORDER,
            radius=radius,
            padx=px(12),
            pady=px(8),
        )
        panel.pack(fill="x", pady=(px(8), px(14)))
        box = panel.inner
        box.columnconfigure(1, weight=1)

        self.mic_button = MicButton(box, px(64), self.toggle_recording, bg=theme.PANEL)
        self.mic_button.grid(row=0, column=0, padx=(0, px(8)))

        middle = tk.Frame(box, bg=theme.PANEL)
        middle.grid(row=0, column=1, sticky="ew")
        middle.columnconfigure(1, weight=1)
        self._dot = tk.Label(middle, text="\u25cf", font=fonts.tiny, bg=theme.PANEL, fg=theme.STOP)
        self.status_var = tk.StringVar(value="Starting\u2026")
        self._status = tk.Label(
            middle,
            textvariable=self.status_var,
            font=fonts.status,
            bg=theme.PANEL,
            fg="#d6d6d6",
            anchor="w",
            justify="left",
        )
        self._status.grid(row=0, column=1, sticky="w")
        self._status_right = tk.Frame(middle, bg=theme.PANEL)
        self._status_right.grid(row=0, column=2, sticky="e", padx=(px(8), 0))
        self._hint = self._build_hint(self._status_right)
        # While recording: how much of it is already transcribed.
        self._ready = tk.Label(
            self._status_right, font=fonts.small, bg=theme.PANEL, fg=theme.TEXT_MUTED
        )
        self._cancel_button = PillButton(
            self._status_right,
            "Cancel",
            self.cancel_transcription,
            fonts.small,
            bg=theme.PANEL,
            padx=px(12),
            pady=px(3),
            radius=radius,
        )
        middle.bind("<Configure>", self._wrap_status, add="+")

        self.wave = Waveform(
            middle,
            px(160),
            px(38),
            bars=41,
            bg=theme.PANEL,
            timer_font=fonts.label,
            timer_width=px(44),  # fixed, so the bars don't shift when the time changes
            stretch=True,
        )
        self.wave.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(px(6), 0))

        controls = tk.Frame(box, bg=theme.PANEL)
        controls.grid(row=0, column=2, padx=(px(14), px(6)))
        button = {"bg": theme.PANEL, "tooltip_font": fonts.small, "radius": radius}
        self.play_button = IconButton(
            controls,
            "play",
            px(44),
            self.toggle_playback,
            tooltip="Play last recording",
            icon_size=px(18),
            **button,
        )
        self.play_button.pack(side="left")
        self.transcribe_button = IconButton(
            controls,
            "refresh",
            px(44),
            self.transcribe_last,
            tooltip="Transcribe again",
            icon_size=px(18),
            **button,
        )
        self.transcribe_button.pack(side="left", padx=(px(8), 0))

        self._access_note = tk.Frame(main, bg=theme.BG)
        access_text = tk.Label(
            self._access_note,
            text=(
                "To use the hotkey, allow VibeScribe in System Settings > Privacy & Security"
                " > Accessibility. It starts working as soon as it's allowed."
            ),
            font=fonts.small,
            bg=theme.BG,
            fg=theme.TEXT_MUTED,
            justify="left",
            anchor="w",
        )
        access_text.pack(side="left", fill="x", expand=True)
        TextButton(
            self._access_note,
            "Open Accessibility Settings",
            open_accessibility_settings,
            fonts.small,
            theme.BG,
        ).pack(side="right", padx=(px(8), 0))
        access_text.bind("<Configure>", lambda e: access_text.configure(wraplength=e.width))
        if self._needs_accessibility:
            self._access_note.pack(fill="x", pady=(0, px(12)), after=panel)
            log.info("Accessibility isn't allowed yet; showing how to allow it")
            self.root.after(ACCESS_CHECK_MS, self._check_accessibility)

        self.history_view = HistoryView(
            main,
            fonts,
            px,
            on_copy=self._copy_entry,
            on_delete=self._delete_entry,
            on_export=self._export_entry,
            on_rename=self._rename_speakers,
            on_clear=self._clear_history,
        )
        self.history_view.pack(fill="both", expand=True)
        self.history_view.set_entries(self.history.entries)

        self.toast = Toast(self.root, fonts.label, fonts.label_bold, px)
        self.root.bind("<Control-z>", lambda _e: self._undo())
        if sys.platform == "darwin":
            self.root.bind("<Command-z>", lambda _e: self._undo())

    def _build_hint(self, parent: tk.Misc) -> tk.Frame:
        """ "Hold [Right Ctrl] to dictate", with the key drawn as a keycap."""
        px, fonts = self._px, self.fonts
        hint = tk.Frame(parent, bg=theme.PANEL)
        label = {"font": fonts.small, "bg": theme.PANEL, "fg": theme.TEXT_MUTED}
        self._hint_verb = tk.Label(hint, text=self._hint_verb_text(), **label)
        self._hint_verb.pack(side="left")
        self._keycap = Pill(
            hint,
            display_hotkey(self.settings.hotkey),
            fonts.tiny,
            bg=theme.PANEL,
            fill="#303030",
            fg="#e0e0e0",
            outline="#474747",
            padx=px(7),
            pady=px(1),
            radius=px(5),
            bottom_edge=px(1),
        )
        self._keycap.pack(side="left", padx=px(6))
        self._hint_action = tk.Label(hint, text="to dictate", **label)
        self._hint_action.pack(side="left")
        return hint

    def _hint_verb_text(self) -> str:
        return "Tap" if self.settings.toggle_mode else "Hold"

    def _update_hint(self) -> None:
        self._keycap.set_text(display_hotkey(self.settings.hotkey))
        self._hint_verb.configure(text=self._hint_verb_text())

    def _wrap_status(self, _event: tk.Event | None = None) -> None:
        """Long messages wrap instead of running under the hint."""
        room = self._status.master.winfo_width() - self._status_right.winfo_reqwidth()
        room -= self._dot.winfo_reqwidth() + self._px(16)
        self._status.configure(wraplength=max(self._px(120), room))

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _state(self) -> str:
        """idle, recording or processing: shared by the window, the overlay and the tray."""
        if self._recorder.is_recording:
            return "recording"
        if self._jobs:
            return "processing"
        return "idle"

    def _refresh_state(self) -> None:
        state = self._state()
        idle = state == "idle"
        source = self.source
        self.mic_button.set_state(state)
        self.mic_button.set_glyph(source)
        self._hint_action.configure(text=HINTS[source])
        if self.source_switch is not None:
            self.source_switch.set_value(source)
            self.source_switch.set_enabled(idle)
        if self._speakers:
            self.overlay.set_source(source, locked=not idle)
        has_audio = self._last_audio is not None
        self.play_button.set_enabled(idle and has_audio)
        self.transcribe_button.set_enabled(idle and has_audio)

        if state == "recording":
            self._dot.grid(row=0, column=0, padx=(0, self._px(6)))
        else:
            self._dot.grid_remove()
        self._status.configure(
            fg={"recording": theme.TEXT_STRONG, "processing": "#f5b649"}.get(state, "#d6d6d6")
        )
        for child in self._status_right.pack_slaves():
            child.pack_forget()
        if state == "processing":
            self._cancel_button.pack()
        elif state == "recording" and self._ready.cget("text"):
            self._ready.pack()
        elif idle and self._hotkey_ok and not self._needs_accessibility:
            self._hint.pack()
        self._wrap_status()

        self._start_animation()
        if self._tray is not None:
            try:
                self._tray.icon = mic_icon(64, theme.STATE_COLORS[state])
                if source != self._shown_source:
                    self._shown_source = source
                    self._tray.update_menu()
            except Exception:
                log.debug("Could not update tray icon", exc_info=True)

    def _undo(self) -> None:
        if self.toast.can_undo:
            self.toast.undo()

    # --- source ----------------------------------------------------------

    @property
    def source(self) -> str:
        """What the next recording listens to: "mic", or "speaker" or "call" where supported."""
        return self.settings.source if self._speakers else "mic"

    def set_source(self, source: str) -> None:
        """Switch source for the next recording. Ignored while recording or transcribing."""
        if source == self.source or self._state() != "idle":
            return
        if source not in SOURCE_ORDER or (source != "mic" and not self._speakers):
            return
        self.update_settings(source=source)
        self._refresh_state()

    def toggle_source(self) -> None:
        self.set_source(self._next_source())

    def _next_source(self) -> str:
        return SOURCE_ORDER[(SOURCE_ORDER.index(self.source) + 1) % len(SOURCE_ORDER)]

    def _device_name(self, source: str) -> str:
        """The device a recording from ``source`` would use now, for tooltips."""
        if source == "call":
            return f"{self._device_name('mic')} + {self._device_name('speaker')}"
        try:
            if source == "speaker":
                return audio.resolve_speaker(self.settings.speaker_device_name).name
            mic = audio.resolve_microphone(self.settings.mic_device_name)
            return mic.name if mic is not None else audio.default_microphone_name() or "Default"
        except Exception:
            log.debug("Could not look up the %s device", source, exc_info=True)
            return "not available"

    def _source_tip(self, source: str) -> str:
        return f"{SOURCE_NAMES[source]}: {self._device_name(source)}"

    def _overlay_source_tip(self) -> str:
        source = self.source
        now = f"Now: {self._device_name(source)}"
        if self._state() != "idle":
            return f"{SOURCE_NAMES[source]} (can't switch while busy)\n{now}"
        return f"Click to switch to {SOURCE_NAMES[self._next_source()].lower()}\n{now}"

    # --- waveform --------------------------------------------------------

    def _start_animation(self) -> None:
        if self._frame_job is None and not self._closing:
            self._frame_job = self.root.after(0, self._animate)

    def _animate(self) -> None:
        """One frame for the waveforms and the Record button. Stops itself once idle."""
        self._frame_job = None
        t = time.monotonic()
        self.mic_button.tick(t)
        if self._recorder.is_recording:
            if self._live is not None and t - self._last_pump >= PUMP_SECONDS:
                self._last_pump = t
                self._pump_live()
            level = self._recorder.take_level()
            elapsed = self._recorder.elapsed
            if level > levels.SILENCE:
                self._last_sound = elapsed
            if self._pause_stop_due(elapsed):
                self.root.after(0, self._stop_after_pause)
            if self._recording_call:
                others = self._others.take_level()
                self.wave.show_call(level, others, elapsed)
                self.overlay.show_call(level, others, elapsed)
            else:
                self.wave.show_recording(level, elapsed)
                self.overlay.show_recording(level, elapsed)
            self._dot.configure(fg=theme.STOP if t % 1.2 < 0.75 else "#5a3a3b")
            self._check_silent_mic(level, elapsed)
        elif self._jobs:
            self.wave.show_processing(t)
            self.overlay.show_processing(t)
        elif t < self._inserted_until:
            self.wave.show_idle()
            self.overlay.show_inserted()
        else:
            self.wave.show_idle()
            self.overlay.show_idle()
            return
        self._frame_job = self.root.after(FRAME_MS, self._animate)

    def _pause_stop_due(self, elapsed: float) -> bool:
        """Whether a tapped dictation has gone quiet long enough to stop by itself."""
        return (
            elapsed - self._last_sound >= PAUSE_STOP_SECONDS
            and self._recording_source == "hotkey"
            and self._tapped
            and not self._recording_call
            and not self._recorder.is_loopback
        )

    def _stop_after_pause(self) -> None:
        if self._recorder.is_recording and self._pause_stop_due(self._recorder.elapsed):
            self.stop_recording(transcribe=True)
            self.toast.show(f"Stopped after {PAUSE_STOP_SECONDS:.0f} seconds without speech")

    def _check_silent_mic(self, level: float, elapsed: float) -> None:
        """Point at the mic setting when nothing is coming through."""
        if level > levels.SILENCE:
            self._heard_sound = True
            if self._warned_silent:
                self._warned_silent = False
                self._set_status(self._recording_status())
        elif not self._heard_sound and not self._warned_silent and elapsed > SILENT_MIC_SECONDS:
            self._warned_silent = True
            if self._recorder.is_loopback:
                self._set_status("Nothing is playing on the speakers.")
            elif self._recording_call:
                self._set_status("Can't hear your microphone. Check it in Settings.")
            else:
                self._set_status("Can't hear anything. Check the microphone in Settings.")

    # --- history ---------------------------------------------------------

    def _export_entry(self, entry: Entry) -> None:
        """Save an entry as a .txt or .md file."""
        when = datetime.fromtimestamp(entry.timestamp)
        title = f"{'Call' if entry.is_call else 'Transcription'} {when:%Y-%m-%d %H.%M}"
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export transcript",
            initialfile=f"{title}.txt",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("Markdown", "*.md")],
        )
        if not path:
            return
        style = "md" if Path(path).suffix.lower() in (".md", ".markdown") else "txt"
        heading = f"{'Call' if entry.is_call else 'Transcription'}, {when:%B %d, %Y %H:%M}"
        try:
            Path(path).write_text(
                calls.export_text(entry.text, style, heading), encoding="utf-8", newline="\n"
            )
        except OSError as exc:
            messagebox.showerror("VibeScribe", f"Couldn't save the file:\n{exc}", parent=self.root)
            return
        self.toast.show(f"Saved {Path(path).name}")

    def _rename_speakers(self, entry: Entry) -> None:
        """Ask for new speaker names, then rewrite the transcript with them."""
        from vibescribe.ui.rename_dialog import RenameSpeakersDialog

        names = calls.speakers_in(entry.text)
        if not names:
            self.toast.show("No speakers to rename in this transcript.")
            return

        def save(changes: dict[str, str]) -> None:
            text = calls.rename_speakers(entry.text, changes)
            if text != entry.text:
                self._set_entry_text(entry, text)
                self.toast.show(
                    "Speakers renamed", undo=lambda: self._set_entry_text(entry, entry.text)
                )

        RenameSpeakersDialog(self.root, names, save, set_icon=self.set_window_icon)

    def _set_entry_text(self, entry: Entry, text: str) -> None:
        changed = replace(entry, text=text)
        self.history.replace(changed)
        self.history_view.replace(changed)

    def _copy_entry(self, entry: Entry) -> None:
        self._cancel_clipboard_restore()
        self.root.clipboard_clear()
        self.root.clipboard_append(entry.text)
        self.toast.show("Copied to clipboard")

    def _delete_entry(self, entry: Entry) -> None:
        self.history.delete(entry.id)
        self.history_view.remove(entry.id)
        self.toast.show("Transcription deleted", undo=lambda: self._restore_entry(entry))

    def _restore_entry(self, entry: Entry) -> None:
        self.history.restore(entry)
        self.history_view.restore(entry)

    def _clear_history(self) -> None:
        count = len(self.history.entries)
        if count == 0:
            return
        noun = "transcription" if count == 1 else "transcriptions"
        if not messagebox.askyesno(
            "VibeScribe",
            f"Delete all {count} {noun}? This can't be undone.",
            icon="warning",
            parent=self.root,
        ):
            return
        self.toast.hide()  # an Undo from before would bring one back
        self.history.clear()
        self.history_view.clear()

    # --- recording -------------------------------------------------------

    def toggle_recording(self) -> None:
        if self._recorder.is_recording:
            # This window has focus, so the text is copied rather than pasted.
            self.stop_recording(transcribe=True, paste=False)
        else:
            self.start_recording("button")

    def start_recording(self, source: str) -> None:
        if self._recorder.is_recording:
            return
        if self._player.is_playing:
            self._player.stop()
        source_kind = self.source
        try:
            if source_kind == "call":
                self._start_call()
            elif source_kind == "speaker":
                # Looked up now, so "Default speakers" follows what Windows plays to.
                self._recorder.start(audio.resolve_speaker(self.settings.speaker_device_name))
            else:
                self._recorder.start(audio.resolve_microphone(self.settings.mic_device_name))
        except Exception as exc:
            log.exception("Could not start recording")
            self._set_status(
                {"speaker": "Speaker error", "call": "Call error"}.get(
                    source_kind, "Microphone error"
                )
            )
            messagebox.showerror(
                "VibeScribe", f"Couldn't start recording:\n{exc}", parent=self.root
            )
            return
        self._recording_source = source
        self._typer = self._new_typer(source, source_kind)
        self._heard_sound = False
        self._warned_silent = False
        self._last_sound = 0.0
        self._tapped = False
        self._inserted_until = 0.0
        self._live = self._start_live()
        self._ready.configure(text="")
        self._set_status(self._recording_status())
        self._refresh_state()

    def _start_live(self) -> LiveRecording:
        """Transcribe the recording just started in chunks, while it's made."""
        sources = [self._recorder, self._others] if self._recording_call else [self._recorder]

        def progress(seconds: float) -> None:
            self.post(lambda: self._on_live_progress(live, seconds))

        typer = self._typer
        on_text = None
        if typer is not None:

            def on_text(text: str, failed: bool) -> None:
                self.post(lambda: self._on_chunk_text(typer, text, failed))

        stream = self.transcriber.stream(self._request(), len(sources), progress, on_text)
        if self._recording_call:
            sizes = chunker.CALL
        elif typer is not None:
            sizes = chunker.LIVE_TYPING
        else:
            sizes = chunker.DICTATION
        live = LiveRecording(sources, stream, sizes)
        live.typer = typer
        self._last_pump = time.monotonic()
        return live

    # --- live typing -----------------------------------------------------

    def _new_typer(self, source: str, kind: str) -> LiveTyper | None:
        """A typer for a recording, if its text is to be typed while it's recorded.

        Only for a dictation started with the hotkey in tap mode (if it's held
        instead, the text waits for its release), not the Record button, which
        leaves this window focused.
        """
        s = self.settings
        if source != "hotkey" or kind == "call":
            return None
        if not (s.toggle_mode and s.live_typing):
            return None
        window = foreground_window()
        if live_typing.is_own_window(window):
            # Keys typed into this window would press its buttons: paste or
            # copy at the end instead, as without live typing.
            log.info("Live typing skipped: VibeScribe itself is in front")
            return None
        return LiveTyper(window)

    def _on_chunk_text(self, typer: LiveTyper, text: str, failed: bool) -> None:
        typer.add(text, failed)
        self._type_pending(typer)

    def _type_pending(self, typer: LiveTyper) -> None:
        text = typer.take(foreground_window(), self.hotkeys.modifiers_held())
        if text:
            self._type(text, typer)
        if typer.has_pending and not self._closing:
            # A modifier is held down: try again in a moment.
            self.root.after(TYPING_RETRY_MS, lambda: self._type_pending(typer))

    def _type(self, text: str, typer: LiveTyper) -> bool:
        """Type ``text`` into the focused app, without the clipboard."""
        # What's typed reaches the global listener too: don't let a typed
        # character that is the hotkey stop the recording.
        self.hotkeys.ignore_injected(TYPING_IGNORE_SECONDS + len(text) / 50)
        pieces = live_typing.words(text)
        i = 0
        try:
            from pynput.keyboard import Controller

            keyboard = Controller()
            for i, piece in enumerate(pieces):
                # A word at a time, so switching windows mid-chunk stops it in time.
                if foreground_window() != typer.window:
                    log.info("Live typing stopped mid-chunk: the focused window changed")
                    typer.not_typed("".join(pieces[i:]), focus_changed=True)
                    return False
                keyboard.type(piece)
        except Exception:
            log.exception("Live typing failed")
            typer.not_typed("".join(pieces[i:]))  # copied with the rest at the end
            return False
        finally:
            self.hotkeys.ignore_injected(TYPING_IGNORE_SECONDS)
        return True

    def _finish_typing(self, typer: LiveTyper, text: str, tries: int = 0) -> None:
        """Type the rest of a transcript typed live, or copy it if that can't be done."""
        end = typer.finish(text, foreground_window(), self.hotkeys.modifiers_held())
        if end.action == "wait" and tries < TYPING_WAIT_TRIES and not self._closing:
            self.root.after(TYPING_RETRY_MS, lambda: self._finish_typing(typer, text, tries + 1))
            return
        if end.action == "type" and self._type(end.text, typer):
            if not self.settings.restore_clipboard:
                # Where a paste would have left it.
                self._cancel_clipboard_restore()
                self.root.clipboard_clear()
                self.root.clipboard_append(text)
            self.toast.show("Inserted at cursor")
            self._inserted_until = time.monotonic() + INSERTED_SECONDS
            self._start_animation()
            return
        if end.action == "wait":
            log.info("Live typing: a modifier key stayed down, so the rest is copied")
        typer.stop()
        # The part not typed (or all of it, if nothing was).
        rest = typer.rest(text) or text
        if typer.focus_changed:
            end = replace(end, reason="focus")
        self._cancel_clipboard_restore()
        self.root.clipboard_clear()
        self.root.clipboard_append(rest)
        if rest == text:
            self.toast.show("Copied to clipboard")
        elif end.reason == "focus":
            self.toast.show("You switched windows, so the rest was copied, not typed")
        else:
            self.toast.show("The rest was copied to the clipboard, not typed")

    def _pump_live(self) -> None:
        try:
            self._live.pump()
        except Exception:
            log.exception("Could not hand on the recording for transcription")

    def _on_live_progress(self, live: LiveRecording, seconds: float) -> None:
        live.transcribed = seconds
        if live is self._live:
            # Still recording: a quiet note on the right of the status row.
            self._ready.configure(text=f"Transcript ready to {levels.format_elapsed(seconds)}")
            if self._state() == "recording" and not self._ready.winfo_ismapped():
                self._refresh_state()
        elif live.job in self._jobs and len(self._jobs) == 1:
            self._set_status(self._transcribing_status(live))

    @staticmethod
    def _transcribing_status(live: LiveRecording) -> str:
        if live.duration < PROGRESS_MIN_SECONDS:
            return "Transcribing\u2026"
        done = levels.format_elapsed(min(live.transcribed, live.duration))
        return f"Transcribed {done} of {levels.format_elapsed(live.duration)}\u2026"

    def _start_call(self) -> None:
        """Start the microphone and the speakers together, as two tracks of one call."""
        speaker = audio.resolve_speaker(self.settings.speaker_device_name)
        mic = audio.resolve_microphone(self.settings.mic_device_name)
        self._others.start(speaker)
        try:
            self._recorder.start(mic)
        except Exception:
            self._others.stop()
            raise
        self._recording_call = True

    def _recording_status(self) -> str:
        if self._recording_call:
            return "Recording call: you and others"
        return "Recording system audio" if self._recorder.is_loopback else "Recording"

    def stop_recording(self, transcribe: bool, paste: bool = True) -> None:
        if not self._recorder.is_recording:
            return
        was_call, self._recording_call = self._recording_call, False
        live, self._live = self._live, None
        try:
            clip = self._recorder.stop()
        except Exception:
            if live is not None:
                live.cancel()  # no transcript is coming, so don't work on its chunks
            raise
        finally:
            self._recording_source = None
            # Stopped even if the mic failed to, so it can't keep recording into the next call.
            others = self._others.stop() if was_call else None
        rests = [clip, others] if was_call else [clip]
        # The last of the audio goes to the stream too; what comes back is each whole track.
        tracks = live.finish(rests) if live is not None else rests
        if was_call:
            self._finish_call(tracks[0], tracks[1], transcribe, live)
            return
        if self._recorder.nothing_played:
            # Don't send silence to Whisper: it tends to invent text for it.
            self._drop_live(live, "Nothing was playing on the speakers.")
            return
        if audio.is_too_short(tracks[0]):
            self._drop_live(live, "Too short. Hold the key while you speak.")
            return
        self._last_audio = tracks[0]
        self._last_call = None
        self._after_recording(live, transcribe, paste)

    def _finish_call(
        self, you: np.ndarray, others: np.ndarray, transcribe: bool, live: LiveRecording | None
    ) -> None:
        if self._others.nothing_played:
            # Nothing to transcribe there; Whisper would only invent text for silence.
            others = np.zeros(0, dtype=you.dtype)
        if audio.is_too_short(you):
            self._drop_live(live, "Too short to transcribe.")
            return
        self._last_call = (you, others)
        self._last_audio = audio.mix(you, others)
        self._after_recording(live, transcribe, paste=False)

    def _drop_live(self, live: LiveRecording | None, message: str) -> None:
        if live is not None:
            live.cancel()
            if live.typer is not None:
                live.typer.stop()
        self._set_status("Ready")
        self._refresh_state()
        self.toast.show(message)

    def _after_recording(self, live: LiveRecording | None, transcribe: bool, paste: bool) -> None:
        if not transcribe:
            if live is not None:
                live.cancel()
                if live.typer is not None:
                    live.typer.stop()
            self._set_status("Ready")
            self._refresh_state()
        elif live is None:
            self.transcribe_last(paste=paste)
        else:
            self._finish_live(live, paste)

    def _finish_live(self, live: LiveRecording, paste: bool) -> None:
        """Wait for the stream's last chunks, then use its transcript like any other."""
        # The engine its chunks used, even if Settings changed it meanwhile.
        meta = self._meta(live.stream.request, live.duration, is_call=live.stream.is_call)
        job = self._start_job()
        live.job = job
        self._streams[job] = live.stream
        if live.typer is not None:
            if not paste:
                # Stopped from this window, which has focus now: type nothing
                # more, and copy only what wasn't typed at the end.
                live.typer.stop(focus_changed=True)
            self._typers[job] = live.typer
        self._set_status(self._transcribing_status(live))
        self._refresh_state()
        live.stream.finish(
            lambda text, err: self.post(lambda: self._on_transcribed(job, text, err, meta, paste))
        )

    def cancel_recording(self) -> None:
        if self._recorder.is_recording:
            was_call, self._recording_call = self._recording_call, False
            live, self._live = self._live, None
            if live is not None:
                live.cancel()
                if live.typer is not None:
                    live.typer.stop()
            try:
                self._recorder.stop()
            finally:
                if was_call:
                    self._others.stop()
            self._recording_source = None
            self._set_status("Ready")
            self._refresh_state()
            self.toast.show("Recording cancelled")

    def _on_hotkey_held(self) -> None:
        """The hotkey is down (past the hold delay): record while it's held.

        In tap mode a recording may already be running, started by a tap; this
        press will stop it when it's released.
        """
        if self._recorder.is_recording:
            self._press_began = False
            return
        self.start_recording("hotkey")
        self._press_began = self._recorder.is_recording

    def _on_hotkey_cancelled(self) -> None:
        # A shortcut such as Right Ctrl+C: drop the recording its press started.
        began, self._press_began = self._press_began, False
        if began and self._recording_source == "hotkey":
            self.cancel_recording()

    def _on_hotkey_toggled(self) -> None:
        """Tap mode: a tap starts a recording, and the next tap stops it."""
        began, self._press_began = self._press_began, False
        if began and self._recording_source == "hotkey":
            self._tapped = True  # started as the key went down; it was a tap: keep going
        elif not self._recorder.is_recording:
            self.start_recording("hotkey")
            self._tapped = self._recorder.is_recording
        elif self._recording_source == "hotkey":
            # As for holding: only the hotkey stops a hotkey recording.
            self.stop_recording(transcribe=True)

    def _on_hotkey_released(self) -> None:
        # Only the hotkey may stop a hotkey recording, and vice versa.
        self._press_began = False
        if self._recording_source == "hotkey":
            self.stop_recording(transcribe=True)

    def toggle_playback(self) -> None:
        if self._player.is_playing:
            self._player.stop()
            return
        if self._last_audio is None:
            return
        self._player.play(self._last_audio)
        self.play_button.set_icon("stop", tooltip="Stop playback")
        self.root.after(100, self._watch_playback)

    def _watch_playback(self) -> None:
        if self._player.is_playing:
            self.root.after(100, self._watch_playback)
        else:
            self.play_button.set_icon("play", tooltip="Play last recording")

    # --- transcription ---------------------------------------------------

    def _on_engine_status(self, text: str) -> None:
        dialog = self._settings_dialog
        if dialog is not None and dialog.win.winfo_exists():
            dialog.refresh_engine_status()
        if text.startswith("Transcribing call") and self._jobs:
            self._set_status(text)  # a call's progress, side by side
            return
        if text.startswith("Transcribing"):
            return  # shown from our own state, which knows about Cancel
        if self._state() == "idle":
            self._set_status(text)

    def _request(self, **tracks: np.ndarray | None) -> Request:
        """A transcription request with the current settings."""
        s = self.settings
        return Request(
            engine=self.engine,
            language=s.language,
            vocabulary=s.vocabulary,
            speakers=s.call_speakers,
            **tracks,
        )

    @staticmethod
    def _meta(request: Request, duration: float, is_call: bool) -> dict:
        """What a history entry records besides the text and the device.

        The device is read from ``_engine`` once the text is back (``_on_transcribed``):
        before that, the model may still be loading, or may fall back to the CPU.
        """
        return {
            "_engine": request.engine,
            "engine": request.engine.id,
            "model": request.engine.model_name,
            "duration": duration,
            "kind": "call" if is_call else "dictation",
        }

    def _start_job(self) -> int:
        job = self._next_job
        self._next_job += 1
        self._jobs.add(job)
        return job

    def transcribe_last(self, paste: bool = False) -> None:
        """Transcribe the last recording in one go. ``paste`` types it into the active app."""
        if self._last_audio is None:
            return
        call = self._last_call
        if call is not None:
            request = self._request(
                audio=audio.to_float32(call[0]), others_audio=audio.to_float32(call[1])
            )
        else:
            request = self._request(audio=audio.to_float32(self._last_audio))
        meta = self._meta(
            request, audio.duration_seconds(self._last_audio), is_call=call is not None
        )
        job = self._start_job()
        self._set_status("Transcribing\u2026")
        self._refresh_state()
        self.transcriber.transcribe(
            request,
            lambda text, err: self.post(lambda: self._on_transcribed(job, text, err, meta, paste)),
        )

    def cancel_transcription(self) -> None:
        """Stop waiting for the transcriptions in flight; their text is thrown away."""
        if not self._jobs:
            return
        self._cancelled |= self._jobs
        for job in self._jobs:
            stream = self._streams.pop(job, None)
            if stream is not None:
                stream.cancel()  # its chunks still waiting are skipped
            typer = self._typers.pop(job, None)
            if typer is not None:
                typer.stop()  # what's typed stays; nothing more is
        self._jobs.clear()
        self._set_status("Ready")
        self._refresh_state()
        self.toast.show("Transcription cancelled")

    def _on_transcribed(
        self, job: int, text: str | None, error: str | None, meta: dict, paste: bool
    ) -> None:
        self._streams.pop(job, None)
        typer = self._typers.pop(job, None)
        if job in self._cancelled:
            self._cancelled.discard(job)
            return
        self._jobs.discard(job)
        if not self._recorder.is_recording:
            self._set_status("Ready")
        self._refresh_state()
        if error:
            self.toast.show("Transcription failed")
            messagebox.showerror("VibeScribe", error, parent=self.root)
            return
        if not text:
            self.toast.show("No speech detected")
            return
        fields = {k: v for k, v in meta.items() if k != "_engine"}
        entry = Entry(text=text, device=meta["_engine"].device_used, **fields)
        self.history.add(entry)
        self.history_view.add(entry)

        s = self.settings
        if entry.is_call:
            # A call transcript is copied, never pasted into whatever has focus.
            self._cancel_clipboard_restore()
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.toast.show("Call transcript copied to clipboard")
            return
        if typer is not None:
            # Typed live (its own setting): the rest is typed too, auto-paste or
            # not, or copied if it can't be (stopped from this window).
            self._finish_typing(typer, text)
            return
        paste = paste and s.auto_paste
        previous = self._clipboard_before_paste() if paste and s.restore_clipboard else None
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()  # hand the clipboard to the OS before pasting
        if paste:
            self.root.after(50, lambda: self._paste(text, previous))
        elif s.auto_paste:
            self.toast.show("Copied to clipboard")
        else:
            self.toast.show("Copied to clipboard. Auto-paste is off in Settings.")

    def _paste(self, text: str, restore: str | None = None) -> None:
        try:
            from pynput.keyboard import Controller, Key

            keyboard = Controller()
            with keyboard.pressed(Key.cmd if sys.platform == "darwin" else Key.ctrl):
                keyboard.tap("v")
        except Exception:
            log.exception("Auto-paste failed")
            self.toast.show("Auto-paste failed. The text is on the clipboard.")
            return  # leave the text on the clipboard so it can be pasted by hand
        self.toast.show("Inserted at cursor")
        self._inserted_until = time.monotonic() + INSERTED_SECONDS
        self._start_animation()
        if restore is not None:
            self._clipboard_to_restore = restore
            self._pasted_text = text
            self._restore_job = self.root.after(CLIPBOARD_RESTORE_MS, self._restore_clipboard)

    # --- clipboard -------------------------------------------------------

    def _clipboard_before_paste(self) -> str | None:
        """The user's clipboard text, or None if it's empty or not text."""
        if self._restore_job is not None:
            # A paste a moment ago hasn't put the user's clipboard back yet;
            # what's on it now is that transcription, not theirs.
            self.root.after_cancel(self._restore_job)
            self._restore_job = None
            return self._clipboard_to_restore
        try:
            return self.root.clipboard_get()
        except tk.TclError:  # empty, or an image or files, which Tk can't read
            return None

    def _restore_clipboard(self) -> None:
        self._restore_job = None
        previous, self._clipboard_to_restore = self._clipboard_to_restore, None
        pasted, self._pasted_text = self._pasted_text, None
        if previous is None:
            return
        try:
            current = self.root.clipboard_get()
        except tk.TclError:
            current = None
        if current != pasted:
            return  # the user copied something else in the meantime; keep it
        self.root.clipboard_clear()
        self.root.clipboard_append(previous)
        self.root.update()

    def _cancel_clipboard_restore(self) -> None:
        if self._restore_job is not None:
            self.root.after_cancel(self._restore_job)
            self._restore_job = None
            self._clipboard_to_restore = None
            self._pasted_text = None

    # --- settings --------------------------------------------------------

    def microphones(self) -> list[audio.InputDevice]:
        try:
            return audio.list_microphones()
        except Exception:
            log.exception("Could not list microphones")
            return []

    def speakers(self) -> list[audio.InputDevice]:
        try:
            return audio.list_loopback_devices()
        except Exception:
            log.exception("Could not list speakers")
            return []

    @property
    def speakers_supported(self) -> bool:
        return self._speakers

    def open_settings(self) -> None:
        from vibescribe.ui.settings_dialog import SettingsDialog

        if self._settings_dialog is not None and self._settings_dialog.win.winfo_exists():
            self._settings_dialog.win.lift()
            self._settings_dialog.win.focus_set()
            return
        self.show_window()
        self._settings_dialog = SettingsDialog(self)

    def update_settings(self, **changes) -> None:
        old = self.settings
        new = replace(old, **changes)
        if asdict(new) == asdict(old):
            return
        self.settings = new
        settings_store.save(new)
        if new.hotkey != old.hotkey or new.toggle_mode != old.toggle_mode:
            self.hotkeys.set_hotkey(new.hotkey, new.toggle_mode)
            self._update_hint()
        engine = self._engines.get(new)
        if engine is not self.engine:
            self.engine = engine
            self.transcriber.use(engine)
        if new.save_history != old.save_history:
            self.history.set_persist(new.save_history)

    # --- what the GPU needs (NVIDIA's libraries, whisper.cpp) ----------------

    def download_gpu_libraries(self) -> None:
        """Download what the GPU switch needs (``self.gpu``), then turn the GPU on.

        Runs on a thread of its own rather than the transcriber's worker: it
        can take minutes, and dictation keeps working on the CPU meanwhile.
        """
        option = self.gpu
        if self._gpu_cancel is not None or option is None:
            return
        cancel = self._gpu_cancel = threading.Event()
        self.gpu_note = None
        self.gpu_download = 0.0
        shown = [-1]

        def progress(done: int, total: int) -> None:
            percent = int(100 * done / total) if total else 0
            if percent != shown[0]:
                shown[0] = percent
                self.post(lambda: self._on_gpu_download_progress(percent))

        def run() -> None:
            error: downloads.DownloadError | None = None
            try:
                downloads.download(option.pack, progress, cancel)
            except downloads.DownloadError as exc:
                error = exc
            except Exception as exc:
                log.exception("Download of %s failed", option.thing)
                error = downloads.DownloadError(f"Couldn't download {option.thing}: {exc}")
            self.post(lambda: self._on_gpu_download_done(error, cancel))

        threading.Thread(target=run, name="gpu-download", daemon=True).start()
        self._on_engine_status(f"Downloading the {option.short}… 0%")

    def cancel_gpu_download(self) -> None:
        if self._gpu_cancel is not None:
            self._gpu_cancel.set()

    def _on_gpu_download_progress(self, percent: int) -> None:
        if self._gpu_cancel is None or self._gpu_cancel.is_set():
            return
        self.gpu_download = percent / 100
        self._on_engine_status(f"Downloading the {self.gpu.short}… {percent}%")

    def _on_gpu_download_done(
        self, error: downloads.DownloadError | None, cancel: threading.Event
    ) -> None:
        self._gpu_cancel = None
        self.gpu_download = None
        if self._closing:
            return
        if error is None and not cancel.is_set():
            if self.settings.use_gpu:
                # On already, but the CPU was used for want of the download.
                self._engines.clear()
                self.engine = self._engines.get(self.settings)
                self.transcriber.use(self.engine)
            else:
                self.update_settings(use_gpu=True)  # loads the model on the GPU
            return
        if error is not None and not isinstance(error, downloads.DownloadCancelled):
            log.warning("%s not downloaded: %s", self.gpu.thing, error)
            self.gpu_note = f"Running on the CPU. {error}"
        self._on_engine_status("Ready" if self.engine.loaded else "Loading…")

    def remove_gpu_libraries(self) -> None:
        """Switch to the CPU and delete the downloaded copy (not pip's or the system's)."""
        if self.gpu is None:
            return
        self.cancel_gpu_download()
        self.update_settings(use_gpu=False)
        removed = downloads.remove(self.gpu.pack)
        self.gpu_note = (
            None
            if removed
            else f"Running on the CPU. The downloaded {self.gpu.short} will be deleted when "
            "VibeScribe next starts."
        )

    def _on_overlay_moved(self, position: tuple[int, int] | None) -> None:
        x, y = position if position is not None else (None, None)
        self.update_settings(overlay_x=x, overlay_y=y)

    def begin_hotkey_capture(
        self, on_update: Callable[[str], None], on_done: Callable[[str | None], None]
    ) -> None:
        self.hotkeys.pause()

        def done(hotkey: str | None) -> None:
            def finish() -> None:
                self._capture = None
                self.hotkeys.resume()
                if hotkey:
                    try:
                        self.update_settings(hotkey=hotkey)
                    except HotkeyError as exc:
                        messagebox.showerror("VibeScribe", str(exc), parent=self.root)
                on_done(hotkey)

            self.post(finish)

        self._capture = HotkeyCapture(
            on_update=lambda h: self.post(lambda: on_update(h)), on_done=done
        )
        try:
            self._capture.start()
        except Exception:
            log.exception("Could not start hotkey capture")
            self._capture = None
            self.hotkeys.resume()
            on_done(None)

    def cancel_hotkey_capture(self) -> None:
        if self._capture is not None:
            self._capture.cancel()

    def _check_accessibility(self) -> None:
        """macOS: once Accessibility is allowed, hide the note and restart the
        hotkey listener, which gets no events if it started without it."""
        if self._closing:
            return
        if not accessibility_trusted():
            self.root.after(ACCESS_CHECK_MS, self._check_accessibility)
            return
        log.info("Accessibility allowed; restarting the hotkey listener")
        self._needs_accessibility = False
        self._access_note.pack_forget()
        try:
            self.hotkeys.restart()
            self._hotkey_ok = True
        except Exception:
            log.exception("Could not restart the global hotkey listener")
            self._hotkey_ok = False
        self._refresh_state()

    # --- window, tray, exit ----------------------------------------------

    def show_window(self) -> None:
        self.overlay.hide()
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def _on_unmap(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self.root.after(MINIMIZE_CHECK_MS[0], self._check_minimized)

    def _check_minimized(self, attempt: int = 0) -> None:
        state = self.root.state()
        if state == "iconic":
            self.overlay.show()
            return
        if attempt + 1 < len(MINIMIZE_CHECK_MS) and (state != "normal" or sys.platform == "darwin"):
            # macOS may say "iconic" only once the Dock animation is over.
            delay = MINIMIZE_CHECK_MS[attempt + 1] - MINIMIZE_CHECK_MS[attempt]
            self.root.after(delay, lambda: self._check_minimized(attempt + 1))
            return
        log.info("Window hidden but not minimized (state %r): no pill", state)

    def _on_map(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self.overlay.hide()

    def _setup_macos_app_menu(self) -> None:
        """Wire the Dock icon and the app menu's Settings and Quit items."""
        try:
            self.root.createcommand("tk::mac::ReopenApplication", self.show_window)
            self.root.createcommand("tk::mac::ShowPreferences", self.open_settings)
            self.root.createcommand("tk::mac::Quit", self.quit)
        except tk.TclError:
            log.debug("Could not set up the macOS app menu", exc_info=True)

    def _start_tray(self) -> None:
        try:
            import pystray
        except Exception:
            log.exception("System tray unavailable")
            return
        items = [
            pystray.MenuItem("Show VibeScribe", lambda: self.post(self.show_window), default=True)
        ]
        if self._speakers:

            def source_item(source: str) -> pystray.MenuItem:
                return pystray.MenuItem(
                    SOURCE_NAMES[source],
                    lambda: self.post(lambda: self.set_source(source)),
                    checked=lambda _item: self.source == source,
                    radio=True,
                )

            listen = pystray.Menu(*(source_item(s) for s in SOURCE_ORDER))
            items.append(pystray.MenuItem("Listen to", listen))
        items += [
            pystray.MenuItem("Settings", lambda: self.post(self.open_settings)),
            pystray.MenuItem("Exit", lambda: self.post(self.quit)),
        ]
        menu = pystray.Menu(*items)
        self._tray = pystray.Icon("VibeScribe", mic_icon(64, theme.ACCENT), "VibeScribe", menu)
        threading.Thread(target=self._tray.run, name="tray", daemon=True).start()

    def quit(self) -> None:
        if self._closing:
            return
        if self._restore_job is not None:
            self.root.after_cancel(self._restore_job)
            # Now rather than after the delay: Tk can't do it once it has exited.
            self._restore_clipboard()
        self._closing = True
        if self._frame_job is not None:
            self.root.after_cancel(self._frame_job)
        for recorder in (self._recorder, self._others):
            if recorder.is_recording:
                try:
                    recorder.stop()
                except Exception:
                    log.exception("Error stopping recorder")
        self.cancel_gpu_download()
        for step in (self.hotkeys.stop, self._player.stop, self.transcriber.shutdown):
            try:
                step()
            except Exception:
                log.debug("Shutdown step failed", exc_info=True)
        if self._capture is not None:
            self._capture.cancel()
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                log.debug("Could not stop tray icon", exc_info=True)
        self.root.destroy()
