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
from tkinter import messagebox, ttk

import numpy as np
from PIL import ImageTk

from vibescribe import audio, levels
from vibescribe import settings as settings_store
from vibescribe.history import Entry, History
from vibescribe.hotkeys import (
    HotkeyCapture,
    HotkeyError,
    HotkeyListener,
    accessibility_trusted,
    display_hotkey,
)
from vibescribe.paths import asset
from vibescribe.settings import Settings
from vibescribe.transcriber import Request, Transcriber
from vibescribe.ui import theme
from vibescribe.ui.history_view import HistoryView
from vibescribe.ui.icons import gradient_text, mic_icon
from vibescribe.ui.overlay import WaveOverlay
from vibescribe.ui.waveform import Waveform

log = logging.getLogger(__name__)

POLL_MS = 30
FRAME_MS = 40  # waveform animation, about 25 frames a second
# How long the target app gets to read the clipboard before it's put back.
CLIPBOARD_RESTORE_MS = 500
# Warn if the mic has been silent this long into a recording.
SILENT_MIC_SECONDS = 2.5


class MainWindow:
    def __init__(self, root: tk.Tk, settings: Settings, scale: float = 1.0) -> None:
        self.root = root
        self.settings = settings
        self.scale = scale
        self.font_family = theme.apply_theme(root)

        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._recorder = audio.Recorder()
        self._player = audio.Player()
        self._last_audio: np.ndarray | None = None
        self._recording_source: str | None = None  # "button" or "hotkey"
        self._capture: HotkeyCapture | None = None
        self._settings_dialog = None
        self._tray = None
        self._closing = False
        self._pending = 0  # transcriptions in flight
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
            self._px(168),
            self._px(40),
            overlay_position,
            on_open=self.show_window,
            on_exit=self.quit,
            on_moved=self._on_overlay_moved,
        )
        root.bind("<Unmap>", self._on_unmap)
        root.bind("<Map>", self._on_map)
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.transcriber = Transcriber(on_status=lambda t: self.post(lambda: self._set_status(t)))
        if settings.engine == "local":
            self.transcriber.load_model(settings.model)
        else:
            self._set_status("Ready")

        self.hotkeys = HotkeyListener(
            settings.hotkey,
            on_start=lambda: self.post(lambda: self.start_recording("hotkey")),
            on_stop=lambda: self.post(self._on_hotkey_released),
            on_cancel=lambda: self.post(self._on_hotkey_cancelled),
        )
        try:
            self.hotkeys.start()
        except Exception:
            log.exception("Could not start the global hotkey listener")
            self._set_status("Global hotkey unavailable; use the Record button")

        if sys.platform == "darwin":
            self._setup_macos_app_menu()
        else:
            self._start_tray()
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
        f = self.font_family
        main = ttk.Frame(self.root, padding=self._px(28))
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x", pady=(0, self._px(20)))
        self._title_img = ImageTk.PhotoImage(
            gradient_text("VibeScribe", self._px(30), (74, 158, 255), (255, 105, 180))
        )
        ttk.Label(header, image=self._title_img).pack()
        ttk.Label(header, text="Voice to text, right where you type", style="Muted.TLabel").pack(
            pady=(self._px(2), 0)
        )

        self.status_var = tk.StringVar(value="Starting…")
        ttk.Label(main, textvariable=self.status_var, style="Status.TLabel", anchor="center").pack(
            fill="x", pady=(0, self._px(4))
        )
        self.wave = Waveform(
            main,
            self._px(380),
            self._px(52),
            bars=41,
            timer_font=(f, 10),
            timer_width=self._px(44),
        )
        self.wave.pack(pady=(0, self._px(10)))

        buttons = ttk.Frame(main)
        buttons.pack(pady=(0, self._px(16)))
        self.record_button = ttk.Button(
            buttons, text="Record", style="Accent.TButton", width=16, command=self.toggle_recording
        )
        self.record_button.pack(side="left")
        self.play_button = ttk.Button(
            buttons, text="Play", width=12, state="disabled", command=self.toggle_playback
        )
        self.play_button.pack(side="left", padx=self._px(8))
        self.transcribe_button = ttk.Button(
            buttons, text="Transcribe", width=12, state="disabled", command=self.transcribe_last
        )
        self.transcribe_button.pack(side="left")
        ttk.Button(
            buttons, text="⚙", style="Icon.TButton", width=3, command=self.open_settings
        ).pack(side="left", padx=(self._px(8), 0))

        self.hint_var = tk.StringVar()
        ttk.Label(main, textvariable=self.hint_var, style="Muted.TLabel", anchor="center").pack(
            fill="x", pady=(0, self._px(12))
        )
        self._update_hint()

        output = ttk.Frame(main)
        output.pack(fill="both", expand=True)
        output.columnconfigure(0, weight=1)
        output.rowconfigure(1, weight=1)
        ttk.Label(output, text="Transcriptions").grid(row=0, column=0, sticky="w")
        ttk.Button(output, text="Clear", command=self._clear_history).grid(
            row=0, column=1, sticky="e", pady=(0, self._px(6))
        )
        self.history_view = HistoryView(
            output,
            f,
            self._px,
            on_copy=self._copy_entry,
            on_delete=self._delete_entry,
        )
        self.history_view.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.history_view.set_entries(self.history.entries)

    def _update_hint(self) -> None:
        if self._needs_accessibility:
            self.hint_var.set(
                "To use the hotkey, allow VibeScribe in System Settings > Privacy & Security"
                " > Accessibility, then restart it"
            )
            return
        self.hint_var.set(f"Hold {display_hotkey(self.settings.hotkey)} anywhere to dictate")

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _refresh_state(self) -> None:
        """Visual state shared by the overlay and tray: idle/recording/processing."""
        if self._recorder.is_recording:
            state = "recording"
        elif self._pending > 0:
            state = "processing"
        else:
            state = "idle"
        self._start_animation()
        if self._tray is not None:
            try:
                self._tray.icon = mic_icon(64, theme.STATE_COLORS[state])
            except Exception:
                log.debug("Could not update tray icon", exc_info=True)

    # --- waveform --------------------------------------------------------

    def _start_animation(self) -> None:
        if self._frame_job is None and not self._closing:
            self._frame_job = self.root.after(0, self._animate)

    def _animate(self) -> None:
        """One frame for both waveforms. Stops itself once the app is idle."""
        self._frame_job = None
        waves = (self.wave, self.overlay.wave)
        if self._recorder.is_recording:
            level = self._recorder.take_level()
            elapsed = self._recorder.elapsed
            for wave in waves:
                wave.show_recording(level, elapsed)
            self._check_silent_mic(level, elapsed)
        elif self._pending > 0:
            t = time.monotonic()
            for wave in waves:
                wave.show_processing(t)
        else:
            for wave in waves:
                wave.show_idle()
            return
        self._frame_job = self.root.after(FRAME_MS, self._animate)

    def _check_silent_mic(self, level: float, elapsed: float) -> None:
        """Point at the mic setting when nothing is coming through."""
        if level > levels.SILENCE:
            self._heard_sound = True
            if self._warned_silent:
                self._warned_silent = False
                self._set_status("Recording…")
        elif not self._heard_sound and not self._warned_silent and elapsed > SILENT_MIC_SECONDS:
            self._warned_silent = True
            self._set_status("Can't hear anything. Check the microphone in Settings.")

    # --- history ---------------------------------------------------------

    def _copy_entry(self, entry: Entry) -> None:
        self._cancel_clipboard_restore()
        self.root.clipboard_clear()
        self.root.clipboard_append(entry.text)
        self._set_status("Copied to clipboard")

    def _delete_entry(self, entry: Entry) -> None:
        self.history.delete(entry.id)
        self.history_view.remove(entry.id)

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
        self.history.clear()
        self.history_view.clear()

    # --- recording -------------------------------------------------------

    def toggle_recording(self) -> None:
        if self._recorder.is_recording:
            self.stop_recording(transcribe=False)
        else:
            self.start_recording("button")

    def start_recording(self, source: str) -> None:
        if self._recorder.is_recording:
            return
        if self._player.is_playing:
            self._player.stop()
        try:
            self._recorder.start(audio.resolve_device(self.settings.device_name))
        except Exception as exc:
            log.exception("Could not start recording")
            self._set_status("Microphone error")
            messagebox.showerror(
                "VibeScribe", f"Couldn't start recording:\n{exc}", parent=self.root
            )
            return
        self._recording_source = source
        self._heard_sound = False
        self._warned_silent = False
        self.record_button.configure(text="Stop", style="Recording.TButton")
        self._set_status("Recording…")
        self._refresh_state()

    def stop_recording(self, transcribe: bool) -> None:
        if not self._recorder.is_recording:
            return
        try:
            clip = self._recorder.stop()
        finally:
            self._recording_source = None
            self.record_button.configure(text="Record", style="Accent.TButton")
            self._refresh_state()
        if audio.is_too_short(clip):
            self._set_status("Too short. Hold the key while you speak.")
            return
        self._last_audio = clip
        self.play_button.configure(state="normal")
        self.transcribe_button.configure(state="normal")
        if transcribe:
            self.transcribe_last()
        else:
            self._set_status(f"Recorded {audio.duration_seconds(clip):.1f}s")

    def cancel_recording(self) -> None:
        if self._recorder.is_recording:
            self._recorder.stop()
            self._recording_source = None
            self.record_button.configure(text="Record", style="Accent.TButton")
            self._refresh_state()
            self._set_status("Cancelled")

    def _on_hotkey_cancelled(self) -> None:
        if self._recording_source == "hotkey":
            self.cancel_recording()

    def _on_hotkey_released(self) -> None:
        # Only the hotkey may stop a hotkey recording, and vice versa.
        if self._recording_source == "hotkey":
            self.stop_recording(transcribe=True)

    def toggle_playback(self) -> None:
        if self._player.is_playing:
            self._player.stop()
            return
        if self._last_audio is None:
            return
        self._player.play(self._last_audio)
        self.play_button.configure(text="Stop")
        self.root.after(100, self._watch_playback)

    def _watch_playback(self) -> None:
        if self._player.is_playing:
            self.root.after(100, self._watch_playback)
        else:
            self.play_button.configure(text="Play")

    # --- transcription ---------------------------------------------------

    def transcribe_last(self) -> None:
        if self._last_audio is None:
            return
        s = self.settings
        request = Request(
            audio=self._last_audio,
            engine=s.engine,
            language=s.language,
            vocabulary=s.vocabulary,
            cloud_base_url=s.cloud_base_url,
            cloud_model=s.cloud_model,
        )
        model = s.cloud_model if s.engine == "cloud" else (self.transcriber.model_name or s.model)
        meta = {
            "engine": s.engine,
            "model": model,
            "duration": audio.duration_seconds(self._last_audio),
        }
        self._pending += 1
        self._refresh_state()
        self.transcribe_button.configure(state="disabled")
        self.transcriber.transcribe(
            request, lambda text, err: self.post(lambda: self._on_transcribed(text, err, meta))
        )

    def _on_transcribed(self, text: str | None, error: str | None, meta: dict) -> None:
        self._pending -= 1
        self._refresh_state()
        self.transcribe_button.configure(state="normal")
        if error:
            self._set_status("Transcription failed")
            messagebox.showerror("VibeScribe", error, parent=self.root)
            return
        if not text:
            self._set_status("No speech detected")
            return
        entry = Entry(text=text, **meta)
        self.history.add(entry)
        self.history_view.add(entry)

        s = self.settings
        previous = self._clipboard_before_paste() if s.auto_paste and s.restore_clipboard else None
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()  # hand the clipboard to the OS before pasting
        if s.auto_paste:
            self.root.after(50, lambda: self._paste(text, previous))
            self._set_status("Pasted")
        else:
            self._set_status("Copied to clipboard (auto-paste is off in Settings)")

    def _paste(self, text: str, restore: str | None = None) -> None:
        try:
            from pynput.keyboard import Controller, Key

            keyboard = Controller()
            with keyboard.pressed(Key.cmd if sys.platform == "darwin" else Key.ctrl):
                keyboard.tap("v")
        except Exception:
            log.exception("Auto-paste failed")
            self._set_status("Copied to clipboard (auto-paste failed)")
            return  # leave the text on the clipboard so it can be pasted by hand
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

    def input_devices(self) -> list[audio.InputDevice]:
        try:
            return audio.list_input_devices()
        except Exception:
            log.exception("Could not list audio devices")
            return []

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
        if new.hotkey != old.hotkey:
            self.hotkeys.set_hotkey(new.hotkey)
            self._update_hint()
        local_now = new.engine == "local"
        if local_now and (new.model != old.model or old.engine != "local"):
            self.transcriber.load_model(new.model)
        elif not local_now and old.engine == "local":
            self._set_status("Ready (cloud)")
        if new.save_history != old.save_history:
            self.history.set_persist(new.save_history)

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

    # --- window, tray, exit ----------------------------------------------

    def show_window(self) -> None:
        self.overlay.hide()
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def _on_unmap(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self.root.after(100, self._check_minimized)

    def _check_minimized(self) -> None:
        if self.root.state() == "iconic":
            self.overlay.show()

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
        menu = pystray.Menu(
            pystray.MenuItem("Show VibeScribe", lambda: self.post(self.show_window), default=True),
            pystray.MenuItem("Settings", lambda: self.post(self.open_settings)),
            pystray.MenuItem("Exit", lambda: self.post(self.quit)),
        )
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
        if self._recorder.is_recording:
            try:
                self._recorder.stop()
            except Exception:
                log.exception("Error stopping recorder")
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
