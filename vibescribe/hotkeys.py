"""Global push-to-talk hotkey.

The matching logic (``HotkeyMatcher``) is plain Python with no OS hooks, so it
can be unit-tested. ``HotkeyListener`` and ``HotkeyCapture`` connect it to
real key events through pynput, which is imported lazily.

Hotkeys are strings like ``"right ctrl"`` or ``"ctrl+shift+r"``. Generic
modifiers (``ctrl``, ``alt``, ``shift``, ``win``) match either side;
``left ...`` / ``right ...`` match only that key. On macOS, ``alt`` is the
Option key and ``win`` is Command. The middle and side mouse buttons can be
part of a hotkey too: ``"mouse middle"``, ``"mouse back"``, ``"mouse forward"``.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterable

log = logging.getLogger(__name__)


def default_hotkey(platform: str = sys.platform) -> str:
    """The out-of-the-box push-to-talk key for an OS.

    Holding Right Ctrl alone does nothing in Windows or common apps, takes one
    finger, and types no character, so it needs no suppression. Mac laptop
    keyboards have no Right Ctrl, so Macs use Right Option, which is equally
    inert when held alone.
    """
    return "right alt" if platform == "darwin" else "right ctrl"


DEFAULT_HOTKEY = default_hotkey()

# How long a modifier-only hotkey must be held before recording starts. This
# keeps shortcuts like Right Ctrl+C working: pressing C within the delay
# cancels instead of recording.
HOLD_DELAY_SECONDS = 0.15
# Toggle mode: a press of the hotkey up to this long is a tap, which starts or
# stops a recording. Held longer, it's push-to-talk: recording until released.
TAP_MAX_SECONDS = 0.5
# A dictation started with a tap stops by itself after this long without
# speech, in case the second tap is forgotten. (Speaker recordings and calls
# aren't stopped: they can be quiet for a while.)
PAUSE_STOP_SECONDS = 30.0

_SIDED = ("ctrl", "alt", "shift", "win")
MODIFIER_GROUPS: dict[str, frozenset[str]] = {
    m: frozenset({f"left {m}", f"right {m}"}) for m in _SIDED
}
MODIFIER_ORDER: tuple[str, ...] = tuple(
    name for m in _SIDED for name in (m, f"left {m}", f"right {m}")
)
MODIFIERS = frozenset(MODIFIER_ORDER)

# Mouse buttons that can be part of the hotkey. Left and right click are left
# out: they're needed for everything else, and VibeScribe can't keep a click
# from reaching the app under the pointer.
MOUSE_BUTTONS = ("mouse middle", "mouse back", "mouse forward")
_MOUSE_LABELS = {
    "mouse middle": "Middle Mouse Button",
    "mouse back": "Mouse Back Button",
    "mouse forward": "Mouse Forward Button",
}

_ALIASES = {
    "control": "ctrl",
    "left control": "left ctrl",
    "right control": "right ctrl",
    "option": "alt",
    "left option": "left alt",
    "right option": "right alt",
    "alt gr": "right alt",
    "altgr": "right alt",
    "cmd": "win",
    "command": "win",
    "super": "win",
    "windows": "win",
    "left windows": "left win",
    "right windows": "right win",
    "escape": "esc",
    "return": "enter",
    "middle mouse button": "mouse middle",
    "mouse back button": "mouse back",
    "mouse forward button": "mouse forward",
}


class HotkeyError(ValueError):
    pass


def _normalize_token(token: str) -> str:
    token = " ".join(token.strip().lower().split())
    return _ALIASES.get(token, token)


def _order(tokens: Iterable[str]) -> tuple[str, ...]:
    tokens = set(tokens)
    mods = [m for m in MODIFIER_ORDER if m in tokens]
    keys = sorted(t for t in tokens if t not in MODIFIERS)
    return tuple(mods + keys)


def parse_hotkey(text: str) -> tuple[str, ...]:
    """Parse ``"Ctrl + Shift + R"`` into ``("ctrl", "shift", "r")``.

    Modifiers come first in a fixed order, so the result doesn't depend on the
    order the keys were typed or pressed.
    """
    tokens = [_normalize_token(t) for t in text.split("+")]
    if not tokens or any(not t for t in tokens):
        raise HotkeyError(f"Invalid hotkey: {text!r}")
    if len(set(tokens)) != len(tokens):
        raise HotkeyError(f"Hotkey repeats a key: {text!r}")
    if "esc" in tokens:
        raise HotkeyError("Esc can't be part of the hotkey")
    for token in tokens:
        if token.startswith("mouse ") and token not in MOUSE_BUTTONS:
            raise HotkeyError("Only the middle and side mouse buttons can be part of the hotkey")
    return _order(tokens)


def uses_mouse(tokens: Iterable[str]) -> bool:
    """Whether a parsed hotkey includes a mouse button."""
    return any(t in MOUSE_BUTTONS for t in tokens)


def format_hotkey(tokens: Iterable[str]) -> str:
    return "+".join(_order(tokens))


_MAC_LABELS = {"ctrl": "Control", "alt": "Option", "win": "Cmd"}


def _display_token(token: str, platform: str) -> str:
    if token in _MOUSE_LABELS:
        return _MOUSE_LABELS[token]
    if len(token) == 1:
        return token.upper()
    side, _, base = token.rpartition(" ")
    if platform == "darwin" and base in _MAC_LABELS:
        return " ".join(filter(None, (side.title(), _MAC_LABELS[base])))
    return token.title()


def display_hotkey(text: str, platform: str = sys.platform) -> str:
    """Human-readable form, e.g. ``"right ctrl"`` -> ``"Right Ctrl"``.

    On macOS modifiers use Mac names: ``"right alt"`` -> ``"Right Option"``.
    """
    try:
        tokens = parse_hotkey(text)
    except HotkeyError:
        return text
    return " + ".join(_display_token(t, platform) for t in tokens)


def is_modifier_only(tokens: Iterable[str]) -> bool:
    return all(t in MODIFIERS for t in tokens)


def _satisfies(physical: str, token: str) -> bool:
    return physical == token or physical in MODIFIER_GROUPS.get(token, ())


class HotkeyMatcher:
    """State machine that turns key down/up events into recording actions.

    Feed it physical key names (``"left ctrl"``, ``"right ctrl"``, ``"d"``,
    ``"space"``...). Methods return an action string or ``None``:

    - ``"arm"``: a modifier-only hotkey is held; call ``hold_elapsed()`` after
      ``HOLD_DELAY_SECONDS``.
    - ``"start"``: start recording.
    - ``"stop"``: hotkey released; stop recording and transcribe.
    - ``"cancel"``: another key was pressed during a modifier-only hold;
      discard the recording.

    With ``toggle`` the hotkey can also be tapped. Pressing it gives
    ``"arm"`` and ``"start"`` as above (straight away for a hotkey with a
    non-modifier key), whether or not a recording is running: the caller starts
    one if none is. Releasing it gives ``"toggle"`` if it was a tap (up to
    ``TAP_MAX_SECONDS``), which starts or stops a recording, and ``"stop"`` if
    it was held longer, as in push-to-talk. Another key pressed before the
    hold delay makes it a shortcut, ignored; after it, ``"cancel"``.
    """

    IDLE, ARMED, ACTIVE, WAIT_RELEASE = "idle", "armed", "active", "wait_release"

    def __init__(
        self,
        hotkey: str,
        toggle: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tokens = parse_hotkey(hotkey)
        self.modifier_only = is_modifier_only(self.tokens)
        self.toggle = toggle
        self._clock = clock
        self._pressed_at = 0.0
        self.pressed: set[str] = set()
        self.state = self.IDLE

    def _matches(self) -> bool:
        if not self.pressed:
            return False
        every_token_held = all(any(_satisfies(p, t) for p in self.pressed) for t in self.tokens)
        no_extra_keys = all(any(_satisfies(p, t) for t in self.tokens) for p in self.pressed)
        return every_token_held and no_extra_keys

    def _is_hotkey_key(self, name: str) -> bool:
        return any(_satisfies(name, t) for t in self.tokens)

    def modifiers_held(self) -> bool:
        """Whether a modifier key is down, so typed text would turn into shortcuts,
        or a key of the hotkey, held for push-to-talk: text waits for its release."""
        return any(p in MODIFIERS or self._is_hotkey_key(p) for p in self.pressed)

    def key_down(self, name: str) -> str | None:
        if name in self.pressed:  # auto-repeat
            return None
        self.pressed.add(name)
        if self.toggle:
            return self._toggle_down(name)

        if self.state == self.IDLE:
            if self._matches():
                if self.modifier_only:
                    self.state = self.ARMED
                    return "arm"
                self.state = self.ACTIVE
                return "start"
            return None
        if self.state == self.ARMED:
            # Another key joined the modifier: it's a shortcut, not dictation.
            self.state = self.WAIT_RELEASE
            return None
        if self.state == self.ACTIVE and self.modifier_only and not self._is_hotkey_key(name):
            self.state = self.WAIT_RELEASE
            return "cancel"
        return None

    def _toggle_down(self, name: str) -> str | None:
        if self.state == self.IDLE:
            if not self._matches():
                return None
            self._pressed_at = self._clock()
            if self.modifier_only:
                self.state = self.ARMED
                return "arm"
            self.state = self.ACTIVE
            return "start"
        if self.state == self.ARMED:
            self.state = self.WAIT_RELEASE  # another key joined: a shortcut
            return None
        if self.state == self.ACTIVE and self.modifier_only and not self._is_hotkey_key(name):
            self.state = self.WAIT_RELEASE
            return "cancel"
        return None

    def key_up(self, name: str) -> str | None:
        self.pressed.discard(name)
        if self.toggle:
            return self._toggle_up(name)
        action = None
        if self.state == self.ACTIVE and self._is_hotkey_key(name):
            self.state = self.WAIT_RELEASE
            action = "stop"
        elif self.state == self.ARMED:
            self.state = self.WAIT_RELEASE
        if self.state == self.WAIT_RELEASE and not self.pressed:
            self.state = self.IDLE
        return action

    def _toggle_up(self, name: str) -> str | None:
        action = None
        if self.state in (self.ARMED, self.ACTIVE) and self._is_hotkey_key(name):
            self.state = self.WAIT_RELEASE
            tap = self._clock() - self._pressed_at <= TAP_MAX_SECONDS
            action = "toggle" if tap else "stop"
        if self.state == self.WAIT_RELEASE and not self.pressed:
            self.state = self.IDLE
        return action

    def hold_elapsed(self) -> str | None:
        if self.state == self.ARMED and self._matches():
            self.state = self.ACTIVE
            return "start"
        return None

    def carry_over(self, other: HotkeyMatcher) -> None:
        """Take over the keys held and the press in progress from ``other``."""
        self.pressed = set(other.pressed)
        self.state = other.state
        self._pressed_at = other._pressed_at

    def reset(self) -> None:
        self.pressed.clear()
        self.state = self.IDLE


# --- pynput integration -------------------------------------------------------


def key_name(key) -> str | None:  # noqa: ANN001 - pynput Key or KeyCode
    """Physical key name for a pynput key, or None if it can't be named."""
    from pynput import keyboard

    special = {
        keyboard.Key.ctrl: "left ctrl",
        keyboard.Key.ctrl_l: "left ctrl",
        keyboard.Key.ctrl_r: "right ctrl",
        keyboard.Key.alt: "left alt",
        keyboard.Key.alt_l: "left alt",
        keyboard.Key.alt_r: "right alt",
        keyboard.Key.alt_gr: "right alt",
        keyboard.Key.shift: "left shift",
        keyboard.Key.shift_l: "left shift",
        keyboard.Key.shift_r: "right shift",
        keyboard.Key.cmd: "left win",
        keyboard.Key.cmd_l: "left win",
        keyboard.Key.cmd_r: "right win",
    }
    if key in special:
        return special[key]
    if isinstance(key, keyboard.Key):
        return _normalize_token(key.name.replace("_", " "))
    return char_key_name(getattr(key, "vk", None), getattr(key, "char", None))


# macOS key codes for letters and digits (physical positions on an ANSI
# keyboard). Unlike Windows virtual-key codes they are not ASCII.
_MAC_KEYCODES = {
    0: "a", 1: "s", 2: "d", 3: "f", 4: "h", 5: "g", 6: "z", 7: "x", 8: "c", 9: "v",
    11: "b", 12: "q", 13: "w", 14: "e", 15: "r", 16: "y", 17: "t", 18: "1", 19: "2",
    20: "3", 21: "4", 22: "6", 23: "5", 25: "9", 26: "7", 28: "8", 29: "0", 31: "o",
    32: "u", 34: "i", 35: "p", 37: "l", 38: "j", 40: "k", 45: "n", 46: "m",
}  # fmt: skip


def char_key_name(vk: int | None, char: str | None, platform: str = sys.platform) -> str | None:
    """Name a non-special key from its key code and the character it typed."""
    if platform == "darwin":
        # Option and Ctrl change the character (Option+D types "∂"), so fall
        # back to the key code when the character isn't a plain letter or digit.
        if char and char.isascii() and char.isalnum():
            return char.lower()
        if vk in _MAC_KEYCODES:
            return _MAC_KEYCODES[vk]
    elif vk is not None and (0x41 <= vk <= 0x5A or 0x30 <= vk <= 0x39):
        # Windows virtual-key codes (and X keysyms) for letters and digits.
        # These are reliable even when Ctrl turns the character into a
        # control character.
        return chr(vk).lower()
    if char and char.isprintable():
        return char.lower()
    return f"vk{vk}" if vk is not None else None


# pynput's button names (Windows: x1/x2; Linux: button8/button9 are the side
# buttons) and macOS button numbers, for the buttons a hotkey can use.
_PYNPUT_MOUSE_NAMES = {
    "middle": "mouse middle",
    "x1": "mouse back",
    "x2": "mouse forward",
    "button8": "mouse back",
    "button9": "mouse forward",
}
_MAC_MOUSE_NUMBERS = {2: "mouse middle", 3: "mouse back", 4: "mouse forward"}


def mouse_button_name(button) -> str | None:  # noqa: ANN001 - pynput Button
    """Hotkey name for a pynput mouse button, or None for left, right and others."""
    return _PYNPUT_MOUSE_NAMES.get(getattr(button, "name", None) or "")


def mouse_listener(on_button: Callable[[str, bool, bool], None]):  # noqa: ANN201
    """A pynput listener for the mouse buttons a hotkey can use.

    Calls ``on_button(name, down, injected)``. On macOS pynput reports every
    button past the second as "middle", so this listens to those buttons itself
    and reads the button number; it also skips pointer moves, which a hotkey
    doesn't need.
    """
    if sys.platform == "darwin":
        import Quartz
        from pynput.mouse import _darwin

        class OtherButtonListener(_darwin.Listener):
            _EVENTS = Quartz.CGEventMaskBit(Quartz.kCGEventOtherMouseDown) | Quartz.CGEventMaskBit(
                Quartz.kCGEventOtherMouseUp
            )

            def _handle_message(self, _proxy, event_type, event, _refcon, injected):  # noqa: ANN001
                number = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGMouseEventButtonNumber)
                name = _MAC_MOUSE_NUMBERS.get(number)
                if name is not None:
                    on_button(name, event_type == Quartz.kCGEventOtherMouseDown, bool(injected))

        return OtherButtonListener()

    from pynput import mouse

    def on_click(_x, _y, button, pressed, injected=False) -> None:  # noqa: ANN001
        name = mouse_button_name(button)
        if name is not None:
            on_button(name, pressed, bool(injected))

    return mouse.Listener(on_click=on_click)


def _prepare_macos_listener() -> None:
    """Read the keyboard layout on the main thread before pynput needs it.

    pynput's macOS listener reads the layout when its thread starts, and macOS
    14+ kills the process when those input-source APIs are called off the main
    thread. Read it once here (``start()`` runs on the Tk main thread) and give
    pynput the cached value.
    """
    if sys.platform != "darwin":
        return
    from pynput.keyboard import _darwin

    if getattr(_darwin, "_vibescribe_layout", None) is not None:
        return
    with _darwin.keycode_context() as layout:
        pass

    @contextlib.contextmanager
    def cached_keycode_context():
        yield layout

    _darwin.keycode_context = cached_keycode_context
    _darwin._vibescribe_layout = layout


def accessibility_trusted(prompt: bool = False) -> bool:
    """Whether macOS lets this app watch the keyboard and send keystrokes.

    Always True on other systems. With ``prompt``, macOS shows its dialog that
    leads the user to System Settings > Privacy & Security > Accessibility
    (macOS may skip it, e.g. when an older build is still in the list). If the
    check itself fails, it's logged and the answer is False, so the window keeps
    explaining how to allow it rather than hiding the problem.
    """
    if sys.platform != "darwin":
        return True
    try:
        import HIServices

        if prompt:
            options = {HIServices.kAXTrustedCheckOptionPrompt: True}
            return bool(HIServices.AXIsProcessTrustedWithOptions(options))
        return bool(HIServices.AXIsProcessTrusted())
    except Exception:
        global _access_check_failed
        if not _access_check_failed:
            log.warning("Could not check Accessibility permission", exc_info=True)
            _access_check_failed = True
        return False


_access_check_failed = False

ACCESSIBILITY_SETTINGS_URL = (
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
)


def open_accessibility_settings() -> bool:
    """Open System Settings > Privacy & Security > Accessibility (macOS)."""
    import subprocess

    try:
        subprocess.run(["open", ACCESSIBILITY_SETTINGS_URL], check=True, timeout=10)
        return True
    except (OSError, subprocess.SubprocessError):
        log.warning("Could not open the Accessibility settings", exc_info=True)
        return False


class HotkeyListener:
    """Listens globally and calls ``on_start`` / ``on_stop`` / ``on_cancel``,
    or ``on_toggle`` in toggle mode.

    Callbacks run on the listener thread; they must hand work to the UI thread.
    """

    def __init__(
        self,
        hotkey: str,
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        on_cancel: Callable[[], None],
        on_toggle: Callable[[], None] = lambda: None,
        toggle: bool = False,
    ) -> None:
        self._matcher = HotkeyMatcher(hotkey, toggle)
        self._callbacks = {
            "start": on_start,
            "stop": on_stop,
            "cancel": on_cancel,
            "toggle": on_toggle,
        }
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._listener = None
        self._mouse = None  # only while the hotkey has a mouse button
        self._paused = False
        # Until when key events sent by a program (not the keyboard) are ignored.
        self._ignore_injected_until = 0.0

    def start(self) -> None:
        """Start listening. Call on the main thread."""
        from pynput import keyboard

        _prepare_macos_listener()
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()
        self._sync_mouse()

    def restart(self) -> None:
        """Start listening again, e.g. once macOS allows Accessibility: a listener
        started without it never gets any events. Call on the main thread."""
        self.stop()
        with self._lock:
            self._matcher.reset()
        self.start()

    def _sync_mouse(self) -> None:
        """Listen to the mouse only while the hotkey uses a mouse button."""
        wanted = uses_mouse(self._matcher.tokens) and self._listener is not None
        if wanted and self._mouse is None:
            try:
                self._mouse = mouse_listener(self._on_mouse)
                self._mouse.daemon = True
                self._mouse.start()
            except Exception:
                log.exception("Could not listen to the mouse buttons")
                self._mouse = None
        elif not wanted and self._mouse is not None:
            self._mouse.stop()
            self._mouse = None

    def ignore_injected(self, seconds: float) -> None:
        """Ignore key events sent by a program for the next ``seconds``, such as our own typing.

        Only for a while: tools that remap keys (AutoHotkey, say) send them the
        same way, and their hotkey must keep working.
        """
        self._ignore_injected_until = time.monotonic() + seconds

    def ignores(self, injected: bool) -> bool:
        return injected and time.monotonic() < self._ignore_injected_until

    def stop(self) -> None:
        self._cancel_timer()
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._sync_mouse()

    def set_hotkey(self, hotkey: str, toggle: bool | None = None) -> None:
        with self._lock:
            self._cancel_timer()
            old = self._matcher
            toggle = old.toggle if toggle is None else toggle
            self._matcher = HotkeyMatcher(hotkey, toggle)
            if self._matcher.tokens == old.tokens:
                # Only tap mode changed: a press going on (holding a recording)
                # still ends with its release.
                self._matcher.carry_over(old)
        self._sync_mouse()

    def modifiers_held(self) -> bool:
        """Whether a modifier key is down right now, as far as the listener has seen."""
        with self._lock:
            return self._matcher.modifiers_held()

    def pause(self) -> None:
        """Ignore key events (e.g. while the user records a new hotkey)."""
        with self._lock:
            self._paused = True
            self._cancel_timer()
            self._matcher.reset()

    def resume(self) -> None:
        with self._lock:
            self._matcher.reset()
            self._paused = False

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _dispatch(self, action: str | None) -> None:
        if action == "arm":
            self._cancel_timer()
            self._timer = threading.Timer(HOLD_DELAY_SECONDS, self._on_hold_elapsed)
            self._timer.daemon = True
            self._timer.start()
        elif action in self._callbacks:
            if action != "start":
                self._cancel_timer()
            try:
                self._callbacks[action]()
            except Exception:
                log.exception("Hotkey callback %r failed", action)

    def _handle(self, key, down: bool, injected: bool = False) -> None:  # noqa: ANN001
        name = key_name(key)
        if name is not None:
            self._handle_name(name, down, injected)

    def _on_mouse(self, name: str, down: bool, injected: bool) -> None:
        self._handle_name(name, down, injected)

    def _handle_name(self, name: str, down: bool, injected: bool = False) -> None:
        if self.ignores(injected):
            return
        with self._lock:
            if self._paused:
                return
            action = self._matcher.key_down(name) if down else self._matcher.key_up(name)
            self._dispatch(action)

    # pynput 1.8+ says whether an event was sent by a program (Windows, macOS).
    def _on_press(self, key, injected: bool = False) -> None:  # noqa: ANN001
        self._handle(key, down=True, injected=injected)

    def _on_release(self, key, injected: bool = False) -> None:  # noqa: ANN001
        self._handle(key, down=False, injected=injected)

    def _on_hold_elapsed(self) -> None:
        with self._lock:
            self._timer = None
            if not self._paused:
                self._dispatch(self._matcher.hold_elapsed())


class HotkeyCapture:
    """Records the next key combination the user presses.

    Finishes when the first key is released and calls ``on_done(hotkey)``, or
    ``on_done(None)`` if the user pressed Esc. The middle and side mouse buttons
    count as keys, so a hotkey can be a mouse button, alone or with modifiers.
    Runs on pynput threads.
    """

    def __init__(
        self,
        on_update: Callable[[str], None],
        on_done: Callable[[str | None], None],
    ) -> None:
        self._on_update = on_update
        self._on_done = on_done
        self._pressed: list[str] = []
        self._finished = False
        self._listener = None
        self._mouse = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start listening. Call on the main thread."""
        from pynput import keyboard

        _prepare_macos_listener()
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()
        try:
            self._mouse = mouse_listener(self._on_mouse)
            self._mouse.daemon = True
            self._mouse.start()
        except Exception:
            log.warning("Could not listen to the mouse buttons", exc_info=True)
            self._mouse = None

    def cancel(self) -> None:
        self._finish(None)

    def _finish(self, result: str | None) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
        for listener in (self._listener, self._mouse):
            if listener is not None:
                listener.stop()
        self._on_done(result)

    def _on_press(self, key) -> None:  # noqa: ANN001
        name = key_name(key)
        if name is not None:
            self._down(name)

    def _on_release(self, key) -> None:  # noqa: ANN001
        self._up()

    def _on_mouse(self, name: str, down: bool, injected: bool) -> None:
        if injected:
            return
        if down:
            self._down(name)
        else:
            self._up()

    def _down(self, name: str) -> None:
        if self._finished:
            return
        if name == "esc":
            self._finish(None)
            return
        if name not in self._pressed:
            self._pressed.append(name)
            self._on_update(captured_hotkey(self._pressed))

    def _up(self) -> None:
        if self._pressed and not self._finished:
            self._finish(captured_hotkey(self._pressed))


def captured_hotkey(pressed: Iterable[str]) -> str:
    """Turn captured physical keys into a hotkey string.

    A lone modifier keeps its side (``"right ctrl"``), since that's what makes
    it a safe push-to-talk key. In a combination like Left Ctrl + D the side
    doesn't matter, so it becomes ``"ctrl+d"``.
    """
    pressed = list(pressed)
    if is_modifier_only(pressed):
        return format_hotkey(pressed)
    return format_hotkey({_without_side(p) for p in pressed})


def _without_side(name: str) -> str:
    side, _, base = name.partition(" ")
    return base if side in ("left", "right") and base in _SIDED else name
