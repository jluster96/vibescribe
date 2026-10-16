"""Global push-to-talk hotkey.

The matching logic (``HotkeyMatcher``) is plain Python with no OS hooks, so it
can be unit-tested. ``HotkeyListener`` and ``HotkeyCapture`` connect it to
real key events through pynput, which is imported lazily.

Hotkeys are strings like ``"right ctrl"`` or ``"ctrl+shift+r"``. Generic
modifiers (``ctrl``, ``alt``, ``shift``, ``win``) match either side;
``left ...`` / ``right ...`` match only that key.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable

log = logging.getLogger(__name__)

# Holding Right Ctrl alone does nothing in Windows or common apps, takes one
# finger, and types no character, so it needs no suppression.
DEFAULT_HOTKEY = "right ctrl"

# How long a modifier-only hotkey must be held before recording starts. This
# keeps shortcuts like Right Ctrl+C working: pressing C within the delay
# cancels instead of recording.
HOLD_DELAY_SECONDS = 0.15

_SIDED = ("ctrl", "alt", "shift", "win")
MODIFIER_GROUPS: dict[str, frozenset[str]] = {
    m: frozenset({f"left {m}", f"right {m}"}) for m in _SIDED
}
MODIFIER_ORDER: tuple[str, ...] = tuple(
    name for m in _SIDED for name in (m, f"left {m}", f"right {m}")
)
MODIFIERS = frozenset(MODIFIER_ORDER)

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
    return _order(tokens)


def format_hotkey(tokens: Iterable[str]) -> str:
    return "+".join(_order(tokens))


def display_hotkey(text: str) -> str:
    """Human-readable form, e.g. ``"right ctrl"`` -> ``"Right Ctrl"``."""
    try:
        tokens = parse_hotkey(text)
    except HotkeyError:
        return text
    return " + ".join(t.title() if len(t) > 1 else t.upper() for t in tokens)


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
    """

    IDLE, ARMED, ACTIVE, WAIT_RELEASE = "idle", "armed", "active", "wait_release"

    def __init__(self, hotkey: str) -> None:
        self.tokens = parse_hotkey(hotkey)
        self.modifier_only = is_modifier_only(self.tokens)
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

    def key_down(self, name: str) -> str | None:
        if name in self.pressed:  # auto-repeat
            return None
        self.pressed.add(name)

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

    def key_up(self, name: str) -> str | None:
        self.pressed.discard(name)
        action = None
        if self.state == self.ACTIVE and self._is_hotkey_key(name):
            self.state = self.WAIT_RELEASE
            action = "stop"
        elif self.state == self.ARMED:
            self.state = self.WAIT_RELEASE
        if self.state == self.WAIT_RELEASE and not self.pressed:
            self.state = self.IDLE
        return action

    def hold_elapsed(self) -> str | None:
        if self.state == self.ARMED and self._matches():
            self.state = self.ACTIVE
            return "start"
        return None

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
    vk = getattr(key, "vk", None)
    # Windows virtual-key codes for letters and digits. These are reliable even
    # when Ctrl is held, which turns key.char into a control character.
    if vk is not None and (0x41 <= vk <= 0x5A or 0x30 <= vk <= 0x39):
        return chr(vk).lower()
    char = getattr(key, "char", None)
    if char and char.isprintable():
        return char.lower()
    return f"vk{vk}" if vk is not None else None


class HotkeyListener:
    """Listens globally and calls ``on_start`` / ``on_stop`` / ``on_cancel``.

    Callbacks run on the listener thread; they must hand work to the UI thread.
    """

    def __init__(
        self,
        hotkey: str,
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        on_cancel: Callable[[], None],
    ) -> None:
        self._matcher = HotkeyMatcher(hotkey)
        self._callbacks = {"start": on_start, "stop": on_stop, "cancel": on_cancel}
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._listener = None
        self._paused = False

    def start(self) -> None:
        from pynput import keyboard

        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        self._cancel_timer()
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def set_hotkey(self, hotkey: str) -> None:
        with self._lock:
            self._cancel_timer()
            self._matcher = HotkeyMatcher(hotkey)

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

    def _handle(self, key, down: bool) -> None:  # noqa: ANN001
        name = key_name(key)
        if name is None:
            return
        with self._lock:
            if self._paused:
                return
            action = self._matcher.key_down(name) if down else self._matcher.key_up(name)
            self._dispatch(action)

    def _on_press(self, key) -> None:  # noqa: ANN001
        self._handle(key, down=True)

    def _on_release(self, key) -> None:  # noqa: ANN001
        self._handle(key, down=False)

    def _on_hold_elapsed(self) -> None:
        with self._lock:
            self._timer = None
            if not self._paused:
                self._dispatch(self._matcher.hold_elapsed())


class HotkeyCapture:
    """Records the next key combination the user presses.

    Finishes when the first key is released and calls ``on_done(hotkey)``, or
    ``on_done(None)`` if the user pressed Esc. Runs on a pynput thread.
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

    def start(self) -> None:
        from pynput import keyboard

        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def cancel(self) -> None:
        self._finish(None)

    def _finish(self, result: str | None) -> None:
        if self._finished:
            return
        self._finished = True
        if self._listener is not None:
            self._listener.stop()
        self._on_done(result)

    def _on_press(self, key) -> None:  # noqa: ANN001
        name = key_name(key)
        if name is None or self._finished:
            return
        if name == "esc":
            self._finish(None)
            return
        if name not in self._pressed:
            self._pressed.append(name)
            self._on_update(captured_hotkey(self._pressed))

    def _on_release(self, key) -> None:  # noqa: ANN001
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
