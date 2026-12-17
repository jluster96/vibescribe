import sys

import pytest

from vibescribe.hotkeys import (
    TAP_MAX_SECONDS,
    HotkeyError,
    HotkeyMatcher,
    captured_hotkey,
    char_key_name,
    default_hotkey,
    display_hotkey,
    format_hotkey,
    parse_hotkey,
)


class TestParse:
    def test_modifiers_come_first_regardless_of_input_order(self):
        # The old app sorted keys alphabetically, turning ctrl+shift+a into
        # "a+ctrl+shift" and treating shift as the main key.
        assert parse_hotkey("a+shift+ctrl") == ("ctrl", "shift", "a")
        assert format_hotkey(parse_hotkey("r+ctrl+shift")) == "ctrl+shift+r"

    def test_aliases_and_spacing(self):
        assert parse_hotkey(" Control + Option + D ") == ("ctrl", "alt", "d")
        assert parse_hotkey("right control") == ("right ctrl",)
        assert parse_hotkey("cmd+space") == ("win", "space")

    def test_legacy_hotkeys_still_parse(self):
        assert format_hotkey(parse_hotkey("ctrl+space")) == "ctrl+space"
        assert format_hotkey(parse_hotkey("ctrl+shift+r")) == "ctrl+shift+r"

    @pytest.mark.parametrize("bad", ["", "+", "ctrl+", "ctrl+ctrl", "esc", "ctrl+esc"])
    def test_invalid(self, bad):
        with pytest.raises(HotkeyError):
            parse_hotkey(bad)

    def test_display(self):
        assert display_hotkey("right ctrl", platform="win32") == "Right Ctrl"
        assert display_hotkey("ctrl+shift+r", platform="win32") == "Ctrl + Shift + R"
        assert display_hotkey("win+page down", platform="linux") == "Win + Page Down"

    def test_display_uses_mac_names_on_macos(self):
        assert display_hotkey("right alt", platform="darwin") == "Right Option"
        assert display_hotkey("ctrl+win+d", platform="darwin") == "Control + Cmd + D"
        assert display_hotkey("shift+page down", platform="darwin") == "Shift + Page Down"


class TestDefaultHotkey:
    def test_right_ctrl_on_windows_and_linux(self):
        assert default_hotkey("win32") == "right ctrl"
        assert default_hotkey("linux") == "right ctrl"

    def test_right_option_on_macos(self):
        # Mac laptop keyboards have no Right Ctrl.
        assert default_hotkey("darwin") == "right alt"
        assert parse_hotkey(default_hotkey("darwin")) == ("right alt",)


class TestCharKeyName:
    def test_windows_vk_wins_over_control_character(self):
        assert char_key_name(0x43, "\x03", platform="win32") == "c"
        assert char_key_name(0x35, "5", platform="win32") == "5"

    def test_macos_uses_character_when_plain(self):
        assert char_key_name(2, "d", platform="darwin") == "d"
        assert char_key_name(2, "D", platform="darwin") == "d"

    def test_macos_falls_back_to_keycode_under_option(self):
        assert char_key_name(2, "∂", platform="darwin") == "d"
        assert char_key_name(8, "\x03", platform="darwin") == "c"

    def test_macos_keycodes_are_not_ascii(self):
        # macOS key code 0x31 is Space, not "1" as a Windows vk would be.
        assert char_key_name(0x31, " ", platform="darwin") == " "
        assert char_key_name(0x41, None, platform="darwin") == "vk65"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pynput backend")
def test_macos_layout_workaround_targets_pynput():
    from pynput.keyboard import _darwin

    assert callable(_darwin.keycode_context)


class TestCapture:
    def test_lone_modifier_keeps_side(self):
        assert captured_hotkey(["right ctrl"]) == "right ctrl"

    def test_combination_drops_side(self):
        assert captured_hotkey(["left ctrl", "d"]) == "ctrl+d"
        assert captured_hotkey(["d", "right alt", "left shift"]) == "alt+shift+d"


class TestModifierOnlyHotkey:
    """Default push-to-talk: hold Right Ctrl."""

    def setup_method(self):
        self.m = HotkeyMatcher("right ctrl")

    def test_hold_and_release(self):
        assert self.m.key_down("right ctrl") == "arm"
        assert self.m.hold_elapsed() == "start"
        assert self.m.key_down("right ctrl") is None  # auto-repeat
        assert self.m.key_up("right ctrl") == "stop"
        assert self.m.state == HotkeyMatcher.IDLE

    def test_quick_tap_does_nothing(self):
        assert self.m.key_down("right ctrl") == "arm"
        assert self.m.key_up("right ctrl") is None
        assert self.m.hold_elapsed() is None

    def test_shortcut_within_delay_is_not_dictation(self):
        # Right Ctrl+C pressed quickly must not start recording.
        assert self.m.key_down("right ctrl") == "arm"
        assert self.m.key_down("c") is None
        assert self.m.hold_elapsed() is None
        assert self.m.key_up("c") is None
        assert self.m.key_up("right ctrl") is None
        assert self.m.state == HotkeyMatcher.IDLE

    def test_other_key_during_recording_cancels(self):
        self.m.key_down("right ctrl")
        self.m.hold_elapsed()
        assert self.m.key_down("c") == "cancel"
        assert self.m.key_up("right ctrl") is None
        assert self.m.key_up("c") is None
        assert self.m.state == HotkeyMatcher.IDLE

    def test_left_ctrl_does_not_trigger(self):
        assert self.m.key_down("left ctrl") is None

    def test_does_not_trigger_while_another_key_is_held(self):
        assert self.m.key_down("a") is None
        assert self.m.key_down("right ctrl") is None


class TestComboHotkey:
    def setup_method(self):
        self.m = HotkeyMatcher("ctrl+shift+r")

    def test_starts_immediately_in_any_press_order(self):
        assert self.m.key_down("left shift") is None
        assert self.m.key_down("right ctrl") is None
        assert self.m.key_down("r") == "start"
        assert self.m.key_up("r") == "stop"

    def test_release_of_any_hotkey_key_stops(self):
        for k in ("left ctrl", "left shift", "r"):
            self.m.key_down(k)
        assert self.m.key_up("left ctrl") == "stop"
        assert self.m.key_up("r") is None
        assert self.m.key_up("left shift") is None
        assert self.m.state == HotkeyMatcher.IDLE

    def test_needs_new_press_after_stop(self):
        for k in ("left ctrl", "left shift", "r"):
            self.m.key_down(k)
        self.m.key_up("r")
        assert self.m.key_down("r") is None  # still waiting for full release

    def test_extra_modifier_does_not_match(self):
        self.m.key_down("left alt")
        self.m.key_down("left ctrl")
        self.m.key_down("left shift")
        assert self.m.key_down("r") is None


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class TestToggleMode:
    def make(self, hotkey="right ctrl"):
        clock = FakeClock()
        return HotkeyMatcher(hotkey, toggle=True, clock=clock), clock

    def test_a_quick_tap_toggles_on_release(self):
        m, clock = self.make()
        assert m.key_down("right ctrl") == "arm"
        clock.now += 0.08  # released before the hold delay: no start yet
        assert m.key_up("right ctrl") == "toggle"
        # Every tap toggles; the caller decides whether that starts or stops.
        assert m.key_down("right ctrl") == "arm"
        assert m.key_up("right ctrl") == "toggle"

    def test_a_tap_after_the_hold_delay_still_toggles(self):
        m, clock = self.make()
        m.key_down("right ctrl")
        assert m.hold_elapsed() == "start"  # recording starts while the key is down
        clock.now += 0.3
        assert m.key_up("right ctrl") == "toggle"  # a tap: it keeps recording

    def test_holding_is_push_to_talk(self):
        m, clock = self.make()
        m.key_down("right ctrl")
        assert m.hold_elapsed() == "start"
        clock.now += TAP_MAX_SECONDS + 2
        assert m.key_up("right ctrl") == "stop"

    def test_a_shortcut_is_not_a_tap(self):
        m, _ = self.make()
        m.key_down("right ctrl")
        assert m.key_down("c") is None  # within the hold delay
        assert m.hold_elapsed() is None
        assert m.key_up("c") is None
        assert m.key_up("right ctrl") is None
        # Back to idle afterwards.
        m.key_down("right ctrl")
        assert m.key_up("right ctrl") == "toggle"

    def test_a_shortcut_after_the_hold_delay_cancels(self):
        m, _ = self.make()
        m.key_down("right ctrl")
        m.hold_elapsed()
        assert m.key_down("c") == "cancel"
        assert m.key_up("c") is None
        assert m.key_up("right ctrl") is None

    def test_the_other_side_does_not_count(self):
        m, _ = self.make()
        assert m.key_down("left ctrl") is None
        assert m.key_up("left ctrl") is None

    def test_combo_starts_on_press(self):
        m, clock = self.make("ctrl+shift+r")
        m.key_down("left ctrl")
        m.key_down("left shift")
        assert m.key_down("r") == "start"
        assert m.key_up("r") == "toggle"
        m.key_up("left shift")
        m.key_up("left ctrl")
        m.key_down("left ctrl")
        m.key_down("left shift")
        assert m.key_down("r") == "start"
        clock.now += TAP_MAX_SECONDS + 1
        assert m.key_up("r") == "stop"

    def test_modifiers_held(self):
        m, _ = self.make()
        assert not m.modifiers_held()
        m.key_down("left shift")
        assert m.modifiers_held()
        m.key_up("left shift")
        m.key_down("a")
        assert not m.modifiers_held()

    def test_a_held_hotkey_holds_typing_back_too(self):
        m, _ = self.make("f9")
        m.key_down("f9")  # held for push-to-talk: typing waits for its release
        assert m.modifiers_held()
        m.key_up("f9")
        assert not m.modifiers_held()


def test_listener_ignores_keys_sent_by_a_program_only_for_a_while():
    # Live typing sends keys; a typed character that is the hotkey mustn't
    # toggle the recording. Tools that remap keys send them the same way,
    # so this only lasts as long as asked.
    from vibescribe.hotkeys import HotkeyListener

    listener = HotkeyListener("x", lambda: None, lambda: None, lambda: None, toggle=True)
    assert not listener.ignores(injected=True)
    listener.ignore_injected(5.0)
    assert listener.ignores(injected=True)
    assert not listener.ignores(injected=False)  # the real keyboard still works
    listener.ignore_injected(-1.0)
    assert not listener.ignores(injected=True)


def test_changing_tap_mode_mid_press_keeps_the_press():
    # A recording held with the key must still stop when the key is let go,
    # even if tap mode was switched meanwhile.
    from vibescribe.hotkeys import HotkeyListener

    calls = []
    listener = HotkeyListener(
        "right ctrl", lambda: calls.append("start"), lambda: calls.append("stop"), lambda: None
    )
    listener._matcher.key_down("right ctrl")
    listener._matcher.hold_elapsed()
    listener.set_hotkey("right ctrl", toggle=True)
    listener._dispatch(listener._matcher.key_up("right ctrl"))
    assert calls == ["stop"]  # held past the tap time: push-to-talk ends


class TestMouseButtons:
    def test_parse_and_display(self):
        assert parse_hotkey("Middle Mouse Button") == ("mouse middle",)
        assert parse_hotkey("mouse back+option") == ("alt", "mouse back")
        assert display_hotkey("mouse forward") == "Mouse Forward Button"
        assert (
            display_hotkey("alt+mouse middle", platform="darwin") == "Option + Middle Mouse Button"
        )

    @pytest.mark.parametrize("hotkey", ["mouse left", "mouse right", "ctrl+mouse left"])
    def test_left_and_right_click_are_refused(self, hotkey):
        with pytest.raises(HotkeyError):
            parse_hotkey(hotkey)

    def test_pynput_button_names(self):
        from types import SimpleNamespace

        from vibescribe.hotkeys import mouse_button_name

        names = {
            n: mouse_button_name(SimpleNamespace(name=n))
            for n in ("left", "right", "middle", "x1", "x2", "button8", "button9")
        }
        assert names == {
            "left": None,
            "right": None,
            "middle": "mouse middle",
            "x1": "mouse back",
            "x2": "mouse forward",
            "button8": "mouse back",
            "button9": "mouse forward",
        }

    def test_hold_a_mouse_button_to_dictate(self):
        m = HotkeyMatcher("mouse back")
        assert m.key_down("mouse back") == "start"
        assert m.key_up("mouse back") == "stop"
        assert m.key_down("mouse middle") is None  # another button does nothing

    def test_tap_a_mouse_button(self):
        clock = FakeClock()
        m = HotkeyMatcher("mouse middle", toggle=True, clock=clock)
        assert m.key_down("mouse middle") == "start"
        clock.now += 0.1
        assert m.key_up("mouse middle") == "toggle"

    def test_listener_watches_the_mouse_only_when_the_hotkey_uses_it(self, monkeypatch):
        from vibescribe import hotkeys

        started = []

        class FakeMouse:
            daemon = False

            def __init__(self, on_button):
                self.on_button = on_button
                self.running = False

            def start(self):
                self.running = True
                started.append(self)

            def stop(self):
                self.running = False

        monkeypatch.setattr(hotkeys, "mouse_listener", FakeMouse)
        calls = []
        listener = hotkeys.HotkeyListener(
            "right ctrl", lambda: calls.append("start"), lambda: calls.append("stop"), lambda: None
        )
        listener._listener = object()  # as if the keyboard listener were running
        listener._sync_mouse()
        assert started == []
        listener.set_hotkey("mouse back")
        (mouse,) = started
        assert mouse.running
        mouse.on_button("mouse back", True, False)
        mouse.on_button("mouse back", False, False)
        assert calls == ["start", "stop"]
        listener.set_hotkey("right ctrl")
        assert not mouse.running

    def test_capture_records_a_mouse_button(self):
        from vibescribe.hotkeys import HotkeyCapture

        done = []
        capture = HotkeyCapture(on_update=lambda h: None, on_done=done.append)
        capture._on_mouse("mouse forward", True, False)
        capture._on_mouse("mouse forward", False, False)
        assert done == ["mouse forward"]


def test_failed_accessibility_check_is_not_treated_as_allowed(monkeypatch):
    import builtins

    from vibescribe import hotkeys

    real_import = builtins.__import__

    def no_hiservices(name, *args, **kwargs):
        if name == "HIServices":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(builtins, "__import__", no_hiservices)
    assert hotkeys.accessibility_trusted() is False
