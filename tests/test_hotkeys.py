import pytest

from vibescribe.hotkeys import (
    DEFAULT_HOTKEY,
    HotkeyError,
    HotkeyMatcher,
    captured_hotkey,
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
        assert display_hotkey("right ctrl") == "Right Ctrl"
        assert display_hotkey("ctrl+shift+r") == "Ctrl + Shift + R"


class TestCapture:
    def test_lone_modifier_keeps_side(self):
        assert captured_hotkey(["right ctrl"]) == "right ctrl"

    def test_combination_drops_side(self):
        assert captured_hotkey(["left ctrl", "d"]) == "ctrl+d"
        assert captured_hotkey(["d", "right alt", "left shift"]) == "alt+shift+d"


class TestModifierOnlyHotkey:
    """Default push-to-talk: hold Right Ctrl."""

    def setup_method(self):
        self.m = HotkeyMatcher(DEFAULT_HOTKEY)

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
