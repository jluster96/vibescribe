from vibescribe.calls import failed_note
from vibescribe.joining import Joiner
from vibescribe.live_typing import LiveTyper, words

APP, OTHER = "editor", "browser"


def test_pieces_are_typed_in_order_as_given():
    # The stream joins the chunks (spaces, full stops); the typer adds nothing.
    t = LiveTyper(APP)
    t.add("Hello there")
    assert t.take(APP, False) == "Hello there"
    t.add(". How are you?")
    t.add(" Fine")
    assert t.take(APP, False) == ". How are you? Fine"
    assert t.take(APP, False) == ""


def test_the_rest_is_typed_at_the_end_and_matches_the_history_text():
    j = Joiner()
    t = LiveTyper(APP)
    typed = ""
    for text, failed in [
        ("First chunk.", False),
        ("  ", False),
        ("Second chunk.", False),
        (failed_note(16.0, 24.0), True),
    ]:
        t.add(j.note(text) if failed else j.add(text), failed)
        typed += t.take(APP, False)
    t.add(j.add("Last one."))
    j.finish()
    end = t.finish(j.text, APP, False)
    assert end.action == "type"
    assert end.text == " Last one."
    assert typed + end.text == j.text


def test_nothing_typed_live_types_it_all_at_the_end():
    t = LiveTyper(APP)
    end = t.finish("Short note.", APP, False)
    assert (end.action, end.text) == ("type", "Short note.")


def test_held_modifier_holds_text_back():
    t = LiveTyper(APP)
    t.add("One.")
    assert t.take(APP, modifiers_held=True) == ""
    t.add(" Two.")
    assert t.take(APP, modifiers_held=True) == ""
    assert t.take(APP, modifiers_held=False) == "One. Two."
    wait = t.finish("One. Two. Three.", APP, modifiers_held=True)
    assert (wait.action, wait.text) == ("wait", " Three.")  # copied if it stays down
    end = t.finish("One. Two. Three.", APP, modifiers_held=False)
    assert end.text == " Three."


def test_focus_change_stops_typing_and_copies_at_the_end():
    t = LiveTyper(APP)
    t.add("One.")
    assert t.take(APP, False) == "One."
    t.add(" Two.")
    assert t.take(OTHER, False) == ""  # not typed into the other window
    t.add(" Three.")
    assert t.take(APP, False) == ""  # stays stopped, even back in the first window
    end = t.finish("One. Two. Three.", APP, False)
    # Only what wasn't typed is copied, with its joining space, to paste after it.
    assert (end.action, end.text, end.reason) == ("copy", " Two. Three.", "focus")


def test_focus_change_at_the_end():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    end = t.finish("One. Two.", OTHER, False)
    assert (end.action, end.text) == ("copy", " Two.")


def test_focus_change_after_everything_was_typed_needs_no_copy():
    t = LiveTyper(APP)
    t.add("One.")
    t.add(" Two.")
    t.take(APP, False)
    end = t.finish("One. Two.", OTHER, False)
    assert (end.action, end.text) == ("type", "")


def test_cancel_types_nothing_more():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    t.stop()
    t.add(" Two.")
    assert t.take(APP, False) == ""
    end = t.finish("One. Two.", APP, False)
    assert (end.reason, end.text) == ("stopped", " Two.")


def test_a_transcript_that_does_not_continue_the_typed_text_is_copied():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    end = t.finish("Something else.", APP, False)
    assert (end.reason, end.text) == ("mismatch", "Something else.")  # all of it


def test_frontmost_window_on_macos_is_a_window_not_an_app():
    from vibescribe.live_typing import frontmost_window

    menu_bar = {"kCGWindowLayer": 25, "kCGWindowOwnerPID": 1, "kCGWindowNumber": 9}
    notes_a = {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 42, "kCGWindowNumber": 100}
    notes_b = {"kCGWindowLayer": 0, "kCGWindowOwnerPID": 42, "kCGWindowNumber": 101}
    first = frontmost_window([menu_bar, notes_a, notes_b])
    assert first == (42, 100)
    # Another window of the same app in front is a change of focus.
    assert frontmost_window([menu_bar, notes_b, notes_a]) != first
    assert frontmost_window([menu_bar]) is None


def test_failure_notes_wait_for_a_chunk_that_worked():
    note = failed_note(0.0, 8.0)
    t = LiveTyper(APP)
    t.add(note, failed=True)
    assert t.take(APP, False) == ""  # if every chunk fails, nothing is typed
    assert not t.has_pending
    t.add(" Then it worked.")
    # In order, so the typed text still matches the history entry.
    assert t.take(APP, False) == f"{note} Then it worked."


def test_nothing_is_typed_when_every_chunk_fails():
    t = LiveTyper(APP)
    t.add(failed_note(0.0, 8.0), failed=True)
    t.add(failed_note(8.0, 16.0), failed=True)
    assert t.take(APP, False) == ""
    assert t.typed == ""


def test_a_chunk_that_could_not_be_typed_is_copied_at_the_end():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    t.add(" Two.")
    text = t.take(APP, False)
    t.not_typed(text)  # typing it failed
    end = t.finish("One. Two. Three.", APP, False)
    assert (end.action, end.text) == ("copy", " Two. Three.")


def test_words_split_a_chunk_without_losing_anything():
    for text in ["", "One.", " Two words.", "Spaces  inside ", "  "]:
        assert "".join(words(text)) == text
    assert words(" Two words.") == [" Two", " words."]


def test_switching_windows_mid_chunk_leaves_the_rest_to_copy():
    t = LiveTyper(APP)
    t.add("One two three.")
    text = t.take(APP, False)
    pieces = words(text)
    t.not_typed("".join(pieces[1:]), focus_changed=True)  # only "One" was typed
    assert t.typed == "One"
    end = t.finish("One two three. Four.", OTHER, False)
    assert (end.action, end.text, end.reason) == ("copy", " two three. Four.", "focus")
