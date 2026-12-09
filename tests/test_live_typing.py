from vibescribe.calls import failed_note
from vibescribe.live_typing import LiveTyper

APP, OTHER = "editor", "browser"


def joined(pieces):
    """How Stream._run_finish joins a dictation's chunks."""
    return " ".join(p.strip() for p in pieces if p.strip())


def test_chunks_are_typed_in_order_with_one_space_between():
    t = LiveTyper(APP)
    t.add(" Hello there.")
    assert t.take(APP, False) == "Hello there."
    t.add("How are you? ")
    t.add("Fine.")
    assert t.take(APP, False) == " How are you? Fine."
    assert t.take(APP, False) == ""


def test_the_rest_is_typed_at_the_end_and_matches_the_history_text():
    pieces = ["First chunk.", "  ", "Second chunk.", failed_note(16.0, 24.0), "Last one."]
    t = LiveTyper(APP)
    typed = ""
    for piece in pieces[:-1]:
        t.add(piece)
        typed += t.take(APP, False)
    end = t.finish(joined(pieces), APP, False)
    assert end.action == "type"
    assert end.text == " Last one."
    assert typed + end.text == joined(pieces)


def test_nothing_typed_live_types_it_all_at_the_end():
    t = LiveTyper(APP)
    end = t.finish("Short note.", APP, False)
    assert (end.action, end.text) == ("type", "Short note.")


def test_held_modifier_holds_text_back():
    t = LiveTyper(APP)
    t.add("One.")
    assert t.take(APP, modifiers_held=True) == ""
    t.add("Two.")
    assert t.take(APP, modifiers_held=True) == ""
    assert t.take(APP, modifiers_held=False) == "One. Two."
    assert t.finish("One. Two. Three.", APP, modifiers_held=True).action == "wait"
    end = t.finish("One. Two. Three.", APP, modifiers_held=False)
    assert end.text == " Three."


def test_focus_change_stops_typing_and_copies_at_the_end():
    t = LiveTyper(APP)
    t.add("One.")
    assert t.take(APP, False) == "One."
    t.add("Two.")
    assert t.take(OTHER, False) == ""  # not typed into the other window
    t.add("Three.")
    assert t.take(APP, False) == ""  # stays stopped, even back in the first window
    end = t.finish("One. Two. Three.", APP, False)
    assert (end.action, end.reason) == ("copy", "focus")


def test_focus_change_at_the_end():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    assert t.finish("One. Two.", OTHER, False).action == "copy"


def test_cancel_types_nothing_more():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    t.stop()
    t.add("Two.")
    assert t.take(APP, False) == ""
    assert t.finish("One. Two.", APP, False).reason == "stopped"


def test_a_transcript_that_does_not_continue_the_typed_text_is_copied():
    t = LiveTyper(APP)
    t.add("One.")
    t.take(APP, False)
    assert t.finish("Something else.", APP, False).reason == "mismatch"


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
    t.add("Then it worked.")
    # In order, so the typed text still matches the history entry.
    assert t.take(APP, False) == f"{note} Then it worked."


def test_nothing_is_typed_when_every_chunk_fails():
    t = LiveTyper(APP)
    t.add(failed_note(0.0, 8.0), failed=True)
    t.add(failed_note(8.0, 16.0), failed=True)
    assert t.take(APP, False) == ""
    assert t.typed == ""
