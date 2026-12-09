"""Speaker labels in call transcripts, and renaming them afterwards."""

from dataclasses import replace

from vibescribe import calls
from vibescribe.calls import Segment
from vibescribe.history import Entry, History
from vibescribe.settings import Settings

TRANSCRIPT = (
    "[00:00:00] You:\nHi both.\n\n"
    "[00:00:03] Speaker 1:\nHi.\n\n"
    "[00:00:05] Speaker 2:\nHello there.\nSecond paragraph.\n\n"
    "[00:00:09] Speaker 1:\nShall we start?"
)


def test_turns_use_the_others_speaker_labels():
    you = [Segment(0.0, 1.0, "Hi both.")]
    others = [
        Segment(3.0, 4.0, "Hi.", speaker="Speaker 1"),
        Segment(5.0, 6.0, "Hello there.", speaker="Speaker 2"),
        Segment(6.2, 7.0, "Hi again.", speaker="Speaker 2"),
        Segment(9.0, 9.5, "Shall we start?", speaker="Speaker 1"),
        Segment(12.0, 13.0, "Unlabelled.", speaker=""),
    ]
    text = calls.transcript(you, others, bleed=False)
    assert text == (
        "[00:00:00] You:\nHi both.\n\n"
        "[00:00:03] Speaker 1:\nHi.\n\n"
        "[00:00:05] Speaker 2:\nHello there. Hi again.\n\n"
        "[00:00:09] Speaker 1:\nShall we start?\n\n"
        "[00:00:12] Others:\nUnlabelled."
    )


def test_you_still_comes_first_on_a_tie():
    you = [Segment(1.0, 2.0, "Me.")]
    others = [Segment(1.0, 2.0, "Them.", speaker="Speaker 1")]
    assert calls.transcript(you, others, bleed=False).startswith("[00:00:01] You:")


def test_speakers_in_order_of_first_turn():
    assert calls.speakers_in(TRANSCRIPT) == ["You", "Speaker 1", "Speaker 2"]
    assert calls.speakers_in("Just a dictation.") == []


def test_rename_a_speaker_everywhere():
    text = calls.rename_speakers(TRANSCRIPT, {"Speaker 1": "Alex"})
    assert text.count("Alex:") == 2
    assert "Speaker 1" not in text
    assert "[00:00:05] Speaker 2:\nHello there.\nSecond paragraph." in text


def test_same_name_merges_back_to_back_turns():
    text = calls.rename_speakers(TRANSCRIPT, {"Speaker 1": "Sam", "Speaker 2": "Sam"})
    assert text == (
        "[00:00:00] You:\nHi both.\n\n"
        "[00:00:03] Sam:\nHi.\nHello there.\nSecond paragraph.\nShall we start?"
    )


def test_names_are_cleaned_and_bad_ones_ignored():
    assert calls.clean_name("  Dr.   Alex  Smith: ") == "Dr. Alex Smith"
    assert calls.clean_name("a\nb") == "a b"
    assert calls.clean_name("x" * 80) == "x" * calls.NAME_LIMIT
    unchanged = calls.rename_speakers(TRANSCRIPT, {"Speaker 1": "   ", "Nobody": "X"})
    assert unchanged == TRANSCRIPT
    assert calls.rename_speakers("Not a transcript.", {"You": "Me"}) == "Not a transcript."


def test_renamed_transcript_exports_with_the_names():
    text = calls.rename_speakers(TRANSCRIPT, {"Speaker 2": "Priya"})
    assert "**Priya** `00:00:05`" in calls.export_text(text, "md")


def test_renaming_survives_a_restart(tmp_path):
    path = tmp_path / "history.jsonl"
    history = History(path)
    entry = Entry(text=TRANSCRIPT, kind="call")
    history.add(Entry(text="Other entry"))
    history.add(entry)
    history.replace(replace(entry, text=calls.rename_speakers(TRANSCRIPT, {"Speaker 1": "Alex"})))
    again = History(path)
    assert [e.id for e in again.entries] == [e.id for e in history.entries]
    assert "Alex:" in again.entries[1].text
    assert again.entries[0].text == "Other entry"


def test_call_speakers_setting():
    assert Settings().call_speakers is True
    assert Settings.from_dict({"call_speakers": 0}).call_speakers is False
