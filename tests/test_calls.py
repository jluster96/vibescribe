import numpy as np
import pytest

from vibescribe.calls import (
    OTHERS,
    YOU,
    Segment,
    Turn,
    chunk_bounds,
    export_text,
    filter_bleed,
    format_timestamp,
    format_transcript,
    merge_turns,
    parse_transcript,
    segment_level,
    split_at_pauses,
    transcript,
    word_overlap,
)


def seg(start, end, text, level=0.1):
    return Segment(start, end, text, level)


# --- merge_turns -------------------------------------------------------------


def test_turns_are_in_time_order_across_sides():
    turns = merge_turns(
        [seg(3, 6, "Hi, can everyone hear me?"), seg(12, 14, "Great.")],
        [seg(7, 10, "Yes, loud and clear.")],
    )
    assert [(t.speaker, t.start, t.text) for t in turns] == [
        (YOU, 3, "Hi, can everyone hear me?"),
        (OTHERS, 7, "Yes, loud and clear."),
        (YOU, 12, "Great."),
    ]


def test_consecutive_segments_of_one_side_merge():
    turns = merge_turns([seg(0, 2, " Hello"), seg(2.2, 4, "there. ")], [])
    assert len(turns) == 1
    assert turns[0].text == "Hello there."
    assert (turns[0].start, turns[0].end) == (0, 4)


def test_a_long_pause_starts_a_paragraph_in_the_same_turn():
    turns = merge_turns([seg(0, 2, "First."), seg(5, 6, "Second."), seg(6.5, 7, "Still.")], [])
    assert len(turns) == 1
    assert turns[0].paragraphs == ("First.", "Second. Still.")


def test_overlapping_speech_keeps_both_turns():
    turns = merge_turns([seg(0, 10, "I was saying something long")], [seg(4, 5, "Sorry, go on")])
    assert [t.speaker for t in turns] == [YOU, OTHERS]
    # The other side's interruption doesn't swallow what you said after it.
    turns = merge_turns(
        [seg(0, 3, "One."), seg(4, 6, "Two.")],
        [seg(3.5, 4.5, "Mhm.")],
    )
    assert [(t.speaker, t.text) for t in turns] == [(YOU, "One."), (OTHERS, "Mhm."), (YOU, "Two.")]


def test_same_start_puts_you_first_and_empty_segments_are_dropped():
    turns = merge_turns([seg(1, 2, "Mine"), seg(3, 4, "   ")], [seg(1, 2, "Theirs")])
    assert [t.speaker for t in turns] == [YOU, OTHERS]


def test_silence_on_one_side_leaves_the_other_alone():
    turns = merge_turns([], [seg(60, 62, "Anyone there?"), seg(62.5, 63, "Hello?")])
    assert [(t.speaker, t.start, t.text) for t in turns] == [(OTHERS, 60, "Anyone there? Hello?")]
    assert merge_turns([], []) == []


# --- formatting ---------------------------------------------------------------


def test_format_timestamp():
    assert format_timestamp(3.9) == "00:00:03"
    assert format_timestamp(3725) == "01:02:05"
    assert format_timestamp(-1) == "00:00:00"


TURNS = [
    Turn(YOU, 3, 6, ("Hi, thanks for joining. Can everyone hear me?",)),
    Turn(OTHERS, 7, 12, ("Yes, loud and clear.", "Should we start with the roadmap?")),
]


def test_format_txt():
    assert format_transcript(TURNS) == (
        "[00:00:03] You:\n"
        "Hi, thanks for joining. Can everyone hear me?\n"
        "\n"
        "[00:00:07] Others:\n"
        "Yes, loud and clear.\n"
        "Should we start with the roadmap?"
    )


def test_format_md():
    assert format_transcript(TURNS, "md") == (
        "**You** `00:00:03`\n"
        "\n"
        "Hi, thanks for joining. Can everyone hear me?\n"
        "\n"
        "**Others** `00:00:07`\n"
        "\n"
        "Yes, loud and clear.\n"
        "\n"
        "Should we start with the roadmap?"
    )


def test_md_escapes_spoken_markup():
    md = format_transcript([Turn(YOU, 0, 1, ("# one *two* - three", "1. first"))], "md")
    assert "\\# one \\*two\\* - three" in md
    assert "\\1. first" in md


def test_unknown_style():
    with pytest.raises(ValueError):
        format_transcript(TURNS, "html")


def test_parse_round_trips_the_plain_text():
    text = format_transcript(TURNS)
    parsed = parse_transcript(text)
    assert [(t.speaker, t.start, t.paragraphs) for t in parsed] == [
        (t.speaker, t.start, t.paragraphs) for t in TURNS
    ]
    assert format_transcript(parsed) == text


def test_parse_rejects_a_dictation():
    assert parse_transcript("Just some dictated text.") is None
    assert parse_transcript("") is None


def test_export_text():
    text = format_transcript(TURNS)
    assert export_text(text, "txt") == text + "\n"
    md = export_text(text, "md", "Call, December 08, 2026 14:00")
    assert md.startswith("# Call, December 08, 2026 14:00\n\n**You** `00:00:03`\n")
    assert md.endswith("Should we start with the roadmap?\n")
    # A dictation exported as Markdown is just its text.
    assert export_text("Plain *words*", "md") == "Plain \\*words\\*\n"


# --- bleed --------------------------------------------------------------------


def test_word_overlap():
    assert word_overlap("Yes, loud and clear.", "yes loud and clear should we") == 1.0
    assert word_overlap("loud loud", "loud") == 0.5
    assert word_overlap("", "anything") == 0.0
    assert word_overlap("I'm here", "im here") == 0.5


def test_bleed_drops_the_echo_of_the_other_side():
    others = [seg(7, 10, "Yes, loud and clear. Should we start?", level=0.3)]
    you = [
        seg(7.1, 9.5, "yes loud and clear should we", level=0.05),  # the speakers, heard by the mic
        seg(11, 12, "Sure, let's start.", level=0.2),  # the user
    ]
    assert [s.text for s in filter_bleed(you, others)] == ["Sure, let's start."]


def test_bleed_keeps_you_when_louder_or_different_or_apart():
    others = [seg(0, 3, "Yes, loud and clear.", level=0.1)]
    # Louder than the other side: the user saying the same words.
    assert filter_bleed([seg(0, 3, "Yes, loud and clear.", level=0.4)], others)
    # Overlapping, but different words: both talking at once.
    assert filter_bleed([seg(1, 2, "Wait, one moment please", level=0.01)], others)
    # Same words at another time: the user repeating them.
    assert filter_bleed([seg(10, 12, "Yes, loud and clear.", level=0.01)], others)


def test_bleed_can_be_switched_off():
    others = [seg(0, 3, "Yes, loud and clear.", level=0.3)]
    you = [seg(0, 3, "Yes, loud and clear.", level=0.01)]
    assert filter_bleed(you, others) == []
    assert filter_bleed(you, others, threshold=1.1) == you
    assert transcript(you, others, bleed=False).count("loud and clear") == 2


def test_transcript_filters_and_formats():
    others = [seg(1, 3, "Hello from them.", level=0.3)]
    you = [seg(1.1, 2.9, "hello from them", level=0.01), seg(4, 5, "Hi!", level=0.2)]
    assert transcript(you, others) == (
        "[00:00:01] Others:\nHello from them.\n\n[00:00:04] You:\nHi!"
    )


def test_segment_level():
    audio = np.concatenate([np.zeros(16_000, np.float32), np.full(16_000, 0.5, np.float32)])
    assert segment_level(audio, 0, 1) == 0.0
    assert segment_level(audio, 1, 2) == pytest.approx(0.5)
    assert segment_level(audio, 5, 6) == 0.0


# --- chunking -----------------------------------------------------------------


def test_short_audio_is_one_chunk():
    audio = np.zeros(16_000 * 5, np.float32)
    assert chunk_bounds(audio) == [(0, audio.size)]


def test_chunks_cover_everything_and_cut_in_a_pause():
    rate = 100  # small rate keeps the test fast; the logic is the same
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, rate * 250).astype(np.float32)
    noise[rate * 95 : rate * 96] = 0.0  # a pause shortly before the 100 s limit
    bounds = chunk_bounds(noise, rate=rate, max_seconds=100, search_seconds=20)
    assert bounds[0][0] == 0 and bounds[-1][1] == noise.size
    assert all(a == prev_b for (_, prev_b), (a, _) in zip(bounds, bounds[1:], strict=False))
    assert all(b - a <= 100 * rate for a, b in bounds)
    assert 95 * rate <= bounds[0][1] <= 96 * rate


def test_bleed_only_counts_louder_overlapping_segments():
    # The matching words are in a quieter segment; the louder one says something else.
    others = [
        seg(0, 3, "Let's review the budget.", level=0.01),
        seg(1, 4, "Unrelated words entirely here", level=0.5),
    ]
    you = [seg(0.5, 3, "Let's review the budget.", level=0.1)]
    assert filter_bleed(you, others) == you


def test_split_at_pauses_cuts_where_the_words_stop():
    words = ((0.0, 0.5, " Hi,"), (0.6, 1.0, " there."), (5.0, 5.5, " Bye."))
    segment = Segment(0.0, 5.5, " Hi, there. Bye.", 0.3, words)
    assert split_at_pauses(segment) == [
        Segment(0.0, 1.0, " Hi, there.", 0.3, words[:2]),
        Segment(5.0, 5.5, " Bye.", 0.3, words[2:]),
    ]


def test_split_at_pauses_keeps_segments_without_long_pauses_or_words():
    plain = Segment(0.0, 9.0, " No word times.")
    assert split_at_pauses(plain) == [plain]
    close = Segment(0.0, 1.0, " Hi there.", words=((0.0, 0.4, " Hi"), (0.5, 1.0, " there.")))
    assert split_at_pauses(close) == [close]


def test_split_pieces_merge_back_when_nobody_else_spoke():
    words = ((0.0, 0.5, " One."), (1.8, 2.2, " Two."))
    pieces = split_at_pauses(Segment(0.0, 2.2, " One. Two.", words=words))
    assert len(pieces) == 2
    assert transcript(pieces, []) == "[00:00:00] You:\nOne. Two."
