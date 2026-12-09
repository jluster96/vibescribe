"""Joining chunk texts: Whisper's full stops and capitals at the cuts are decided here."""

from vibescribe.joining import Joiner, trim_cutoff


def join(*chunks, english=True):
    """(text, cut_mid_speech) pairs -> (pieces given out, final transcript)."""
    j = Joiner(english=english)
    pieces = [j.add(text, mid) for text, mid in chunks]
    pieces.append(j.finish())
    assert "".join(pieces) == j.text  # typed piece by piece, it's the transcript
    return pieces, j.text


def test_a_cut_mid_speech_carries_the_sentence_on():
    _, text = join(
        ("So what I want to do today is go through the whole.", True),
        ("Plan for the release and make sure everybody knows which-", True),
        ("Parts they own.", False),
    )
    assert text == (
        "So what I want to do today is go through the whole plan for the release "
        "and make sure everybody knows which parts they own."
    )


def test_after_a_pause_the_next_chunk_decides():
    # A capital: a new sentence, so the held full stop goes in.
    pieces, text = join(("Testing live typing.", False), ("It works.", False))
    assert text == "Testing live typing. It works."
    assert pieces == ["Testing live typing", ". It works", "."]
    # A small letter: the sentence carried on after the pause.
    _, text = join(("I paused here.", False), ("and then went on.", False))
    assert text == "I paused here and then went on."


def test_questions_are_left_alone():
    _, text = join(("Is it on?", False), ("Yes!", False), ("Good.", False))
    assert text == "Is it on? Yes! Good."


def test_an_ellipsis_at_a_pause_is_whisper_hearing_the_pause():
    _, text = join(("1, 2, 3, 4, 5, 6...", False), ("7, 8, 9...", False), ("i.e. the end.", False))
    assert text == "1, 2, 3, 4, 5, 6 7, 8, 9 i.e. the end."
    _, text = join(("We waited…", False), ("Then it came.", False))
    assert text == "We waited. Then it came."
    # Inside a chunk it's what was said.
    _, text = join(
        ("Well... maybe.", False),
    )
    assert text == "Well... maybe."


def test_words_that_keep_their_capital_after_a_cut():
    for word in ["I", "I'm", "API", "OpenAI"]:
        _, text = join(("Then", True), (f"{word} said so.", False))
        assert text == f"Then {word} said so."
    _, text = join(("Then", True), ("The rest.", False))
    assert text == "Then the rest."


def test_empty_chunks_change_nothing():
    pieces, text = join(("One.", False), ("  ", False), ("Two.", False))
    assert text == "One. Two."
    assert "" in pieces


def test_a_note_is_its_own_sentence():
    j = Joiner(english=True)
    j.add("Before the gap.")
    j.note("[transcription failed 00:00:08–00:00:16]")
    j.add("after it.")
    j.finish()
    assert j.text == "Before the gap. [transcription failed 00:00:08–00:00:16] after it."


def test_trim_cutoff():
    assert trim_cutoff("everybody knows which-") == "everybody knows which"
    assert trim_cutoff("because last —") == "because last"
    assert trim_cutoff("and keep...") == "and keep"
    assert trim_cutoff("a well-known name") == "a well-known name"
    assert trim_cutoff("Done") == "Done"


def test_a_pause_chunk_with_no_punctuation_still_ends_a_sentence():
    # Whisper gave "short one", no stop; the next chunk's capital says it ended.
    _, text = join(("at all.", False), ("short one", False), ("And the last.", False))
    assert text == "at all short one. And the last."


def test_i_starts_a_sentence_only_if_whisper_said_so():
    _, text = join(("We stopped.", False), ("I left.", False))
    assert text == "We stopped. I left."
    _, text = join(("We stopped", False), ("I left.", False))
    assert text == "We stopped I left."


def test_a_lowercase_i_is_fixed_in_english_only():
    j = Joiner(english=True)
    j.add("and i think i'm right, i.e. sure")
    assert j.text == "and I think I'm right, i.e. sure"
    j = Joiner()
    j.add("i ragazzi")
    assert j.text == "i ragazzi"


def test_a_one_letter_article_starts_a_sentence():
    _, text = join(("We stopped", False), ("A new sentence.", False))
    assert text == "We stopped. A new sentence."
    _, text = join(("Then", True), ("A cat sat.", False))
    assert text == "Then a cat sat."


def test_other_languages_keep_whispers_capitals_and_stops():
    # German nouns are capitalized: no lowercasing after a cut, and a capital
    # after a pause doesn't mean a new sentence.
    _, text = join(("Wir testen die", True), ("Methode heute.", False), english=False)
    assert text == "Wir testen die Methode heute."
    _, text = join(("Das ist gut", False), ("Methode zwei.", False), english=False)
    assert text == "Das ist gut Methode zwei."
    _, text = join(("Das ist gut.", False), ("und weiter.", False), english=False)
    assert text == "Das ist gut. und weiter."  # Whisper's stop stays
