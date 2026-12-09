"""Joining a dictation's chunk texts into one transcript.

Whisper transcribes each chunk as if it were all there is, so it ends every
chunk with a full stop and starts the next with a capital letter, even when
the chunk was cut in the middle of a sentence. ``Joiner`` decides instead:

- A chunk cut mid-speech (no pause to cut in) can't end a sentence: its
  closing mark is dropped (``.``, ``...``, a dash), and the next chunk's first
  word is lowercased.
- A chunk cut at a pause may or may not end one. Its full stop is held back,
  and the next chunk decides: it's transcribed with the text so far, without
  that stop, as context, so Whisper starts it with a capital letter only if
  it's a new sentence. A capital keeps the stop (or adds one, if Whisper ended
  the chunk with no punctuation at all); a small letter drops it. "I" and
  acronyms are capitalized mid-sentence too, so they only keep a stop that
  Whisper wrote. An ellipsis there is Whisper hearing the speech trail off
  into the pause: it's dropped, and the next chunk decides the same way.

The capital-letter rules are for English: other languages capitalize other
words (German nouns), so there a stop Whisper wrote at a pause is kept, one
is never added, and no capitals change. Dropping a cut-off mark still holds.

Each ``add`` returns the piece to append (with its leading space or held
stop), so text typed piece by piece is always the start of ``text``, and
``finish`` gives the last held stop. No Tk or Whisper here.
"""

from __future__ import annotations

import re

# What Whisper ends a chunk with when it was cut mid-sentence.
_CUT_OFF = re.compile(r"\s*(?:\.{1,3}|…|[-–—])$")
# "I", "I'm", "I'll"...: capitalized in the middle of a sentence too.
_ALWAYS_CAPITAL = re.compile(r"^I(?:['’][a-z]+)?\b")
# English "i" on its own, which Whisper sometimes writes in lowercase.
_LOWER_I = re.compile(r"\bi(?=$|[\s,?!;:'’]|\.(?!\w))")  # not "i.e."
# What Whisper ends a chunk with when the speech trails off into the pause.
_ELLIPSIS = re.compile(r"\s*(?:\.{3}|…)$")
# Endings that already say how the sentence goes on.
_PUNCTUATED = (".", "?", "!", ",", ";", ":", "…", "-", "–", "—", '"', ")")


def trim_cutoff(text: str) -> str:
    """``text`` without the mark Whisper closes a chunk cut mid-sentence with."""
    return _CUT_OFF.sub("", text)


def _always_capital(text: str) -> bool:
    """Whether the first word keeps its capital mid-sentence: "I", "API", "OpenAI"."""
    if _ALWAYS_CAPITAL.match(text):
        return True
    word = text.split(" ", 1)[0].rstrip(".,;:!?\"')")
    if len(word) == 1 and word.isalpha():
        return False  # "A": an article starting a sentence, not an acronym
    return not word[1:].islower()


def _lower_first_word(text: str) -> str:
    """ "The plan" -> "the plan", but "I", "API" and "OpenAI" stay as they are."""
    if not text[:1].isupper() or _always_capital(text):
        return text
    return text[0].lower() + text[1:]


def _starts_lowercase(text: str) -> bool:
    first = next((c for c in text if c.isalpha()), "")
    return first.islower()


def _starts_sentence(text: str, whisper_stopped: bool) -> bool:
    """Whether ``text``, after a pause, starts a new sentence."""
    if _starts_lowercase(text):
        return False
    return whisper_stopped or not _always_capital(text)


class Joiner:
    def __init__(self, english: bool = False) -> None:
        self.english = english
        self.text = ""  # the transcript so far, without the held stop
        self._held = ""  # a full stop that may or may not end the sentence
        self._open = False  # the last chunk ended at a pause with no punctuation
        self._continues = False  # the last chunk was cut mid-speech

    @property
    def transcript(self) -> str:
        return self.text + self._held

    def add(self, text: str, cut_mid_speech: bool = False) -> str:
        """A chunk's text; returns the piece to append to what's been given so far."""
        piece = text.strip()
        if cut_mid_speech:
            piece = trim_cutoff(piece)
        if not piece:
            return ""
        if self.english:
            piece = _LOWER_I.sub("I", piece)
        if self._continues and self.english:
            piece = _lower_first_word(piece)
        if not self.text:
            lead = ""
        elif not self.english:
            lead = (self._held + " ") if self._held else " "  # Whisper's stop, as it was
        elif (self._held or self._open) and _starts_sentence(piece, bool(self._held)):
            lead = ". "  # a new sentence: the stop stays, or goes in
        else:
            lead = " "
        self._held = ""
        self._continues = cut_mid_speech
        if not cut_mid_speech and _ELLIPSIS.search(piece):
            # Speech trailing off into the pause, as Whisper hears it: not part
            # of what was said. The next chunk decides, as with no punctuation.
            piece = _ELLIPSIS.sub("", piece)
        self._open = not cut_mid_speech and not piece.endswith(_PUNCTUATED)
        if not cut_mid_speech and piece.endswith(".") and not piece.endswith(".."):
            piece, self._held = piece[:-1], "."
        piece = lead + piece
        self.text += piece
        return piece

    def note(self, text: str) -> str:
        """A note in the transcript, such as a failed chunk's: always its own sentence."""
        lead = (self._held + " ") if self._held else (" " if self.text else "")
        self._held = ""
        self._open = self._continues = False
        piece = lead + text
        self.text += piece
        return piece

    def finish(self) -> str:
        """The held stop, if any, to append at the end."""
        piece, self._held = self._held, ""
        self.text += piece
        return piece
