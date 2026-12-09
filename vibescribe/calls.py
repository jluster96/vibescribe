"""Call transcripts: two tracks (you and the others) merged into labelled turns.

A call records the microphone and the system audio as separate tracks, so who
spoke is known from the track, with no speaker recognition. Each track is
transcribed into timestamped segments; this module merges them into turns,
drops the echo of the other side that a microphone picks up from speakers,
and formats the transcript. Pure functions, so they're tested without audio.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

YOU = "You"
OTHERS = "Others"
SPEAKERS = (YOU, OTHERS)

# A pause longer than this inside one side's turn starts a new paragraph.
PARAGRAPH_PAUSE_SECONDS = 2.0
# A segment is split where its words stop for longer than this, so the other
# side's reply in that pause lands between the two halves.
SPLIT_PAUSE_SECONDS = 1.0
# A mic segment sharing at least this share of its words with a louder,
# overlapping system-audio segment is the speakers' sound, not the user.
BLEED_WORD_OVERLAP = 0.6

_HEADER = re.compile(r"^\[(\d+):(\d\d):(\d\d)\] (.+):$")
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


# A word with its times: (start, end, text). The text keeps its leading space,
# so joining a segment's words gives its text back.
Word = tuple[float, float, str]


@dataclass(frozen=True)
class Segment:
    """A stretch of speech on one track: seconds from the start of the call."""

    start: float
    end: float
    text: str
    level: float = 0.0  # loudness (RMS) of the track over the segment
    words: tuple[Word, ...] = ()
    # Who said it, when the other side is told apart ("Speaker 2"). Empty
    # means the track's own label: You, or Others.
    speaker: str = ""


@dataclass(frozen=True)
class Turn:
    speaker: str  # YOU or OTHERS
    start: float
    end: float
    paragraphs: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


def format_timestamp(seconds: float) -> str:
    """00:00:03, 01:02:45."""
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def split_at_pauses(segment: Segment, pause: float = SPLIT_PAUSE_SECONDS) -> list[Segment]:
    """The segment cut where its words stop for longer than ``pause``.

    Whisper can return speech from both sides of a long silence as one segment
    (skipping silence joins them), so a reply from the other side in that
    silence would come after all of it. Without word times it stays whole.
    """
    if len(segment.words) < 2:
        return [segment]
    groups = [[segment.words[0]]]
    for word in segment.words[1:]:
        if word[0] - groups[-1][-1][1] > pause:
            groups.append([word])
        else:
            groups[-1].append(word)
    if len(groups) == 1:
        return [segment]
    return [
        Segment(g[0][0], g[-1][1], "".join(w[2] for w in g), segment.level, tuple(g))
        for g in groups
    ]


def failed_note(start: float, end: float) -> str:
    """Stands in the transcript for a stretch that couldn't be transcribed."""
    return f"[transcription failed {format_timestamp(start)}\u2013{format_timestamp(end)}]"


def merge_turns(
    you: list[Segment],
    others: list[Segment],
    pause: float = PARAGRAPH_PAUSE_SECONDS,
) -> list[Turn]:
    """One list of turns in time order, consecutive segments of a speaker merged.

    The others' segments are labelled with their ``speaker`` if they have one,
    or "Others". When two people talk at once, both turns are kept, ordered by
    start time (you first on a tie). A pause longer than ``pause`` within a
    turn starts a new paragraph.
    """
    tagged = [(s, s.speaker or YOU) for s in you] + [(s, s.speaker or OTHERS) for s in others]
    tagged = [(s, who) for s, who in tagged if s.text.strip()]
    tagged.sort(key=lambda t: (t[0].start, t[1] != YOU))
    turns: list[Turn] = []
    for segment, who in tagged:
        text = " ".join(segment.text.split())
        last = turns[-1] if turns else None
        if last is None or last.speaker != who:
            turns.append(Turn(who, segment.start, segment.end, (text,)))
            continue
        if segment.start - last.end > pause:
            paragraphs = (*last.paragraphs, text)
        else:
            paragraphs = (*last.paragraphs[:-1], f"{last.paragraphs[-1]} {text}")
        turns[-1] = Turn(who, last.start, max(last.end, segment.end), paragraphs)
    return turns


def format_transcript(turns: list[Turn], style: str = "txt") -> str:
    """The transcript as plain text ("txt") or Markdown ("md").

    Plain text, the form kept in history::

        [00:00:03] You:
        Hi, thanks for joining.

        [00:00:07] Others:
        Yes, loud and clear.
    """
    if style not in ("txt", "md"):
        raise ValueError(f"unknown style {style!r}")
    blocks = []
    for turn in turns:
        stamp = format_timestamp(turn.start)
        if style == "md":
            body = "\n\n".join(_md_escape(p) for p in turn.paragraphs)
            blocks.append(f"**{turn.speaker}** `{stamp}`\n\n{body}")
        else:
            blocks.append(f"[{stamp}] {turn.speaker}:\n" + "\n".join(turn.paragraphs))
    return "\n\n".join(blocks)


def _md_escape(text: str) -> str:
    """Keep spoken text from turning into Markdown markup."""
    text = re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)
    # A paragraph that starts like a heading, list or quote.
    return re.sub(r"^(\s*)([#>+-]|\d+\.)", r"\1\\\2", text)


def parse_transcript(text: str) -> list[Turn] | None:
    """Turns back from a plain-text transcript, or None if it isn't one.

    Used to export a call kept in history as Markdown. Times are known only to
    the second, so ``end`` is the same as ``start``.
    """
    turns: list[Turn] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        match = _HEADER.match(lines[i])
        if match is None:
            return None
        h, m, s, speaker = match.groups()
        start = int(h) * 3600 + int(m) * 60 + int(s)
        i += 1
        body = []
        while i < len(lines) and lines[i].strip():
            body.append(lines[i])
            i += 1
        turns.append(Turn(speaker, float(start), float(start), tuple(body)))
    return turns or None


# A speaker's name can't be empty, span lines, or end in a colon (it would
# end the header early); it's trimmed to this length.
NAME_LIMIT = 40


def speakers_in(text: str) -> list[str]:
    """The speakers in a plain-text transcript, in order of first turn."""
    turns = parse_transcript(text) or []
    return list(dict.fromkeys(turn.speaker for turn in turns))


def clean_name(name: str) -> str:
    """A name as typed, made safe for a turn header ("" if nothing is left)."""
    name = " ".join(name.split()).rstrip(":").strip()
    return name[:NAME_LIMIT].strip()


def rename_speakers(text: str, names: dict[str, str]) -> str:
    """The transcript with speakers renamed (old name -> new name).

    Giving two speakers the same name merges them: their back-to-back turns
    become one. Names left out, or that are empty once cleaned, stay as they
    were. Text that isn't a call transcript comes back unchanged.
    """
    turns = parse_transcript(text)
    if turns is None:
        return text
    merged: list[Turn] = []
    for turn in turns:
        speaker = clean_name(names.get(turn.speaker, "")) or turn.speaker
        if merged and merged[-1].speaker == speaker:
            last = merged[-1]
            merged[-1] = Turn(speaker, last.start, turn.end, last.paragraphs + turn.paragraphs)
        else:
            merged.append(Turn(speaker, turn.start, turn.end, turn.paragraphs))
    return format_transcript(merged)


def export_text(text: str, style: str, title: str = "") -> str:
    """A history entry's text as a file: unchanged for .txt, converted for .md."""
    if style == "txt":
        return text.rstrip("\n") + "\n"
    turns = parse_transcript(text)
    body = format_transcript(turns, "md") if turns else _md_escape(text)
    heading = f"# {title}\n\n" if title else ""
    return f"{heading}{body}\n"


# --- bleed -------------------------------------------------------------------


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def word_overlap(a: str, b: str) -> float:
    """The share of ``a``'s words that are also in ``b`` (0..1)."""
    wa = words(a)
    if not wa:
        return 0.0
    common = Counter(wa) & Counter(words(b))
    return sum(common.values()) / len(wa)


def _overlaps(a: Segment, b: Segment) -> bool:
    return a.start < b.end and b.start < a.end


def filter_bleed(
    you: list[Segment],
    others: list[Segment],
    threshold: float = BLEED_WORD_OVERLAP,
) -> list[Segment]:
    """Your segments without the ones that are the other side heard through speakers.

    A mic segment is dropped when the louder system-audio segments it overlaps
    cover at least ``threshold`` of its words. Words are compared against all
    of those together, since the two tracks split sentences differently.
    ``threshold`` above 1 turns this off.
    """
    if threshold > 1:
        return list(you)
    kept = []
    for segment in you:
        # Only louder ones: a quieter overlapping segment can't be what the mic heard.
        louder = [o for o in others if _overlaps(segment, o) and o.level > segment.level]
        heard = " ".join(o.text for o in louder)
        if louder and word_overlap(segment.text, heard) >= threshold:
            continue
        kept.append(segment)
    return kept


def segment_level(audio: np.ndarray, start: float, end: float, rate: int = 16_000) -> float:
    """RMS loudness of ``audio`` between two times in seconds."""
    a, b = max(0, int(start * rate)), max(0, int(end * rate))
    block = audio[a:b]
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))


# --- chunking ----------------------------------------------------------------

# Cloud APIs take files up to 25 MB; 10 minutes of 16 kHz 16-bit WAV is 19 MB.
CHUNK_SECONDS = 600.0
# Each cut is moved to the quietest moment this far before the limit.
CUT_SEARCH_SECONDS = 20.0
_CUT_WINDOW_SECONDS = 0.1


def chunk_bounds(
    audio: np.ndarray,
    rate: int = 16_000,
    max_seconds: float = CHUNK_SECONDS,
    search_seconds: float = CUT_SEARCH_SECONDS,
) -> list[tuple[int, int]]:
    """Sample ranges that split ``audio`` into pieces of at most ``max_seconds``.

    Each cut is at the quietest short window in the ``search_seconds`` before
    the limit, so it falls in a pause rather than through a word.
    """
    limit = int(max_seconds * rate)
    if audio.size <= limit:
        return [(0, audio.size)]
    window = max(1, int(_CUT_WINDOW_SECONDS * rate))
    search = min(int(search_seconds * rate), limit // 2)
    bounds = []
    start = 0
    while audio.size - start > limit:
        lo = start + limit - search
        region = audio[lo : start + limit].astype(np.float64)
        n = region.size // window
        energy = np.square(region[: n * window]).reshape(n, window).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * window + window // 2 if n else start + limit
        bounds.append((start, cut))
        start = cut
    bounds.append((start, audio.size))
    return bounds


def transcript(you: list[Segment], others: list[Segment], bleed: bool = True) -> str:
    """The plain-text transcript of a call from both tracks' segments."""
    if bleed:
        you = filter_bleed(you, others)
    return format_transcript(merge_turns(you, others))
