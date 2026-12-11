"""Transcription history, kept between sessions in history.jsonl.

One JSON object per line. New entries are appended; deleting an entry or
trimming to the cap rewrites the file atomically.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from vibescribe import engines
from vibescribe.paths import app_data_dir

log = logging.getLogger(__name__)

HISTORY_FILENAME = "history.jsonl"
MAX_ENTRIES = 500
# A dictation, or a call transcript with You / Others turns (see calls.py).
KINDS = ("dictation", "call")
DEVICES = ("GPU", "CPU")


@dataclass(frozen=True)
class Entry:
    text: str
    timestamp: float = field(default_factory=time.time)  # seconds since the epoch
    engine: str = engines.DEFAULT_ENGINE
    model: str = ""
    duration: float = 0.0  # seconds of audio
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    kind: str = "dictation"
    # What a local model ran on: "GPU" or "CPU". Empty for the cloud, and for
    # entries saved before this was recorded.
    device: str = ""

    @property
    def is_call(self) -> bool:
        return self.kind == "call"

    @classmethod
    def from_dict(cls, data: dict) -> Entry:
        text = data.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("entry has no text")
        return cls(
            text=text,
            timestamp=float(data.get("timestamp", 0.0)),
            # Entries from before engine ids say "local" (or nothing) for faster-whisper.
            engine=str(engines.migrate_id(data.get("engine", engines.DEFAULT_ENGINE))),
            model=str(data.get("model", "")),
            duration=float(data.get("duration", 0.0)),
            id=str(data.get("id") or uuid.uuid4().hex),
            # Entries saved before calls existed have no kind: dictations.
            kind=data.get("kind") if data.get("kind") in KINDS else "dictation",
            device=data.get("device") if data.get("device") in DEVICES else "",
        )


def default_path() -> Path:
    return app_data_dir() / HISTORY_FILENAME


def format_clock(timestamp: float) -> str:
    """The time of day, like 3:42 PM."""
    return datetime.fromtimestamp(timestamp).strftime("%I:%M %p").lstrip("0")


def day_label(timestamp: float, now: float | None = None) -> str:
    """The heading a transcription is grouped under: Today, Yesterday, or the date.

    Other days read "Monday, Dec 7", with the year if it isn't this year.
    """
    when = datetime.fromtimestamp(timestamp).date()
    today = datetime.fromtimestamp(time.time() if now is None else now).date()
    days_ago = (today - when).days
    if days_ago == 0:
        return "Today"
    if days_ago == 1:
        return "Yesterday"
    label = f"{when.strftime('%A')}, {when.strftime('%b')} {when.day}"
    if when.year != today.year:
        label += f", {when.year}"
    return label


def format_duration(seconds: float) -> str:
    """9s, 2m 5s, 1h 3m."""
    total = round(seconds)
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60}s"
    return f"{total // 3600}h {total % 3600 // 60}m"


def describe(entry: Entry) -> str:
    """The line above a transcription's text: time, kind, length, model and what it ran on."""
    parts = [format_clock(entry.timestamp)]
    if entry.is_call:
        parts.append("Call")
    if entry.duration >= 1:
        parts.append(format_duration(entry.duration))
    if entry.model:
        parts.append(engines.describe_model(entry.engine, entry.model))
    if entry.device:
        parts.append(entry.device)
    return " · ".join(parts)


# A call card shows this many lines of its transcript until it's expanded.
CALL_PREVIEW_LINES = 6


def call_preview(text: str, lines: int = CALL_PREVIEW_LINES) -> tuple[str, int]:
    """The first ``lines`` lines of a call transcript, and how many more have text."""
    all_lines = text.splitlines()
    if len(all_lines) <= lines:
        return text, 0
    head = all_lines[:lines]
    while head and not head[-1].strip():  # don't end the preview on a blank line
        head.pop()
    hidden = sum(1 for line in all_lines[len(head) :] if line.strip())
    return "\n".join(head) + " …", hidden


class History:
    """Entries oldest first, mirrored to disk when ``persist`` is on."""

    def __init__(
        self, path: Path | None = None, persist: bool = True, max_entries: int = MAX_ENTRIES
    ) -> None:
        self.path = path or default_path()
        self.persist = persist
        self.max_entries = max_entries
        self.entries: list[Entry] = self._read() if persist else []

    def _read(self) -> list[Entry]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        except OSError:
            log.exception("Could not read %s", self.path)
            return []
        entries = []
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                entries.append(Entry.from_dict(json.loads(line)))
            except (ValueError, TypeError, AttributeError):
                log.warning("Skipping unreadable line %d in %s", number, self.path)
        return entries[-self.max_entries :]

    def add(self, entry: Entry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            del self.entries[: len(self.entries) - self.max_entries]
            self._rewrite()
            return
        if not self.persist:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        except OSError:
            log.exception("Could not save history to %s", self.path)

    def delete(self, entry_id: str) -> None:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.id != entry_id]
        if len(self.entries) != before:
            self._rewrite()

    def replace(self, entry: Entry) -> None:
        """Save a changed entry (the same id) in place, e.g. after renaming speakers."""
        for i, e in enumerate(self.entries):
            if e.id == entry.id:
                self.entries[i] = entry
                self._rewrite()
                return

    def restore(self, entry: Entry) -> None:
        """Put a deleted entry back where it was, for Undo."""
        if any(e.id == entry.id for e in self.entries):
            return
        self.entries.append(entry)
        self.entries.sort(key=lambda e: e.timestamp)
        del self.entries[: max(0, len(self.entries) - self.max_entries)]
        self._rewrite()

    def clear(self) -> None:
        self.entries = []
        if self.persist:
            self.delete_file()

    def delete_file(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            log.exception("Could not delete %s", self.path)

    def set_persist(self, persist: bool) -> None:
        """Turning saving on writes what this session already has."""
        if persist == self.persist:
            return
        self.persist = persist
        if persist:
            on_disk = self._read()
            known = {e.id for e in self.entries}
            merged = [e for e in on_disk if e.id not in known] + self.entries
            merged.sort(key=lambda e: e.timestamp)
            self.entries = merged[-self.max_entries :]
            self._rewrite()

    def _rewrite(self) -> None:
        if not self.persist:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".history-", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for entry in self.entries:
                    f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except OSError:
            log.exception("Could not save history to %s", self.path)
