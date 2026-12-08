import json
import time
from datetime import datetime

from vibescribe.history import Entry, History, format_time


def test_add_persists_between_sessions(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path)
    h.add(Entry("hello", engine="local", model="small", duration=2.5))
    h.add(Entry("world"))
    again = History(path)
    assert [e.text for e in again.entries] == ["hello", "world"]
    assert again.entries[0].model == "small"
    assert again.entries[0].duration == 2.5
    assert again.entries[0].id == h.entries[0].id


def test_delete_and_clear(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path)
    a, b = Entry("a"), Entry("b")
    h.add(a)
    h.add(b)
    h.delete(a.id)
    assert [e.text for e in History(path).entries] == ["b"]
    h.clear()
    assert h.entries == []
    assert not path.exists()


def test_cap_keeps_the_newest(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path, max_entries=3)
    for i in range(5):
        h.add(Entry(str(i)))
    assert [e.text for e in h.entries] == ["2", "3", "4"]
    assert [e.text for e in History(path, max_entries=3).entries] == ["2", "3", "4"]


def test_unreadable_lines_are_skipped(tmp_path):
    path = tmp_path / "history.jsonl"
    good = json.dumps({"text": "ok", "timestamp": 1.0})
    path.write_text(f"{good}\n{{broken\n[1, 2]\n" + json.dumps({"text": ""}) + "\n\n")
    assert [e.text for e in History(path).entries] == ["ok"]


def test_not_persisting_writes_nothing(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path, persist=False)
    h.add(Entry("secret"))
    assert h.entries[0].text == "secret"
    assert not path.exists()


def test_turning_saving_on_keeps_both_sessions(tmp_path):
    path = tmp_path / "history.jsonl"
    History(path).add(Entry("saved earlier", timestamp=1.0))
    h = History(path, persist=False)
    assert h.entries == []
    h.add(Entry("this session", timestamp=2.0))
    h.set_persist(True)
    assert [e.text for e in History(path).entries] == ["saved earlier", "this session"]


def test_unicode_round_trips(tmp_path):
    path = tmp_path / "history.jsonl"
    History(path).add(Entry("café, naïve, 日本語"))
    assert History(path).entries[0].text == "café, naïve, 日本語"


def test_format_time():
    now = datetime(2026, 12, 8, 18, 0).timestamp()
    assert format_time(datetime(2026, 12, 8, 15, 42).timestamp(), now) == "3:42 PM"
    assert format_time(datetime(2026, 12, 7, 9, 5).timestamp(), now) == "Dec 7, 9:05 AM"
    assert format_time(datetime(2025, 3, 1, 12, 0).timestamp(), now) == "Mar 1, 2025, 12:00 PM"
    assert format_time(time.time())  # defaults to now
