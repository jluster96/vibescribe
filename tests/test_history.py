import json
import time
from datetime import datetime

from vibescribe.history import (
    Entry,
    History,
    call_preview,
    day_label,
    describe,
    format_clock,
    format_duration,
)


def test_add_persists_between_sessions(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path)
    h.add(Entry("hello", engine="faster-whisper", model="small", duration=2.5))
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


def test_restore_puts_a_deleted_entry_back_in_order(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path)
    a, b, c = Entry("a", timestamp=1.0), Entry("b", timestamp=2.0), Entry("c", timestamp=3.0)
    for e in (a, b, c):
        h.add(e)
    h.delete(b.id)
    h.restore(b)
    h.restore(b)  # twice is harmless
    assert [e.text for e in h.entries] == ["a", "b", "c"]
    assert [e.text for e in History(path).entries] == ["a", "b", "c"]


def test_format_clock():
    assert format_clock(datetime(2026, 12, 8, 15, 42).timestamp()) == "3:42 PM"
    assert format_clock(datetime(2026, 12, 8, 9, 5).timestamp()) == "9:05 AM"


def test_day_label():
    now = datetime(2026, 12, 8, 18, 0).timestamp()
    assert day_label(datetime(2026, 12, 8, 0, 1).timestamp(), now) == "Today"
    assert day_label(datetime(2026, 12, 7, 23, 59).timestamp(), now) == "Yesterday"
    assert day_label(datetime(2026, 12, 1, 9, 0).timestamp(), now) == "Tuesday, Dec 1"
    assert day_label(datetime(2025, 3, 1, 12, 0).timestamp(), now) == "Saturday, Mar 1, 2025"
    assert day_label(time.time()) == "Today"  # defaults to now


def test_describe():
    when = datetime(2026, 12, 8, 14, 55).timestamp()
    local = Entry("x", timestamp=when, engine="faster-whisper", model="small", duration=9.6)
    assert describe(local) == "2:55 PM · 10s · small model"
    cloud = Entry("x", timestamp=when, engine="cloud", model="whisper-1", duration=0.4)
    assert describe(cloud) == "2:55 PM · whisper-1"


def test_describe_says_what_the_model_ran_on():
    when = datetime(2026, 12, 8, 14, 55).timestamp()
    gpu = Entry("x", timestamp=when, model="base", duration=9.6, device="GPU")
    assert describe(gpu) == "2:55 PM · 10s · base model · GPU"
    cpu = Entry("x", timestamp=when, model="small", device="CPU")
    assert describe(cpu) == "2:55 PM · small model · CPU"
    # whisper.cpp on an Apple Silicon GPU reads the same; it says CPU if it fell back.
    mac = Entry("x", timestamp=when, engine="whisper-cpp", model="turbo", device="GPU")
    assert describe(mac) == "2:55 PM · turbo model · GPU"


def test_the_device_is_kept_and_old_or_odd_values_are_dropped(tmp_path):
    path = tmp_path / "history.jsonl"
    h = History(path)
    h.add(Entry("hello", model="base", device="GPU"))
    assert History(path).entries[0].device == "GPU"
    rows = [
        {"text": "before devices", "model": "base"},
        {"text": "odd", "model": "base", "device": "TPU"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [e.device for e in History(path).entries] == ["", ""]
    assert describe(History(path).entries[0]).endswith("base model")


def test_old_entries_load_as_dictations(tmp_path):
    path = tmp_path / "history.jsonl"
    old = {"text": "from before calls", "timestamp": 1.0, "engine": "local", "model": "small"}
    path.write_text(json.dumps(old) + "\n" + json.dumps({**old, "kind": "bogus"}) + "\n")
    entries = History(path).entries
    assert [e.kind for e in entries] == ["dictation", "dictation"]
    assert not entries[0].is_call
    # "local" was faster-whisper before engines had ids.
    assert entries[0].engine == "faster-whisper"
    assert describe(entries[0]).endswith("small model")


def test_an_unknown_engine_shows_its_model_as_is():
    assert describe(Entry("x", timestamp=0, engine="gone", model="m1")).endswith(" · m1")


def test_call_entries_round_trip(tmp_path):
    path = tmp_path / "history.jsonl"
    History(path).add(Entry("[00:00:01] You:\nHi", kind="call", duration=125))
    entry = History(path).entries[0]
    assert entry.is_call
    assert entry.text == "[00:00:01] You:\nHi"


def test_describe_a_call():
    when = datetime(2026, 12, 8, 14, 55).timestamp()
    call = Entry("x", timestamp=when, kind="call", model="small", duration=725)
    assert describe(call) == "2:55 PM · Call · 12m 5s · small model"


def test_format_duration():
    assert format_duration(9.6) == "10s"
    assert format_duration(125) == "2m 5s"
    assert format_duration(3780) == "1h 3m"


def test_call_preview():
    short = "[00:00:01] You:\nHi"
    assert call_preview(short) == (short, 0)
    text = "\n\n".join(f"[00:00:0{i}] You:\nLine {i}" for i in range(5))
    preview, hidden = call_preview(text, lines=6)
    # Two turns and the start of a third, not ending on the blank line between turns.
    assert preview == "[00:00:00] You:\nLine 0\n\n[00:00:01] You:\nLine 1 …"
    assert hidden == 6
