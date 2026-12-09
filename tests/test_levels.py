import numpy as np
import pytest

from vibescribe import levels
from vibescribe.audio import Recorder


def test_rms():
    assert levels.rms(np.zeros(0, dtype=np.float32)) == 0.0
    assert levels.rms(np.full(100, 0.5, dtype=np.float32)) == pytest.approx(0.5)


def test_normalize_is_clamped_and_increasing():
    assert levels.normalize(0.0) == 0.0
    assert levels.normalize(1e-6) == 0.0  # below the floor
    assert levels.normalize(1.0) == 1.0  # above the ceiling
    quiet, speech = levels.normalize(0.003), levels.normalize(0.05)
    assert 0.0 < quiet < speech < 1.0
    assert quiet < levels.SILENCE < speech


@pytest.mark.parametrize(
    ("seconds", "text"), [(0, "0:00"), (7.9, "0:07"), (83, "1:23"), (725, "12:05"), (-3, "0:00")]
)
def test_format_elapsed(seconds, text):
    assert levels.format_elapsed(seconds) == text


def test_history_rises_fast_and_falls_slowly():
    h = levels.LevelHistory(4, release=0.5)
    h.push(1.0)
    h.push(0.0)
    assert h.values() == [0.5, 1.0, 0.0, 0.0]
    h.push(2.0)  # clamped
    assert h.values()[0] == 1.0
    h.clear()
    assert h.values() == [0.0] * 4


def test_recording_heights_put_the_newest_level_in_the_center():
    bars = 9
    history = [1.0] + [0.0] * (levels.bar_count_per_side(bars) - 1)
    heights = levels.recording_heights(history, bars)
    assert len(heights) == bars
    assert heights[bars // 2] == max(heights) > 0
    assert sum(1 for h in heights if h > 0) == 1


def test_recording_heights_taper_toward_the_edges():
    bars = 21
    flat = [1.0] * levels.bar_count_per_side(bars)
    heights = levels.recording_heights(flat, bars)
    assert all(0.0 < h <= 1.0 for h in heights)
    assert heights[0] < heights[bars // 2]
    assert levels.recording_heights([0.0] * 11, bars) == [0.0] * bars


def test_processing_frame_stays_in_range():
    for t in (0.0, 0.3, 1.7):
        heights, brightness = levels.processing_frame(t, 15)
        assert len(heights) == len(brightness) == 15
        assert all(0.0 < h <= 1.0 for h in heights)
        assert all(0.3 <= b <= 1.0 for b in brightness)


def test_processing_highlight_sweeps_left_to_right():
    def brightest(t: float) -> int:
        _, brightness = levels.processing_frame(t, 31)
        return brightness.index(max(brightness))

    step = levels.SWEEP_SECONDS / 4
    assert brightest(step) < brightest(2 * step) < brightest(3 * step)


def test_recorder_reports_level_and_elapsed_without_a_device():
    rec = Recorder()
    loud = np.full((1600, 1), 0.1, dtype=np.float32)
    rec._callback(np.zeros((1600, 1), dtype=np.float32), 1600, None, None)
    rec._callback(loud, 1600, None, None)
    assert rec.elapsed == pytest.approx(0.2)
    assert rec.take_level() == pytest.approx(levels.normalize(0.1))
    assert rec.take_level() == 0.0  # reset after reading


def test_call_heights_put_you_left_and_others_right():
    from vibescribe.levels import call_heights

    bars = 9
    you = call_heights([1.0] * 5, [0.0] * 5, bars)
    assert all(h > 0 for h in you[:4]) and all(h == 0 for h in you[5:])
    others = call_heights([0.0] * 5, [1.0] * 5, bars)
    assert all(h == 0 for h in others[:4]) and all(h > 0 for h in others[5:])
    assert len(you) == bars
