import sys

import pytest

from vibescribe.ui.waveform import render


def test_render_is_opaque_with_a_background():
    img = render(60, 20, [10.0, 30.0, 50.0], [0.0, 5.0, 8.0], 4.0, ["#ff0000"] * 3, "#1e1e1e")
    assert img.size == (60, 20) and img.mode == "RGBA"
    assert img.getpixel((0, 0)) == (0x1E, 0x1E, 0x1E, 255)
    assert img.getpixel((30, 10))[0] > 200  # bar center


def test_render_pill_has_soft_transparent_edges():
    img = render(80, 24, [40.0], [0.0], 4.0, ["#ffffff"], None, pill=("#1e1e1e", "#383838"))
    assert img.getpixel((0, 0))[3] == 0  # outside the rounded end
    assert img.getpixel((40, 12))[3] == 255  # inside
    alphas = {img.getpixel((x, 3))[3] for x in range(12)}  # across the curved end
    assert any(0 < a < 255 for a in alphas)  # anti-aliased, not stair-stepped


@pytest.mark.skipif(sys.platform != "win32", reason="layered windows are Windows only")
def test_premultiplied_bgra():
    from PIL import Image

    from vibescribe.ui.layered import premultiplied_bgra

    img = Image.new("RGBA", (1, 1), (200, 100, 50, 128))
    assert premultiplied_bgra(img) == bytes([25, 50, 100, 128])
