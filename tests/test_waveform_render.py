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


def test_render_opacity_fades_the_pill():
    args = (80, 24, [40.0], [0.0], 4.0, ["#ffffff"], None)
    solid = render(*args, pill=("#1e1e1e", "#383838"))
    faded = render(*args, pill=("#1e1e1e", "#383838"), opacity=0.45)
    assert solid.getpixel((40, 12))[3] == 255
    assert faded.getpixel((40, 12))[3] == round(255 * 0.45)


def test_render_with_a_corner_radius_has_squarer_corners():
    args = (80, 24, [40.0], [0.0], 4.0, ["#ffffff"], None)
    round_ends = render(*args, pill=("#1e1e1e", "#383838"))
    cornered = render(*args, pill=("#1e1e1e", "#383838"), radius=4)
    assert round_ends.getpixel((3, 3))[3] < cornered.getpixel((3, 3))[3]


def test_render_message_draws_text_on_the_pill():
    from vibescribe.ui.icons import icon
    from vibescribe.ui.waveform import render_message

    img = render_message(
        160, 36, "Inserted", 13, ("#262626", "#3a3a3a"), 10, icon("check", 16, "#6aa1ff")
    )
    assert img.size == (160, 36)
    assert img.getpixel((0, 0))[3] < 255  # rounded corner
    bright = [img.getpixel((x, 18)) for x in range(160)]
    assert any(p[0] > 200 for p in bright)  # light text
    assert any(p[2] > 200 and p[0] < 160 for p in bright)  # blue check mark


def test_icons_have_the_requested_size_and_some_ink():
    from vibescribe.ui.icons import ICON_NAMES, icon

    for name in ICON_NAMES:
        img = icon(name, 20, "#ffffff")
        assert img.size == (20, 20)
        assert img.getchannel("A").getextrema()[1] > 200, name


def test_gradient_runs_through_every_stop():
    from vibescribe.ui import theme

    assert theme.gradient_at(0.0) == theme.rgb_hex(theme.GRADIENT[0])
    assert theme.gradient_at(0.5) == theme.rgb_hex(theme.GRADIENT[1])
    assert theme.gradient_at(1.0) == theme.rgb_hex(theme.GRADIENT[2])
    assert theme.mix("#000000", "#ffffff", 0.5) == "#808080"
