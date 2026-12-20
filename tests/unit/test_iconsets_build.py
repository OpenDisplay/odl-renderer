import io
import logging
import sys

import pytest
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from odl_renderer.iconsets import IconPath, build_icon_font

SQUARE = IconPath(0, 0, 24, 24, "M2 2h20v20H2z")
WIDE = IconPath(0, 0, 48, 24, "M0 0h48v24H0z")
TALL = IconPath(0, 0, 24, 48, "M0 0h24v48H0z")


def _bounds(font: TTFont, codepoint: str):
    glyphs = font.getGlyphSet()
    pen = BoundsPen(glyphs)
    glyphs[font.getBestCmap()[int(codepoint, 16)]].draw(pen)
    return pen.bounds


def test_index_is_sorted_hex_from_f0000():
    _, index = build_icon_font({"b": SQUARE, "a": SQUARE, "c": WIDE})
    assert index == {"a": "F0000", "b": "F0001", "c": "F0002"}


def test_metrics_match_mdi():
    data, index = build_icon_font({"sq": SQUARE})
    font = TTFont(io.BytesIO(data))
    assert font["head"].unitsPerEm == 512
    assert (font["hhea"].ascent, font["hhea"].descent) == (448, -64)
    name = font.getBestCmap()[int(index["sq"], 16)]
    assert font["hmtx"][name][0] == 512


def test_square_viewbox_maps_onto_mdi_grid():
    data, index = build_icon_font({"sq": SQUARE})
    # 2..22 on a 24 grid -> x 42.67..469.33, y flipped and shifted down by 64.
    assert _bounds(TTFont(io.BytesIO(data)), index["sq"]) == pytest.approx((42.67, -21.33, 469.33, 405.33), abs=1.5)


def test_non_square_viewboxes_are_fitted_and_centred():
    data, index = build_icon_font({"wide": WIDE, "tall": TALL})
    font = TTFont(io.BytesIO(data))
    assert _bounds(font, index["wide"]) == pytest.approx((0, 64, 512, 320), abs=1.5)
    assert _bounds(font, index["tall"]) == pytest.approx((128, -64, 384, 448), abs=1.5)


def test_pillow_loads_the_font_and_draws_ink():
    data, index = build_icon_font({"sq": SQUARE})
    font = ImageFont.truetype(io.BytesIO(data), 48)
    assert font.getmask(chr(int(index["sq"], 16)), mode="1").getbbox() is not None


def test_bad_icons_are_left_out_with_warning(caplog):
    icons = {
        "ok": SQUARE,
        "garbage": IconPath(0, 0, 24, 24, "this is not path data"),
        "zero": IconPath(0, 0, 0, 24, "M0 0h1v1z"),
        "negative": IconPath(0, 0, 24, -1, "M0 0h1v1z"),
    }
    with caplog.at_level(logging.WARNING):
        _, index = build_icon_font(icons)
    assert list(index) == ["ok"]
    for name in ("garbage", "zero", "negative"):
        assert f"'{name}'" in caplog.text


def test_empty_or_all_bad_input_raises():
    with pytest.raises(ValueError):
        build_icon_font({})
    with pytest.raises(ValueError):
        build_icon_font({"zero": IconPath(0, 0, 0, 0, "M0 0z")})


def test_missing_fonttools_names_the_extra(monkeypatch):
    for module in [m for m in sys.modules if m == "fontTools" or m.startswith("fontTools.")]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, "fontTools", None)
    with pytest.raises(ImportError, match=r"odl-renderer\[icons\]"):
        build_icon_font({"sq": SQUARE})


def test_out_of_range_icons_do_not_fail_the_whole_set(caplog):
    icons = {
        "ok": SQUARE,
        "huge": IconPath(0, 0, 24, 24, "M0 0h99999v1z"),
        "tiny-box": IconPath(0, 0, 1e-9, 1e-9, "M0 0h1v1z"),
        "far-away": IconPath(1e9, 0, 24, 24, "M0 0h1v1z"),
        "overflow": IconPath(0, 0, 10**400, 24, "M0 0h1v1z"),
        "not-a-number": IconPath(0, 0, "24", 24, "M0 0h1v1z"),
    }
    with caplog.at_level(logging.WARNING):
        data, index = build_icon_font(icons)
    assert list(index) == ["ok"]
    assert ImageFont.truetype(io.BytesIO(data), 24).getmask(chr(0xF0000), mode="1").getbbox() is not None
    for name in icons:
        assert (f"'{name}'" in caplog.text) == (name != "ok")


def test_multi_path_icon_with_relative_move_lands_where_svg_puts_it():
    from odl_renderer.iconsets import parse_iconify

    body = '<path d="M2 2h4v4H2z"/><path d="m10 10h4v4h-4z"/>'
    icons = parse_iconify({"width": 24, "height": 24, "icons": {"two": {"body": body}}}).icons
    data, index = build_icon_font(icons)
    x_min, _, x_max, _ = _bounds(TTFont(io.BytesIO(data)), index["two"])
    assert (x_min, x_max) == pytest.approx((2 / 24 * 512, 14 / 24 * 512), abs=1.5)


def _mask(icon: IconPath, size: int = 48):
    """Render one icon and return a function telling whether a viewBox point is inked."""
    data, index = build_icon_font({"x": icon})
    font = ImageFont.truetype(io.BytesIO(data), size)
    image = Image.new("1", (size, size), 0)
    ImageDraw.Draw(image).text((0, 0), chr(int(index["x"], 16)), font=font, fill=1, anchor="la")
    scale = size / max(icon.width, icon.height)
    return lambda x, y: bool(image.getpixel((int(x * scale), int(y * scale))))


# A 20x20 square with a 12x12 square inside it, as one path.
RING_SAME_DIRECTION = "M2 2h20v20H2zM6 6h12v12H6z"
RING_OPPOSITE_DIRECTION = "M2 2h20v20H2zM6 6v12h12V6z"
CENTRE_DOT = "M10 10h4v4h-4z"


@pytest.mark.parametrize("ring", [RING_SAME_DIRECTION, RING_OPPOSITE_DIRECTION])
def test_even_odd_ring_has_a_hole(ring):
    inked = _mask(IconPath(0, 0, 24, 24, "", (ring,)))
    assert inked(4, 12) and inked(20, 12) and inked(12, 4)
    assert not inked(12, 12)
    assert not inked(1, 1)


def test_nonzero_ring_in_one_direction_stays_solid():
    """The same outline without the even-odd rule is filled, which is what makes the rule matter."""
    assert _mask(IconPath(0, 0, 24, 24, RING_SAME_DIRECTION))(12, 12)


def test_even_odd_nesting_alternates():
    inked = _mask(IconPath(0, 0, 24, 24, "", (f"{RING_SAME_DIRECTION}{CENTRE_DOT}",)))
    assert inked(4, 12) and not inked(8, 12) and inked(12, 12)


def test_separate_even_odd_paths_are_united_not_xored():
    left, right = "M2 2h14v14H2z", "M8 8h14v14H8z"
    inked = _mask(IconPath(0, 0, 24, 24, "", (left, right)))
    assert inked(4, 4) and inked(20, 20) and inked(12, 12)


def test_even_odd_and_nonzero_parts_combine():
    inked = _mask(IconPath(0, 0, 24, 24, CENTRE_DOT, (RING_SAME_DIRECTION,)))
    assert inked(4, 12) and not inked(8, 12) and inked(12, 12)


def test_even_odd_curves_keep_their_hole():
    donut = "M12 2a10 10 0 1 0 0 20a10 10 0 1 0 0-20zM12 7a5 5 0 1 0 0 10a5 5 0 1 0 0-10z"
    inked = _mask(IconPath(0, 0, 24, 24, "", (donut,)), size=96)
    assert inked(4, 12) and inked(12, 20) and not inked(12, 12) and not inked(1, 1)


def test_overlapping_outlines_in_one_even_odd_path_leave_the_overlap_empty():
    overlapping = "M2 2h14v14H2zM8 8h14v14H8z"  # two squares in one path
    inked = _mask(IconPath(0, 0, 24, 24, "", (overlapping,)))
    assert inked(4, 4) and inked(20, 20) and not inked(12, 12)


def test_unconvertible_even_odd_shape_is_left_out_with_warning(caplog):
    # A five-pointed star drawn in one stroke: its centre is empty under the
    # even-odd rule, and no choice of direction makes a single outline do that.
    star = "M12 2L18 21L2 9H22L6 21Z"
    icons = {"ok": SQUARE, "star": IconPath(0, 0, 24, 24, "", (star,))}
    with caplog.at_level(logging.WARNING):
        _, index = build_icon_font(icons)
    assert list(index) == ["ok"]
    assert "'star'" in caplog.text and "even-odd" in caplog.text


def test_even_odd_path_overlapping_a_nonzero_path_is_united_with_it():
    """Whichever way the nonzero path runs, the overlap must stay filled."""
    for nonzero in ("M8 8h14v14H8z", "M8 8v14h14V8z"):
        inked = _mask(IconPath(0, 0, 24, 24, nonzero, (RING_SAME_DIRECTION,)))
        assert inked(4, 12) and inked(12, 12) and inked(20, 20)
