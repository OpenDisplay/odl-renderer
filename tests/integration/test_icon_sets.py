import logging

import pytest

from odl_renderer import IconPath, IconSet, build_icon_font, generate_image

SQUARE = IconPath(0, 0, 24, 24, "M2 2h20v20H2z")
BAR = IconPath(0, 0, 24, 24, "M2 10h20v4H2z")


@pytest.fixture(scope="module")
def shapes() -> IconSet:
    data, index = build_icon_font({"square": SQUARE, "bar": BAR})
    return IconSet(data, index)


async def _render(elements, **kwargs):
    return await generate_image(width=100, height=100, elements=elements, **kwargs)


def _icon(value, **kwargs):
    return {"type": "icon", "value": value, "x": 10, "y": 10, "size": 48, **kwargs}


async def test_custom_icon_lands_on_the_mdi_grid(shapes):
    image = await _render([_icon("shp:square")], icon_sets={"shp": shapes})
    ink = image.convert("L").point(lambda p: 255 if p < 128 else 0).getbbox()
    # 2..22 of 24 at size 48 -> 4..44 inside the 48 px box at (10, 10).
    assert ink == pytest.approx((14, 14, 54, 54), abs=1)


async def test_custom_icon_has_no_grey_edges(shapes):
    image = await _render([_icon("shp:square")], icon_sets={"shp": shapes})
    assert set(image.convert("L").getdata()) == {0, 255}


async def test_one_set_under_two_prefixes(shapes):
    a = await _render([_icon("phu:bar")], icon_sets={"phu": shapes, "cbi": shapes})
    b = await _render([_icon("cbi:bar")], icon_sets={"phu": shapes, "cbi": shapes})
    assert a.tobytes() == b.tobytes()


async def test_color_anchor_and_stroke_apply(shapes):
    image = await _render(
        [_icon("shp:square", x=50, y=50, anchor="mm", color="red", stroke_width=2, stroke_fill="blue")],
        icon_sets={"shp": shapes},
    )
    pixels = set(image.convert("RGB").getdata())
    assert (255, 0, 0) in pixels and (0, 0, 255) in pixels
    assert image.convert("RGB").getpixel((50, 50)) == (255, 0, 0)


async def test_mdi_still_renders_with_and_without_prefix(shapes):
    a = await _render([_icon("home")], icon_sets={"shp": shapes})
    b = await _render([_icon("mdi:home")])
    assert a.tobytes() == b.tobytes()


async def test_unknown_prefix_raises_and_lists_available(shapes):
    with pytest.raises(ValueError, match=r"Unknown icon set 'nope'.*mdi.*shp"):
        await _render([_icon("nope:square")], icon_sets={"shp": shapes})


async def test_unknown_prefix_without_any_sets_raises():
    with pytest.raises(ValueError, match="Unknown icon set 'phu'"):
        await _render([_icon("phu:eggs")])


@pytest.mark.parametrize("value", ["shp:missing", "shp:", 99999, None])
async def test_unknown_name_raises_value_error(shapes, value):
    with pytest.raises(ValueError):
        await _render([_icon(value)], icon_sets={"shp": shapes})


async def test_sequence_mixes_sets_and_skips_unknown(shapes, caplog):
    element = {
        "type": "icon_sequence",
        "icons": ["mdi:home", "shp:square", "nope:x", "shp:missing", "shp:bar"],
        "x": 0,
        "y": 0,
        "size": 16,
        "spacing": 4,
    }
    with caplog.at_level(logging.WARNING):
        image = await _render([element], icon_sets={"shp": shapes})
    assert "nope:x" in caplog.text and "shp:missing" in caplog.text
    # Three icons drawn at x = 0, 20, 40; skipped icons take no slot.
    ink = image.convert("L").point(lambda p: 255 if p < 128 else 0).getbbox()
    assert ink[2] <= 56 and ink[2] > 40


@pytest.mark.parametrize("key", ["mdi", "", "a:b"])
async def test_invalid_icon_sets_keys_raise(shapes, key):
    with pytest.raises(ValueError):
        await _render([_icon("home")], icon_sets={key: shapes})


async def test_invalid_font_bytes_raise_value_error():
    broken = IconSet(b"not a font", {"x": "F0000"})
    with pytest.raises(ValueError, match="Failed to load icon font"):
        await _render([_icon("bad:x")], icon_sets={"bad": broken})


async def test_icon_set_from_path(tmp_path):
    data, index = build_icon_font({"square": SQUARE})
    path = tmp_path / "shapes.ttf"
    path.write_bytes(data)
    image = await _render([_icon("shp:square")], icon_sets={"shp": IconSet(path, index)})
    assert image.convert("L").getextrema()[0] == 0


def test_font_is_cached_per_size(shapes):
    assert shapes.get_font(32) is shapes.get_font(32)
    assert shapes.get_font(32) is not shapes.get_font(33)


MDI_HOME = IconPath(0, 0, 24, 24, "M10 20v-6h4v6h5v-8h3L12 3L2 12h3v8z")


@pytest.mark.parametrize("size", [12, 16, 24, 32, 48, 96, 200])
async def test_built_font_matches_bundled_mdi_glyph(size):
    """A font built from an MDI path reproduces the bundled MDI glyph pixel for pixel."""
    data, index = build_icon_font({"home": MDI_HOME})
    rebuilt = IconSet(data, index)
    canvas = size + 20

    async def render(value, **kwargs):
        element = {"type": "icon", "value": value, "x": 10, "y": 10, "size": size}
        image = await generate_image(width=canvas, height=canvas, elements=[element], **kwargs)
        return image.convert("L")

    ours = await render("re:home", icon_sets={"re": rebuilt})
    bundled = await render("mdi:home")
    assert bundled.getextrema()[0] == 0
    assert ours.tobytes() == bundled.tobytes()


MDI_ACCOUNT = IconPath(
    0,
    0,
    24,
    24,
    "M12 4a4 4 0 0 1 4 4a4 4 0 0 1-4 4a4 4 0 0 1-4-4a4 4 0 0 1 4-4m0 10c4.42 0 8 1.79 8 4v2H4v-2c0-2.21 3.58-4 8-4",
)


@pytest.mark.parametrize("size", [16, 24, 48, 96])
async def test_curved_icon_stays_close_to_bundled_mdi_glyph(size):
    """Curves are converted separately from the bundled font, so allow 1% of the ink to differ."""
    data, index = build_icon_font({"account": MDI_ACCOUNT})
    canvas = size + 20

    async def render(value, **kwargs):
        element = {"type": "icon", "value": value, "x": 10, "y": 10, "size": size}
        image = await generate_image(width=canvas, height=canvas, elements=[element], **kwargs)
        return image.convert("L")

    ours = await render("re:account", icon_sets={"re": IconSet(data, index)})
    bundled = await render("mdi:account")
    differing = sum(1 for a, b in zip(ours.getdata(), bundled.getdata()) if a != b)
    inked = sum(1 for p in bundled.getdata() if p == 0)
    assert inked > 0
    assert differing <= inked * 0.01


async def test_sequence_raises_for_invalid_size():
    element = {"type": "icon_sequence", "icons": ["mdi:home"], "x": 0, "y": 0, "size": 0}
    with pytest.raises(ValueError):
        await _render([element])


async def test_sequence_raises_for_broken_icon_font():
    broken = IconSet(b"not a font", {"x": "F0000"})
    element = {"type": "icon_sequence", "icons": ["bad:x"], "x": 0, "y": 0, "size": 16}
    with pytest.raises(ValueError, match="Failed to load icon font"):
        await _render([element], icon_sets={"bad": broken})


@pytest.mark.parametrize("codepoint", ["zz", "", "-5", "FFFFFFFFFF", None, 5])
def test_unusable_index_entries_count_as_missing(codepoint):
    assert IconSet(b"", {"x": codepoint}).char("x") is None
