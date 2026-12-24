"""What ``measure_text(exact_layout=True)`` reports is what ``exact_layout: true`` draws.

Expected pictures are drawn here with the same Pillow, one measured line at a time, so the
tests do not depend on one platform's rasterizer.
"""

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont, features

from odl_renderer import TextMetrics, generate_image, line_pitch, measure_text

WIDTH, HEIGHT, X, Y = 420, 320, 20, 30
LONG = "The quick brown fox jumps over the lazy dog"
CASES = {
    "single": ("Tiger", {}),
    "explicit breaks": ("One\nTwo gyp\n\nFour", {}),
    "breaks and width": ("Milk and bread\nEggs\n\nA longer line that has to wrap", {"max_width": 130}),
    "tight spacing": (LONG, {"max_width": 150, "spacing": 0}),
    "wide spacing": (LONG, {"max_width": 150, "spacing": 17}),
    "line limit": (LONG, {"max_width": 110, "max_lines": 2}),
    "limit without width": ("One\nTwo\nThree", {"max_lines": 2}),
    "truncated": (LONG, {"max_width": 140, "truncate": True}),
    "truncated breaks": (f"{LONG}\nshort\n{LONG}", {"max_width": 140, "truncate": True}),
    "truncated and limited": (f"{LONG}\n{LONG}\nend", {"max_width": 140, "truncate": True, "max_lines": 2}),
    "long label": ("Donaudampfschifffahrtsgesellschaft now", {"max_width": 100}),
    "digits": ("11:11\n20:48", {}),
    "kerning": ("LT.VT.PoVA", {}),
    "accents": ("Ångström Één\nŻółć Çà", {"max_width": 200}),
    "stroke": ("Out lined gypsy text", {"max_width": 110, "stroke_width": 2}),
    "kept spaces": ("  a   b\nc", {"max_width": 200}),
    "empty": ("", {"max_width": 50}),
}
FONTS = [("ppb", 12), ("ppb", 20), ("ppb", 33), ("rbm", 12), ("rbm", 20), ("rbm", 27)]


async def draw(element):
    base = {"type": "text", "x": X, "y": Y, "exact_layout": True}
    img = await generate_image(width=WIDTH, height=HEIGHT, elements=[{**base, **element}], background="white")
    return img.convert("RGB")


def expected_picture(metrics, font, spacing=5, stroke_width=0):
    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    pen = ImageDraw.Draw(img)
    pen.fontmode = "1"
    for index, line in enumerate(metrics.lines):
        baseline = Y + metrics.baseline + index * line_pitch(font, spacing, stroke_width)
        pen.text(
            (X + stroke_width, baseline),
            line,
            fill="black",
            font=font,
            anchor="ls",
            stroke_width=stroke_width,
            stroke_fill="red",
        )
    return img


def ink_box(img):
    return ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()


def same(first, second):
    return ImageChops.difference(first, second).getbbox() is None


@pytest.fixture(params=["basic", "raqm"])
def get_font(request, load_font):
    """Load a bundled font with each of Pillow's layout engines."""
    if request.param == "raqm" and not (features.check("raqm") and features.check("fribidi")):
        pytest.skip("Pillow has no raqm here")
    engine = {"basic": ImageFont.Layout.BASIC, "raqm": ImageFont.Layout.RAQM}[request.param]
    return lambda name, size: ImageFont.FreeTypeFont(load_font(name, size).path, size, layout_engine=engine)


@pytest.mark.parametrize("font_name, size", FONTS)
@pytest.mark.parametrize("case", CASES)
async def test_drawing_matches_measured_lines_and_baselines(get_font, case, font_name, size):
    value, options = CASES[case]
    font = get_font(font_name, size)
    metrics = measure_text(value, font, exact_layout=True, **options)

    drawn = await draw({"value": value, "font": font, "stroke_fill": "red", **options})

    drawing_options = {key: options[key] for key in ("spacing", "stroke_width") if key in options}
    assert same(drawn, expected_picture(metrics, font, **drawing_options))


@pytest.mark.parametrize("font_name, size", FONTS)
@pytest.mark.parametrize("case", CASES)
async def test_color_markup_changes_colors_only(get_font, case, font_name, size):
    """Markup, even across lines, in mid word or cut by a limit, moves nothing."""
    value, options = CASES[case]
    middle = len(value) // 2
    # Another spelling of the default black, so that two runs are drawn instead of one.
    marked = f"[#000000]{value[:middle]}[/#000000]{value[middle:]}"
    font = get_font(font_name, size)

    assert measure_text(marked, font, exact_layout=True, parse_colors=True, **options) == measure_text(
        value, font, exact_layout=True, **options
    )
    plain = await draw({"value": value, "font": font, "stroke_fill": "red", **options})
    colored = await draw({"value": marked, "font": font, "stroke_fill": "red", "parse_colors": True, **options})
    assert same(plain, colored)


@pytest.mark.parametrize("font_name, size", FONTS)
@pytest.mark.parametrize("spacing", [0, 5, 14])
@pytest.mark.parametrize("parse_colors", [False, True])
async def test_ink_stands_on_the_measured_baselines(load_font, font_name, size, spacing, parse_colors):
    """Letters without a descender end on the baseline: the row above it has ink, it has none."""
    font = load_font(font_name, size)
    value = "HEH\nHIH\nHLH"
    metrics = measure_text(value, font, 200, spacing=spacing, exact_layout=True)
    drawn = await draw(
        {
            "value": f"[red]{value}[/red]" if parse_colors else value,
            "font": font,
            "spacing": spacing,
            "max_width": 200,
            "parse_colors": parse_colors,
        }
    )
    for index in range(3):
        baseline = Y + metrics.baseline + index * line_pitch(font, spacing)
        assert ink_box(drawn.crop((0, baseline - 1, WIDTH, baseline))) is not None
        assert ink_box(drawn.crop((0, baseline, WIDTH, baseline + 1))) is None


async def test_markup_colors_the_right_characters_after_wrapping_and_truncating(load_font):
    font = load_font("ppb", 20)
    value = "plain [red]red words that wrap[/red]"
    options = {"max_width": 100, "max_lines": 2}
    lines = measure_text(value, font, parse_colors=True, exact_layout=True, **options).lines
    assert lines[0].startswith("plain") and lines[1].endswith("...")

    drawn = await draw({"value": value, "font": font, "parse_colors": True, **options})
    second_line = drawn.crop((0, Y + line_pitch(font) + font.getmetrics()[1], WIDTH, HEIGHT))
    assert {color for _, color in second_line.getcolors()} == {(255, 255, 255), (255, 0, 0)}


@pytest.mark.parametrize("parse_colors", [False, True])
@pytest.mark.parametrize("font_name, size", FONTS)
async def test_plain_text_keeps_its_place(load_font, font_name, size, parse_colors):
    """Without a width or stroke, the option draws what plain text at anchor "la" always drew."""
    options = {"value": "One\nTwo gyp\n\nÅfour", "font": load_font(font_name, size), "anchor": "la"}
    legacy = await draw({**options, "exact_layout": False})
    assert same(legacy, await draw({**options, "parse_colors": parse_colors}))


def test_explicit_breaks_are_kept_with_a_width(load_font):
    font = load_font("ppb", 20)
    assert measure_text("a\n\nb c", font, 300, exact_layout=True).lines == ("a", "", "b c")
    assert measure_text("a\n\nb c", font, 300).lines == ("a b c",)


@pytest.mark.parametrize("stroke_width", [0, 3])
@pytest.mark.parametrize("value", [LONG, "11:47", "AVATo Wj", "Ångström"])
def test_text_fits_in_its_own_measured_width(get_font, value, stroke_width):
    """A layout engine may pass the measured width back without causing a new line break."""
    font = get_font("ppb", 20)
    options = {"stroke_width": stroke_width, "exact_layout": True}
    metrics = measure_text(value, font, **options)
    assert measure_text(value, font, metrics.width, **options) == metrics
    assert measure_text(value, font, 170, **options).width <= 170


def test_width_shows_a_word_that_cannot_fit(load_font):
    metrics = measure_text("an unbreakableverylongword", load_font("ppb", 20), 90, exact_layout=True)
    assert metrics.lines == ("an", "unbreakableverylongword")
    assert metrics.width > 90


async def test_changing_digits_keep_the_baseline(load_font):
    """The default anchor is the top of the box, not the top of the ink."""
    font = load_font("ppb", 33)
    bottoms = {ink_box(await draw({"value": value, "font": font}))[3] for value in ("H11", "Å11", "x1H")}
    assert bottoms == {Y + measure_text("0", font, exact_layout=True).baseline}


@pytest.mark.parametrize("parse_colors", [False, True])
@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("anchor", ["la", "lt", "mm", "ms", "rb", "rd"])
async def test_anchor_places_the_measured_box(load_font, anchor, align, parse_colors):
    font = load_font("ppb", 20)
    value = "Hello Hallo H\nHi"
    metrics = measure_text(value, font, exact_layout=True)
    options = {"value": value, "font": font, "align": align, "parse_colors": parse_colors}
    x = 200 + {"l": 0, "m": -(metrics.width // 2), "r": -metrics.width}[anchor[0]]
    y = (
        150
        + {
            "a": 0,
            "t": 0,
            "m": -(metrics.height // 2),
            "s": -metrics.baseline,
            "b": -metrics.height,
            "d": -metrics.height,
        }[anchor[1]]
    )
    anchored = await draw({**options, "x": 200, "y": 150, "anchor": anchor})
    assert same(anchored, await draw({**options, "x": x, "y": y}))
    ink = ink_box(anchored)
    assert ink[0] >= x - 1 and ink[2] <= x + metrics.width
    assert ink[1] >= y and ink[3] <= y + metrics.height


async def test_unsupported_anchor_is_an_error():
    with pytest.raises(Exception, match="Unsupported text anchor"):
        await draw({"value": "a", "anchor": "zz"})


async def test_next_element_stacks_below_the_measured_box(load_font):
    font = load_font("ppb", 20)
    metrics = measure_text("One\nTwo", font, exact_layout=True)
    shared = {"type": "text", "x": X, "font": font, "exact_layout": True}
    first = {**shared, "value": "One\nTwo", "y": Y}
    pictures = [
        await generate_image(width=WIDTH, height=HEIGHT, elements=[first, {**shared, "value": "H", **place}])
        for place in ({"y_padding": 4}, {"y": Y + metrics.height + 4})
    ]
    assert same(*(picture.convert("RGB") for picture in pictures))


@pytest.mark.parametrize("stroke_width", [0, 2])
@pytest.mark.parametrize("anchor", ["la", "lm", "mm", "rs"])
async def test_multiline_measures_and_draws_with_and_without_markup(load_font, anchor, stroke_width):
    font = load_font("ppb", 20)
    offset_y = 31
    metrics = measure_text(
        "Hello\nHi",
        font,
        spacing=offset_y - line_pitch(font, 0, stroke_width),
        stroke_width=stroke_width,
        exact_layout=True,
    )
    shared = {
        "type": "multiline",
        "x": 200,
        "y": 100,
        "delimiter": "|",
        "offset_y": offset_y,
        "font": font,
        "anchor": anchor,
        "stroke_width": stroke_width,
        "stroke_fill": "red",
    }
    plain = await draw({**shared, "value": "Hello|Hi"})
    colored = await draw({**shared, "value": "[#000000]Hel[/#000000]lo|H[#000000]i[/#000000]", "parse_colors": True})
    assert same(plain, colored)

    first_height = metrics.height - offset_y
    top = 100 - {"a": 0, "m": first_height // 2, "s": metrics.baseline}[anchor[1]]
    last_baseline = top + metrics.baseline + offset_y
    left, ink_top, right, bottom = ink_box(plain)
    assert bottom == last_baseline + stroke_width
    assert ink_top >= top
    assert right - left <= metrics.width


async def test_without_the_option_output_is_unchanged(load_font):
    """Breaks are still dropped with a width and ``max_lines`` is still ignored."""
    legacy = {"font": load_font("ppb", 20), "max_width": 300, "exact_layout": False}
    broken = await draw({**legacy, "value": "One\nTwo", "max_lines": 1})
    assert same(broken, await draw({**legacy, "value": "One Two"}))


@pytest.mark.parametrize("exact_layout", [False, True])
def test_metrics_report_font_ascent_descent_and_baseline(load_font, exact_layout):
    font = load_font("rbm", 27)
    metrics = measure_text("One\nTwo", font, exact_layout=exact_layout)
    assert (metrics.ascent, metrics.descent) == font.getmetrics()
    assert metrics.baseline == metrics.ascent


def test_metrics_can_still_be_built_from_three_values():
    metrics = TextMetrics(10, 20, ("a", "b"))
    assert metrics.text == "a\nb"
    assert (metrics.ascent, metrics.descent, metrics.baseline) == (0, 0, 0)
