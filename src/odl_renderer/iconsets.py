"""Icon sets beyond the bundled Material Design Icons.

An icon set is a font plus a ``{name: codepoint}`` index. This module turns
icon path data (for example from an Iconify JSON collection) into such a font,
so that any monochrome icon set renders through the same text path as MDI.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from PIL import ImageFont

_LOGGER = logging.getLogger(__name__)

# Metrics of the bundled MDI font. Fonts built here use the same ones, so an
# icon from any set occupies exactly the box an MDI icon of that size does.
UNITS_PER_EM = 512
ASCENT = 448
DESCENT = -64
FIRST_CODEPOINT = 0xF0000
MAX_ICONS = 0xFFFFD - FIRST_CODEPOINT + 1

# Largest deviation, in font units, when cubic curves become quadratic ones.
_MAX_CURVE_ERROR = 0.5

# Straight pieces per curve when an even-odd outline is flattened for analysis.
_CURVE_STEPS = 8
# Side, in pixels, of the grid on which an even-odd conversion is verified,
# and the number of differing pixels that ties on pixel centres may account for.
_EVEN_ODD_CHECK_SIZE = 96
_EVEN_ODD_TOLERANCE = 4

_FONTTOOLS_HINT = "build_icon_font requires fonttools. Install it with: pip install odl-renderer[icons]"

# Iconify's defaults when a collection or icon omits a dimension.
_DEFAULT_DIMENSIONS: dict[str, float] = {"left": 0, "top": 0, "width": 16, "height": 16}

# One tag: closing slash, name, attributes, self-closing slash.
_TAG_RE = re.compile(r'\s*<(/?)([A-Za-z][\w:.-]*)((?:\s+[\w:.-]+="[^"]*")*)\s*(/?)>\s*')
_SUPPORTED_ELEMENTS = ("path", "g")
_CURRENT_COLOR = "currentColor"
_HEX_COLOR_RE = re.compile(r"#([0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})")
_RGB_COLOR_RE = re.compile(r"rgb\(\s*[\d.]+%?\s*(?:,\s*|\s+)[\d.]+%?\s*(?:,\s*|\s+)[\d.]+%?\s*\)")
_ATTRIBUTE_RE = re.compile(r'([\w:.-]+)="([^"]*)"')
_FIRST_TAG_RE = re.compile(r"<([A-Za-z][\w:.-]*)")
_NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
_LEADING_RELATIVE_MOVE_RE = re.compile(rf"\s*m\s*({_NUMBER})\s*,?\s*({_NUMBER})\s*,?\s*(.*)", re.DOTALL)
# Largest coordinate a TrueType glyph can hold.
_MAX_COORDINATE = 32767


@dataclass(frozen=True)
class IconPath:
    """Outline of one icon: a viewBox and SVG path data.

    Attributes:
        left: Left edge of the viewBox.
        top: Top edge of the viewBox.
        width: Width of the viewBox.
        height: Height of the viewBox.
        d: Path data filled with the nonzero rule; may be empty.
        even_odd: Further paths, each filled on its own with the even-odd rule.
    """

    left: float
    top: float
    width: float
    height: float
    d: str
    even_odd: tuple[str, ...] = ()


@dataclass
class ParsedIconSet:
    """Result of parsing an icon collection.

    Attributes:
        icons: Usable icons by name, aliases included.
        skipped: Reason by name for every icon that cannot be represented.
    """

    icons: dict[str, IconPath] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


class IconSet:
    """A font of icons plus the index that maps icon names to its glyphs.

    Create one instance per icon set and pass the same object to every
    ``generate_image`` call: loaded fonts are cached on the instance, one per
    size, so a fresh instance per render reloads the font each time. Instances
    may be shared between concurrent renders.

    Args:
        font: Font file contents, or the path of a font file. Nothing is read
            until the first icon is drawn.
        index: ``{name: hex codepoint}``, as returned by ``build_icon_font``.
    """

    def __init__(self, font: bytes | str | os.PathLike[str], index: Mapping[str, str]) -> None:
        self._font: bytes | str = font if isinstance(font, bytes) else os.fspath(font)
        self._index: dict[str, str] = dict(index)
        # No lock: a race between threads only loads the same font twice.
        self._fonts: dict[int, ImageFont.FreeTypeFont] = {}

    @property
    def index(self) -> Mapping[str, str]:
        """The ``{name: hex codepoint}`` index."""
        return self._index

    def char(self, name: str) -> str | None:
        """Return the character that draws ``name``, or None if the set lacks it."""
        codepoint = self._index.get(name)
        if not codepoint:
            return None
        try:
            return chr(int(codepoint, 16))
        except (TypeError, ValueError, OverflowError):
            return None

    def get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """Return the font at ``size`` pixels, loading it on first use.

        Raises:
            ValueError: If the font cannot be loaded.
        """
        font = self._fonts.get(size)
        if font is None:
            source = io.BytesIO(self._font) if isinstance(self._font, bytes) else self._font
            try:
                font = ImageFont.truetype(source, size)
            except OSError as err:
                raise ValueError(f"Failed to load icon font: {err}") from err
            self._fonts[size] = font
        return font


def _path_data(body: str) -> tuple[tuple[str, tuple[str, ...]] | None, str]:
    """Extract path data from an icon body.

    The body may nest ``<path>`` elements in ``<g>`` groups. A group passes its
    ``fill`` and ``fill-rule`` on to its children, which may override them.

    Returns:
        ``((d, even_odd), "")`` when the body consists solely of supported
        elements, otherwise ``(None, reason)``. ``d`` joins the paths filled
        with the nonzero rule; ``even_odd`` lists the others one by one,
        because the even-odd rule applies to each path on its own.
    """
    tokens: list[tuple[str, str, str, str]] = []
    position = 0
    while position < len(body):
        match = _TAG_RE.match(body, position)
        if match is None:
            tokens = []
            break
        tokens.append((match.group(1), match.group(2), match.group(3), match.group(4)))
        position = match.end()

    if not tokens:
        tag = _FIRST_TAG_RE.search(body)
        if tag is not None and tag.group(1) not in _SUPPORTED_ELEMENTS:
            return None, f"unsupported element <{tag.group(1)}>"
        return None, "unparseable body"

    parts: list[str] = []
    even_odd: list[str] = []
    paints: set[str] = set()
    invisible_paths = False
    # Open elements, innermost last: (tag, inherited fill, inherited fill-rule).
    # A loop with an explicit stack, so that nesting depth cannot exhaust recursion.
    open_elements: list[tuple[str, str, str]] = []
    for closing, tag_name, raw_attributes, self_closing in tokens:
        if closing:
            if raw_attributes or self_closing or not open_elements or open_elements[-1][0] != tag_name:
                return None, "unparseable body"
            open_elements.pop()
            continue
        if open_elements and open_elements[-1][0] == "path":
            return None, "unparseable body"
        if tag_name not in _SUPPORTED_ELEMENTS:
            return None, f"unsupported element <{tag_name}>"

        _, fill, fill_rule = open_elements[-1] if open_elements else ("", _CURRENT_COLOR, "nonzero")
        d = ""
        for name, value in _ATTRIBUTE_RE.findall(raw_attributes):
            if name == "d" and tag_name == "path":
                d = value.strip()
            elif name == "fill":
                paint = _paint(value)
                if paint is None:
                    return None, f"unsupported fill '{value}'"
                if paint != "inherit":
                    fill = paint
            elif name == "fill-rule":
                if value not in ("nonzero", "evenodd"):
                    return None, "unsupported attribute 'fill-rule'"
                fill_rule = value
            elif name != "clip-rule":
                return None, f"unsupported attribute '{name}'"

        if tag_name == "path":
            if fill == "none":
                # Neither filled nor stroked: the path draws nothing.
                invisible_paths = True
            else:
                if not d:
                    return None, "missing path data"
                paints.add(fill)
                (even_odd if fill_rule == "evenodd" else parts).append(_absolute_start(d))
        if not self_closing:
            open_elements.append((tag_name, fill, fill_rule))

    if open_elements:
        return None, "unparseable body"
    if not parts and not even_odd:
        return None, "unsupported fill 'none'" if invisible_paths else "missing path data"
    if len(paints) > 1:
        # One colour, whichever it is, can be drawn as a single shape in the
        # element's colour. Several colours cannot.
        return None, "multiple colours"
    return (" ".join(parts), tuple(even_odd)), ""


def _paint(value: str) -> str | None:
    """Normalise a ``fill`` value, or return None if it is not a solid colour.

    Returns ``"none"`` for invisible paint, ``"inherit"`` for the inherited
    one, and otherwise a canonical spelling, so that ``#F00`` and ``#ff0000``
    compare equal.
    """
    text = value.strip()
    if text == "currentColor":
        return _CURRENT_COLOR
    lowered = text.lower()
    if lowered in ("none", "transparent"):
        return "none"
    if lowered == "inherit":
        return "inherit"
    hex_match = _HEX_COLOR_RE.fullmatch(lowered)
    if hex_match is not None:
        digits = hex_match.group(1)
        if len(digits) in (3, 4):
            digits = "".join(digit * 2 for digit in digits)
        if len(digits) == 8:
            if digits[6:] != "ff":
                return None  # translucent
            digits = digits[:6]
        return f"#{digits}"
    if _RGB_COLOR_RE.fullmatch(lowered) is not None:
        return re.sub(r"\s+", "", lowered)
    if lowered.isalpha():
        return lowered  # a colour name
    return None


def _absolute_start(d: str) -> str:
    """Rewrite a leading relative ``m`` as the absolute move it means.

    A path's first ``m`` is relative to the origin. Once several paths are
    joined into one, it would be relative to the end of the previous path
    instead, which displaces the shape.
    """
    match = _LEADING_RELATIVE_MOVE_RE.fullmatch(d)
    if match is None:
        return d
    x, y, rest = match.groups()
    # Coordinate pairs that follow a relative move are relative lines.
    implicit_line = "l" if rest[:1] in "+-.0123456789" and rest else ""
    return f"M{x} {y}{implicit_line}{rest}"


def _dimensions(source: Mapping[str, Any], defaults: Mapping[str, float]) -> dict[str, float] | None:
    """Read left/top/width/height from a mapping, or None when one is not a number."""
    result: dict[str, float] = {}
    for key, default in defaults.items():
        value = source.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            if not math.isfinite(value):
                return None
        except OverflowError:
            return None
        result[key] = value
    return result


def parse_iconify(data: Mapping[str, Any]) -> ParsedIconSet:
    """Parse an Iconify JSON icon collection into path data.

    Pure data transformation without I/O. Only icons made solely of filled
    ``<path>`` elements in a single colour, optionally nested in ``<g>``
    groups, are accepted; every other icon is listed in ``skipped`` with the
    reason. Paths using the even-odd fill rule are returned separately in
    ``IconPath.even_odd``; ``build_icon_font`` converts them. The colour itself
    is not kept: an icon given in one fixed colour, as many brand logos are,
    is drawn in the element's colour like any other.

    Args:
        data: The decoded Iconify JSON (``{"prefix": ..., "icons": {...}}``).

    Returns:
        The usable icons and the skipped ones.

    Raises:
        ValueError: If ``data`` is not an Iconify icon collection.
    """
    if not isinstance(data, Mapping) or not isinstance(data.get("icons"), Mapping):
        raise ValueError("Not an Iconify icon set: expected an object with an 'icons' object")

    parsed = ParsedIconSet()
    set_dimensions = _dimensions(data, _DEFAULT_DIMENSIONS) or dict(_DEFAULT_DIMENSIONS)

    for name, icon in data["icons"].items():
        name = str(name)
        if not isinstance(icon, Mapping) or not isinstance(icon.get("body"), str):
            parsed.skipped[name] = "unparseable body"
            continue
        dimensions = _dimensions(icon, set_dimensions)
        if dimensions is None:
            parsed.skipped[name] = "invalid dimensions"
            continue
        paths, reason = _path_data(icon["body"])
        if paths is None:
            parsed.skipped[name] = reason
            continue
        parsed.icons[name] = IconPath(d=paths[0], even_odd=paths[1], **dimensions)

    aliases = data.get("aliases")
    if isinstance(aliases, Mapping):
        _resolve_aliases(aliases, parsed)
    return parsed


def _resolve_aliases(aliases: Mapping[Any, Any], parsed: ParsedIconSet) -> None:
    """Add plain aliases to ``parsed``; record the rest as skipped."""
    plain: dict[str, str] = {}
    for name, alias in aliases.items():
        name = str(name)
        if name in parsed.icons or name in parsed.skipped:
            continue
        if not isinstance(alias, Mapping) or not isinstance(alias.get("parent"), str):
            parsed.skipped[name] = "alias parent not found"
        elif set(alias) - {"parent"}:
            parsed.skipped[name] = "alias with transform"
        else:
            plain[name] = alias["parent"]

    for name in plain:
        target = name
        seen: set[str] = set()
        while target in plain and target not in seen:
            seen.add(target)
            target = plain[target]
        icon = parsed.icons.get(target)
        if icon is None or target in plain:
            parsed.skipped[name] = "alias parent not found"
        else:
            parsed.icons[name] = icon


_Point = tuple[float, float]
# One closed outline: the pen operations that draw it, and the same outline
# flattened to a polygon for geometry.
_Contour = tuple[list[tuple[str, Any]], list[_Point]]


def _contours(d: str, transform: Any) -> list[_Contour]:
    """Convert path data to quadratic contours in font units, with a polygon for each."""
    from fontTools.pens.basePen import decomposeQuadraticSegment
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.recordingPen import RecordingPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.svgLib.path import parse_path

    recording = RecordingPen()
    parse_path(d, TransformPen(Cu2QuPen(recording, _MAX_CURVE_ERROR), transform))

    contours: list[_Contour] = []
    operations: list[tuple[str, Any]] = []
    polygon: list[_Point] = []
    for operation, arguments in recording.value:
        operations.append((operation, arguments))
        if operation in ("moveTo", "lineTo"):
            polygon.append(arguments[0])
        elif operation == "qCurveTo":
            start = polygon[-1]
            for control, end in decomposeQuadraticSegment(arguments):
                for step in range(1, _CURVE_STEPS + 1):
                    t = step / _CURVE_STEPS
                    a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
                    polygon.append(
                        (a * start[0] + b * control[0] + c * end[0], a * start[1] + b * control[1] + c * end[1])
                    )
                start = end
        elif operation in ("closePath", "endPath"):
            if len(polygon) >= 3 and _signed_area(polygon) != 0:
                contours.append((operations, polygon))
            operations, polygon = [], []
    return contours


def _draw_with_even_odd(icon: IconPath, transform: Any, pen: Any) -> None:
    """Draw an icon that has even-odd paths so that it fills correctly under the nonzero rule.

    Font outlines only know the nonzero rule. For outlines that nest without
    crossing, both rules give the same picture once every outline runs
    opposite to the one enclosing it: outermost one way, holes the other way,
    islands inside holes the first way again. The even-odd paths are
    reoriented accordingly, in whichever of the two possible senses also
    combines correctly with the icon's nonzero paths. The result is checked
    against the intended picture on a coarse grid.

    Raises:
        ValueError: If neither sense reproduces the picture, for example
            because outlines of an even-odd path cross each other.
    """
    from fontTools.pens.reverseContourPen import ReverseContourPen

    nonzero = _contours(icon.d, transform) if icon.d else []
    parts = [_contours(d, transform) for d in icon.even_odd]

    nonzero_polygons = [polygon for _, polygon in nonzero]
    expected = _coverage(nonzero_polygons, even_odd=False)
    ink = 0
    for part in parts:
        part_rows = _coverage([polygon for _, polygon in part], even_odd=True)
        expected = [row | part_row for row, part_row in zip(expected, part_rows, strict=True)]
    ink = sum(row.bit_count() for row in expected)

    # For each even-odd contour: is it clockwise, and how many contours of its own path enclose it?
    described = [
        (
            operations,
            polygon,
            _signed_area(polygon) < 0,
            sum(1 for other in part if other[1] is not polygon and _contains(other[1], polygon[0])),
        )
        for part in parts
        for operations, polygon in part
    ]

    for outer_clockwise in (True, False):
        reverse = [clockwise != ((depth % 2 == 0) == outer_clockwise) for _, _, clockwise, depth in described]
        oriented = [
            polygon[::-1] if flip else polygon for (_, polygon, _, _), flip in zip(described, reverse, strict=True)
        ]
        actual = _coverage(nonzero_polygons + oriented, even_odd=False)
        differing = sum((a ^ b).bit_count() for a, b in zip(actual, expected, strict=True))
        if differing <= max(_EVEN_ODD_TOLERANCE, ink * 0.01):
            break
    else:
        raise ValueError("even-odd path with crossing outlines cannot be converted")

    for operations, _ in nonzero:
        for operation, arguments in operations:
            getattr(pen, operation)(*arguments)
    for (operations, _, _, _), flip in zip(described, reverse, strict=True):
        target = ReverseContourPen(pen) if flip else pen
        for operation, arguments in operations:
            getattr(target, operation)(*arguments)


def _coverage(polygons: list[list[_Point]], *, even_odd: bool) -> list[int]:
    """Rasterise polygons in font units onto a coarse grid, one bit mask per row.

    A pixel is covered when its centre is inside, by the even-odd rule or by
    the nonzero rule over all polygons together.
    """
    size = _EVEN_ODD_CHECK_SIZE
    scale = size / UNITS_PER_EM
    crossings: list[list[tuple[float, int]]] = [[] for _ in range(size)]
    for polygon in polygons:
        points = [(x * scale, (ASCENT - y) * scale) for x, y in polygon]
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1], strict=True):
            if y1 == y2:
                continue
            direction = 1 if y2 > y1 else -1
            low, high = (y1, y2) if y1 < y2 else (y2, y1)
            for row in range(max(0, math.ceil(low - 0.5)), min(size, math.ceil(high - 0.5))):
                crossings[row].append((x1 + (row + 0.5 - y1) * (x2 - x1) / (y2 - y1), direction))

    rows: list[int] = []
    for row_crossings in crossings:
        row_crossings.sort()
        mask = 0
        winding = 0
        for (x, direction), (next_x, _) in zip(row_crossings, row_crossings[1:], strict=False):
            winding += direction
            if (winding & 1) if even_odd else winding:
                first = max(0, math.ceil(x - 0.5))
                last = min(size, math.ceil(next_x - 0.5))
                if last > first:
                    mask |= ((1 << (last - first)) - 1) << first
        rows.append(mask)
    return rows


def _signed_area(polygon: list[_Point]) -> float:
    """Shoelace area: positive for counter-clockwise with y pointing up."""
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True)) / 2


def _contains(polygon: list[_Point], point: _Point) -> bool:
    """Whether ``point`` lies inside ``polygon`` (ray casting)."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _require_fonttools() -> None:
    """Raise a helpful ImportError when fonttools is not installed."""
    try:
        import fontTools.fontBuilder  # noqa: F401
    except ImportError as err:
        raise ImportError(_FONTTOOLS_HINT) from err


def build_icon_font(icons: Mapping[str, IconPath]) -> tuple[bytes, dict[str, str]]:
    """Build a font with one glyph per icon.

    Each viewBox is scaled uniformly to fit the em square and centred in it,
    using the metrics of the bundled MDI font. Icons whose path data cannot be
    drawn, whose viewBox has no positive size, or whose even-odd paths cannot
    be expressed with the nonzero rule that fonts use, are left out with a
    warning.

    The build is CPU-bound and slow compared with rendering; run it once, off
    the event loop, and keep the result. For scale: a set of about 1,900 icons
    took 1.9 seconds on a 2020s laptop and produced a 1.5 MB font; expect
    several times that on a single-board computer.

    Args:
        icons: Icon outlines by name, for example ``parse_iconify(...).icons``.

    Returns:
        The font file contents and a ``{name: hex codepoint}`` index in the
        same shape as the bundled MDI metadata.

    Raises:
        ImportError: If fonttools is not installed.
        ValueError: If there are no icons, too many, or none is usable.
    """
    _require_fonttools()
    from fontTools.fontBuilder import FontBuilder
    from fontTools.misc.transform import Transform
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.svgLib.path import parse_path

    if not icons:
        raise ValueError("No icons to build a font from")
    if len(icons) > MAX_ICONS:
        raise ValueError(f"Too many icons for one font: {len(icons)} (maximum {MAX_ICONS})")

    # TrueType outlines without hinting, like the bundled MDI font: FreeType then
    # rasterises both identically, which CFF outlines do not achieve at every size.
    glyphs: dict[str, Any] = {".notdef": TTGlyphPen(None).glyph()}
    cmap: dict[int, str] = {}
    index: dict[str, str] = {}

    for name in sorted(icons):
        icon = icons[name]
        # Everything that can go wrong for one icon stays inside this block,
        # so that a single bad icon never fails the whole set.
        try:
            if not (icon.width > 0 and icon.height > 0):
                raise ValueError("viewBox has no positive size")
            scale = UNITS_PER_EM / max(icon.width, icon.height)
            offset_x = (UNITS_PER_EM - icon.width * scale) / 2 - icon.left * scale
            offset_y = ASCENT - (UNITS_PER_EM - icon.height * scale) / 2 + icon.top * scale
            if not all(math.isfinite(value) for value in (scale, offset_x, offset_y)):
                raise ValueError("viewBox is not finite")
            glyph_pen = TTGlyphPen(None)
            transform = Transform(scale, 0, 0, -scale, offset_x, offset_y)
            if icon.even_odd:
                _draw_with_even_odd(icon, transform, glyph_pen)
            else:
                parse_path(icon.d, TransformPen(Cu2QuPen(glyph_pen, _MAX_CURVE_ERROR), transform))
            glyph = glyph_pen.glyph()
            if glyph.numberOfContours <= 0:
                raise ValueError("path data draws nothing")
            if any(abs(x) > _MAX_COORDINATE or abs(y) > _MAX_COORDINATE for x, y in glyph.coordinates):
                raise ValueError("path lies too far outside the viewBox")
        except Exception as err:  # noqa: BLE001 - any failure concerns this one icon only
            _LOGGER.warning("Skipping icon '%s': %s", name, err or type(err).__name__)
            continue

        codepoint = FIRST_CODEPOINT + len(index)
        glyph_name = f"icon{len(index):05d}"
        glyphs[glyph_name] = glyph
        cmap[codepoint] = glyph_name
        index[name] = f"{codepoint:X}"

    if not index:
        raise ValueError("None of the icons could be converted")

    builder = FontBuilder(UNITS_PER_EM, isTTF=True)
    builder.setupGlyphOrder(list(glyphs))
    builder.setupCharacterMap(cmap)
    builder.setupGlyf(glyphs)
    glyf_table = builder.font["glyf"]
    # The left side bearing must equal the outline's xMin, or the glyph shifts.
    builder.setupHorizontalMetrics({name: (UNITS_PER_EM, glyf_table[name].xMin) for name in glyphs})
    builder.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT)
    builder.setupNameTable({"familyName": "ODL Icons", "styleName": "Regular"})
    builder.setupOS2(sTypoAscender=ASCENT, sTypoDescender=DESCENT, usWinAscent=ASCENT, usWinDescent=-DESCENT)
    builder.setupPost()
    buffer = io.BytesIO()
    builder.save(buffer)
    return buffer.getvalue(), index
