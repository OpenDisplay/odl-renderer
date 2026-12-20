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
    """Outline of one icon: a viewBox and SVG path data."""

    left: float
    top: float
    width: float
    height: float
    d: str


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


def _path_data(body: str) -> tuple[str | None, str]:
    """Extract path data from an icon body.

    The body may nest ``<path>`` elements in ``<g>`` groups. A group passes its
    ``fill`` and ``fill-rule`` on to its children, which may override them.

    Returns:
        ``(d, "")`` when the body consists solely of supported elements,
        otherwise ``(None, reason)``.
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
                if fill_rule == "evenodd":
                    return None, "fill-rule evenodd"
                if not d:
                    return None, "missing path data"
                paints.add(fill)
                parts.append(_absolute_start(d))
        if not self_closing:
            open_elements.append((tag_name, fill, fill_rule))

    if open_elements:
        return None, "unparseable body"
    if not parts:
        return None, "unsupported fill 'none'" if invisible_paths else "missing path data"
    if len(paints) > 1:
        # One colour, whichever it is, can be drawn as a single shape in the
        # element's colour. Several colours cannot.
        return None, "multiple colours"
    return " ".join(parts), ""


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
    reason. The colour itself is not kept: an icon given in one fixed colour,
    as many brand logos are, is drawn in the element's colour like any other.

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
        d, reason = _path_data(icon["body"])
        if d is None:
            parsed.skipped[name] = reason
            continue
        parsed.icons[name] = IconPath(d=d, **dimensions)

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
    drawn, or whose viewBox has no positive size, are left out with a warning.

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
