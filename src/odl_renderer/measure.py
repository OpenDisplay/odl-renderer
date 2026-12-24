"""Text measurement and line layout, shared with the text elements' drawing.

Layout engines built on top of the renderer need to know how much space a text
element occupies before placing it. ``measure_text()`` answers that question with the
code the ``text`` and ``multiline`` elements draw with.

With ``exact_layout`` both sides use ``layout_text()``, so the measured lines, width,
height and baselines are the drawn ones. Without it the elements keep their original
output, which ``measure_text()`` describes for uncolored text drawn with anchor ``"la"``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby

from PIL import Image, ImageDraw, ImageFont

from .colors import COLOR_TOKEN_PATTERN
from .coordinates import coerce_bool, coerce_number
from .types import TextSegment

_ELLIPSIS = "..."
# Adding a character can make text narrower, as when Arabic letters join or several code points
# become one emoji. How many characters to look past: a heuristic, the longest case seen was 13.
_NARROWING_REACH = 16
_RIGHT_TO_LEFT = frozenset({"R", "AL", "AN", "RLE", "RLO", "RLI"})
_DRAW = ImageDraw.Draw(Image.new("1", (1, 1)))


@dataclass(frozen=True)
class TextMetrics:
    """Size of a text block when drawn with anchor ``"la"`` (left, ascender).

    Attributes:
        width: Width of the widest line in pixels.
        height: Height from the ascender of the first line to the descender of the last line.
        lines: The final lines after wrapping, truncation and line clamping.
        ascent: Font ascent: pixels from the ascender line down to the baseline.
        descent: Font descent: pixels from the baseline down to the descender line.
        baseline: Pixels from the top of the block down to the first baseline. Each further
            baseline is one ``line_pitch()`` lower.

    ``ascent``, ``descent`` and ``baseline`` are 0 when an instance is built without them.
    """

    width: int
    height: int
    lines: tuple[str, ...]
    ascent: int = 0
    descent: int = 0
    baseline: int = 0

    @property
    def text(self) -> str:
        """Lines joined with newlines, ready to pass as a text element ``value``."""
        return "\n".join(self.lines)


def line_pitch(font: ImageFont.FreeTypeFont, spacing: int = 5, stroke_width: int = 0) -> int:
    """Return the distance between consecutive lines of multiline text.

    Mirrors Pillow's multiline spacing: the bottom of an ``"A"`` bounding box
    plus stroke width plus ``spacing``.

    Args:
        font: Font used to draw the text.
        spacing: Extra pixels between lines (text element ``spacing`` field).
        stroke_width: Stroke width in pixels.

    Returns:
        Line pitch in pixels.
    """
    return int(_DRAW.textbbox((0, 0), "A", font=font, stroke_width=stroke_width)[3]) + stroke_width + spacing


def measure_text(
    value: object,
    font: ImageFont.FreeTypeFont,
    max_width: float | None = None,
    *,
    truncate: bool = False,
    max_lines: int | None = None,
    spacing: int = 5,
    stroke_width: int = 0,
    parse_colors: bool = False,
    exact_layout: bool = False,
) -> TextMetrics:
    """Measure a text block the way the ``text`` element renders it.

    Wrapping and truncation follow the ``text`` element: with ``max_width`` the
    text is word-wrapped, or truncated with an ellipsis when ``truncate`` is set.
    ``max_lines`` additionally clamps the result, ending the last kept line with
    an ellipsis.

    Heights come from font metrics (ascent + descent), not from glyph ink, so two
    blocks with the same line count always have the same height. Ink can reach slightly
    outside the box where the font does so, for example an accent on a capital letter or
    the tail of a leading ``j`` in an italic font, left of the box.

    Pass ``exact_layout=True`` together with ``exact_layout: true`` on the element, and the
    same settings on both, to get the drawn result exactly. Compared with the default:

    - Line breaks in ``value`` are kept when ``max_width`` is set. Each explicit line is
      wrapped or truncated by itself, and one that already fits keeps its spacing.
    - A line fits when its drawn width, stroke included, is at most ``max_width``. Only
      something that cannot be broken makes ``width`` larger than ``max_width``.
    - Color markup never affects breaks, width or baselines.
    - Measuring again with ``max_width`` set to the measured ``width`` gives the same lines,
      except in rare scripts or emoji sequences that get much narrower as characters are added, or when
      an unbreakable word made ``width`` larger than ``max_width``. Other lines can
      then use that extra width.
    - The box includes the stroke on all four sides.

    Args:
        value: Text content (coerced to ``str``).
        font: Font used to draw the text.
        max_width: Optional maximum line width in pixels.
        truncate: Truncate to a single line instead of wrapping.
        max_lines: Optional maximum number of lines (minimum 1). With ``exact_layout``,
            anything that is not a number of at least 1 means no limit.
        spacing: Extra pixels between lines.
        stroke_width: Stroke width in pixels.
        parse_colors: Strip ``[color]...[/color]`` markup before measuring.
        exact_layout: Measure text drawn with the element's ``exact_layout`` option.

    Returns:
        The measured size and the final lines.
    """
    if coerce_bool(exact_layout):
        return layout_text(
            value,
            font,
            max_width,
            truncate=truncate,
            max_lines=max_lines,
            spacing=spacing,
            stroke_width=stroke_width,
            parse_colors=parse_colors,
        ).metrics

    text = str(value)
    if parse_colors:
        text = "".join(segment.text for segment in parse_colored_text(text))

    lines = break_text(text, font, max_width, truncate=truncate).split("\n")
    if max_lines is not None and len(lines) > max(max_lines, 1):
        lines = lines[: max(max_lines, 1)]
        clamped = lines[-1] + _ELLIPSIS
        # Truncating "line..." keeps the full ellipsis when it fits, otherwise cuts the line itself.
        lines[-1] = clamped if max_width is None else _truncate_to_width(clamped, font, max_width)

    width = max(
        int(_DRAW.textbbox((0, 0), line, font=font, anchor="la", stroke_width=stroke_width)[2]) for line in lines
    )
    ascent, descent = font.getmetrics()
    height = (len(lines) - 1) * line_pitch(font, spacing, stroke_width) + ascent + descent + 2 * stroke_width
    return TextMetrics(
        width=width,
        height=height,
        lines=tuple(lines),
        ascent=ascent,
        descent=descent,
        baseline=ascent,
    )


@dataclass(frozen=True)
class TextLine:
    """One laid out line, with the color of each of its characters."""

    text: str
    colors: tuple[str, ...]
    width: int

    def runs(self) -> list[tuple[int, str]]:
        """Return ``(end, color)`` for each stretch of one color, from left to right."""
        runs: list[tuple[int, str]] = []
        end = 0
        for color, group in groupby(self.colors):
            end += len(list(group))
            runs.append((end, color))
        return runs


@dataclass(frozen=True)
class TextBlock:
    """Text laid out for drawing: what ``exact_layout`` measures and draws."""

    metrics: TextMetrics
    lines: tuple[TextLine, ...]
    pitch: int
    stroke_width: int
    default_color: str


def layout_text(
    value: object,
    font: ImageFont.FreeTypeFont,
    max_width: float | None = None,
    *,
    truncate: bool = False,
    max_lines: int | None = None,
    spacing: int = 5,
    stroke_width: int = 0,
    parse_colors: bool = False,
    default_color: str = "black",
) -> TextBlock:
    """Lay out a text block for ``exact_layout``. See ``measure_text()`` for the arguments."""
    # Fonts have no glyph for these, so they would draw as boxes.
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    segments = parse_colored_text(text, default_color) if parse_colors else [TextSegment(text, default_color)]
    text = "".join(segment.text for segment in segments)
    colors = [segment.color for segment in segments for _ in segment.text]

    def drawn_width(line: str) -> int:
        if not line:
            return 0
        right = font.getbbox(line, mode="1", stroke_width=stroke_width, anchor="ls")[2]
        return int(right) + stroke_width

    def fits(line: str) -> bool:
        return max_width is None or drawn_width(line) <= max_width

    # Lines are slices of the text, so every character keeps its color.
    slices, shortened = _break_into_slices(text, fits, truncate=truncate, line_limit=_line_limit(max_lines))

    lines = []
    for index, (start, end) in enumerate(slices):
        line = text[start:end]
        line_colors = colors[start:end]
        if index in shortened:
            kept = _longest_prefix(line, lambda prefix: fits(prefix + _ELLIPSIS), look_ahead=_NARROWING_REACH)
            ellipsis_color = (line_colors[:kept] or line_colors or [default_color])[-1 if kept else 0]
            line = line[:kept] + _ELLIPSIS
            line_colors = line_colors[:kept] + [ellipsis_color] * len(_ELLIPSIS)
        lines.append(TextLine(line, _drawable_colors(line, line_colors, default_color), drawn_width(line)))

    ascent, descent = font.getmetrics()
    pitch = line_pitch(font, spacing, stroke_width)
    metrics = TextMetrics(
        width=max(line.width for line in lines),
        height=(len(lines) - 1) * pitch + ascent + descent + 2 * stroke_width,
        lines=tuple(line.text for line in lines),
        ascent=ascent,
        descent=descent,
        baseline=ascent + stroke_width,
    )
    return TextBlock(metrics, tuple(lines), pitch, stroke_width, default_color)


def _line_limit(max_lines: object) -> int | None:
    """Return the line limit, or None for an empty, invalid or non-positive one.

    A template without a value must not hide text.
    """
    limit = coerce_number(max_lines, 0)
    return int(limit) if math.isfinite(limit) and limit >= 1 else None


def _drawable_colors(line: str, colors: list[str], default_color: str) -> tuple[str, ...]:
    """Return the colors to draw a line in, falling back to one color for right-to-left text.

    The font engine reorders right-to-left text, so where one of its colors starts is unknown.
    """
    visible = {color for character, color in zip(line, colors) if not character.isspace()}
    if len(visible) == 1:
        return tuple(visible) * len(line)
    if visible and any(unicodedata.bidirectional(character) in _RIGHT_TO_LEFT for character in line):
        return (default_color,) * len(line)
    return tuple(colors)


def _break_into_slices(
    text: str, fits: Callable[[str], bool], *, truncate: bool, line_limit: int | None
) -> tuple[list[tuple[int, int]], set[int]]:
    """Break text into slices, one for each line.

    Returns:
        The slices, and the indexes of those that must be cut to fit with an ellipsis.
    """
    slices: list[tuple[int, int]] = []
    shortened: set[int] = set()
    start = 0
    for explicit_line in text.split("\n"):
        end = start + len(explicit_line)
        new_slices: Iterable[tuple[int, int]] = [(start, end)]
        if not fits(explicit_line):
            if truncate:
                shortened.add(len(slices))
            else:
                new_slices = _wrap_slices(text, start, end, fits)
        for new_slice in new_slices:
            if len(slices) == line_limit:
                slices[-1] = _rest_of_explicit_line(text, slices[-1][0])
                return slices, {index for index in shortened if index < line_limit} | {line_limit - 1}
            slices.append(new_slice)
        start = end + 1
    return slices, shortened


def _rest_of_explicit_line(text: str, start: int) -> tuple[int, int]:
    """Return the slice that the last allowed line is cut from.

    Cutting the whole rest, not only the words wrapped onto the line, gives the same result at
    every width between that of the cut line and the original limit. For the same reason, the
    first line of an explicit line gets back the indentation that wrapping drops.
    """
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if text[line_start:start].isspace():
        start = line_start
    return start, len(text) if line_end == -1 else line_end


def _wrap_slices(text: str, start: int, end: int, fits: Callable[[str], bool]) -> Iterator[tuple[int, int]]:
    """Word-wrap ``text[start:end]`` into slices. A word that does not fit gets its own line."""
    line_start = line_end = start
    for word in re.compile(r"\S+").finditer(text, start, end):
        if line_end > start and fits(text[line_start : word.end()]):
            line_end = word.end()
            continue
        if line_end > start:
            yield line_start, line_end
        line_start, line_end = word.span()
    yield line_start, line_end


def _longest_prefix(text: str, fits: Callable[[str], bool], look_ahead: int = 0) -> int:
    """Return the length of the longest prefix that fits, or 0 if none does.

    Binary-searches the cut point, because measuring every prefix of a long templated
    string could take seconds on the event loop. ``look_ahead`` is how many longer prefixes to
    try after the first one that does not fit.
    """
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if fits(text[:middle]):
            low = middle
        else:
            high = middle - 1
    for length in range(min(low + look_ahead, len(text)), low, -1):
        if fits(text[:length]):
            return length
    return low


def break_text(text: str, font: ImageFont.FreeTypeFont, max_width: float | None, *, truncate: bool) -> str:
    """Wrap or truncate text the way the elements do without ``exact_layout``."""
    if max_width is None:
        return text
    return _truncate_to_width(text, font, max_width) if truncate else _wrap_to_width(text, font, max_width)


def _truncate_to_width(text: str, font: ImageFont.FreeTypeFont, max_width: float, ellipsis: str = "...") -> str:
    """Truncate *text* with an ellipsis so it fits within *max_width* pixels.

    Args:
        text: The text to fit.
        font: Font used to measure widths.
        max_width: Maximum width in pixels.
        ellipsis: String appended to indicate truncation.

    Returns:
        The original text if it already fits, otherwise the longest prefix plus the
        ellipsis that fits within ``max_width``.
    """
    if font.getlength(text) <= max_width:
        return text
    kept = _longest_prefix(text, lambda prefix: font.getlength(prefix + ellipsis) <= max_width)
    return text[:kept] + ellipsis


def _wrap_to_width(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> str:
    """Word-wrap *text* to fit *max_width*, measuring each word only once.

    Accumulates precomputed word and space widths rather than re-measuring the whole
    current line for every word (which is quadratic per line).

    Args:
        text: The text to wrap.
        font: Font used to measure widths.
        max_width: Maximum line width in pixels.

    Returns:
        The text with ``\\n`` inserted at wrap points.
    """
    words = text.split()
    if not words:
        return ""
    space_width = font.getlength(" ")
    lines: list[str] = []
    current_words: list[str] = []
    current_width = 0.0
    for word in words:
        word_width = font.getlength(word)
        if not current_words:
            current_words = [word]
            current_width = word_width
        elif current_width + space_width + word_width <= max_width:
            current_words.append(word)
            current_width += space_width + word_width
        else:
            lines.append(" ".join(current_words))
            current_words = [word]
            current_width = word_width
    if current_words:
        lines.append(" ".join(current_words))
    return "\n".join(lines)


def parse_colored_text(text: str, default_color: str = "black") -> list[TextSegment]:
    """Parse text with color markup into text segments.

    Breaks text with color markup like "[red]text[/red]" into segments
    with associated colors.

    Args:
        text: Text with color markup
        default_color: Color applied to text outside of any ``[color]`` markup
            (i.e. the element-level color).

    Returns:
        list[TextSegment]: List of text segments with colors
    """

    segments = []
    current_pos = 0
    # Valid color tokens (names + hex) are derived centrally in colors.py,
    # so new named colors need no change here.
    pattern = r"\[(" + COLOR_TOKEN_PATTERN + r")\](.*?)\[/\1\]"

    for match in re.finditer(pattern, text, re.DOTALL):
        # Add any text before the match with default color
        if match.start() > current_pos:
            segments.append(TextSegment(text=text[current_pos : match.start()], color=default_color))
        # Add the matched text with the specified color
        segments.append(TextSegment(text=match.group(2), color=match.group(1)))
        current_pos = match.end()

    # Add any remaining text with default color
    if current_pos < len(text):
        segments.append(TextSegment(text=text[current_pos:], color=default_color))

    return segments
