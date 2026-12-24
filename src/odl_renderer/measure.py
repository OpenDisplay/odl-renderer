"""Text measurement and line layout, shared with the text elements' drawing.

Layout engines built on top of the renderer need to know how much space a text
element occupies before placing it. ``measure_text()`` answers that question with the
code the ``text`` and ``multiline`` elements draw with.

With ``exact_layout`` both sides use ``layout_text()``, so the measured lines, width,
height and baselines are the drawn ones. Without it the elements keep their original
output, which ``measure_text()`` describes for uncolored text drawn with anchor ``"la"``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby

from PIL import Image, ImageDraw, ImageFont

from .colors import COLOR_TOKEN_PATTERN
from .types import TextSegment

_ELLIPSIS = "..."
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
    outside the box where the font does so, for example an accent on a capital letter.

    Pass ``exact_layout=True`` together with ``exact_layout: true`` on the element, and the
    same settings on both, to get the drawn result exactly. Compared with the default:

    - Line breaks in ``value`` are kept when ``max_width`` is set. Each explicit line is
      wrapped or truncated by itself, and one that already fits keeps its spacing.
    - A line fits when its drawn width, stroke included, is at most ``max_width``. Only
      something that cannot be broken makes ``width`` larger than ``max_width``.
    - Color markup never affects breaks, width or baselines.
    - The box includes the stroke on all four sides.

    Args:
        value: Text content (coerced to ``str``).
        font: Font used to draw the text.
        max_width: Optional maximum line width in pixels.
        truncate: Truncate to a single line instead of wrapping.
        max_lines: Optional maximum number of lines (minimum 1).
        spacing: Extra pixels between lines.
        stroke_width: Stroke width in pixels.
        parse_colors: Strip ``[color]...[/color]`` markup before measuring.
        exact_layout: Measure text drawn with the element's ``exact_layout`` option.

    Returns:
        The measured size and the final lines.
    """
    if exact_layout:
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

    def colored_prefixes(self) -> list[tuple[str, str]]:
        """Return ``(text, color)`` pairs that color the line when drawn in order at one position.

        Each pair is the line up to the end of a color, longest first, so a later pair repaints
        the start of an earlier one. Drawing the colors side by side instead would move glyphs:
        Pillow shifts a text whose first glyph reaches left of its origin (``j``, ``y``) by a
        pixel, and it loses the kerning between two colors.
        """
        prefixes: list[tuple[str, str]] = []
        end = 0
        for color, group in groupby(self.colors):
            end += len(list(group))
            prefixes.append((self.text[:end], color))
        return prefixes[::-1]


@dataclass(frozen=True)
class TextBlock:
    """Text laid out for drawing: what ``exact_layout`` measures and draws."""

    metrics: TextMetrics
    lines: tuple[TextLine, ...]
    pitch: int
    stroke_width: int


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
    text = str(value)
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
    slices: list[tuple[int, int]] = []
    shortened: set[int] = set()
    start = 0
    for explicit_line in text.split("\n"):
        end = start + len(explicit_line)
        if fits(explicit_line):
            slices.append((start, end))
        elif truncate:
            shortened.add(len(slices))
            slices.append((start, end))
        else:
            slices.extend(_wrap_slices(text, start, end, fits))
        start = end + 1

    line_limit = len(slices) if max_lines is None else max(max_lines, 1)
    if len(slices) > line_limit:
        slices = slices[:line_limit]
        shortened.add(line_limit - 1)

    lines = []
    for index, (start, end) in enumerate(slices):
        line = text[start:end]
        line_colors = colors[start:end]
        if index in shortened:
            kept = _longest_prefix(line, lambda prefix: fits(prefix + _ELLIPSIS))
            ellipsis_color = (line_colors[:kept] or line_colors or [default_color])[-1 if kept else 0]
            line = line[:kept] + _ELLIPSIS
            line_colors = line_colors[:kept] + [ellipsis_color] * len(_ELLIPSIS)
        lines.append(TextLine(line, tuple(line_colors), drawn_width(line)))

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
    return TextBlock(metrics, tuple(lines), pitch, stroke_width)


def _wrap_slices(text: str, start: int, end: int, fits: Callable[[str], bool]) -> list[tuple[int, int]]:
    """Word-wrap ``text[start:end]`` into slices. A word that does not fit gets its own line."""
    slices: list[tuple[int, int]] = []
    for word in re.compile(r"\S+").finditer(text, start, end):
        if slices and fits(text[slices[-1][0] : word.end()]):
            slices[-1] = (slices[-1][0], word.end())
        else:
            slices.append(word.span())
    return slices or [(start, start)]


def _longest_prefix(text: str, fits: Callable[[str], bool]) -> int:
    """Return the length of the longest prefix that fits, or 0 if none does.

    Binary-searches the cut point, because measuring every prefix of a long templated
    string could take seconds on the event loop.
    """
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if fits(text[:middle]):
            low = middle
        else:
            high = middle - 1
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
