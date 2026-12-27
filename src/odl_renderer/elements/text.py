from __future__ import annotations

import logging
from bisect import bisect_left
from typing import Any, List, Tuple

from PIL import ImageDraw, ImageFont

from odl_renderer.coordinates import coerce_bool, coerce_number
from odl_renderer.measure import (
    TextBlock,
    TextLine,
    break_text,
    layout_text,
    line_pitch,
    parse_colored_text,
)
from odl_renderer.measure import _truncate_to_width as _truncate_to_width  # imported from here by existing callers
from odl_renderer.measure import _wrap_to_width as _wrap_to_width
from odl_renderer.registry import element_handler
from odl_renderer.types import DrawingContext, ElementType, TextSegment

_LOGGER = logging.getLogger(__name__)

# Characters that coloring one ``exact_layout`` element may repaint, so that a templated value
# with very many colors delays the caller by a second or two per element, rather than by
# minutes. Lines beyond it get a single color.
_MAX_REPAINTED_CHARACTERS = 100_000


@element_handler(ElementType.TEXT, requires=["x", "value"])
def draw_text(ctx: DrawingContext, element: dict[str, Any]) -> None:
    """Draw (colored) text with optional wrapping or ellipsis.

    Renders text with support for multiple formatting options:

    - Color markup with [color]text[/color] syntax
    - Text wrapping based on max_width
    - Text truncation with ellipsis
    - Multiple anchoring options
    - Font selection and sizing
    - ``exact_layout``, which draws exactly what ``measure_text(exact_layout=True)`` reports

    Args:
        ctx: Drawing context
        element: Element dictionary with text properties
    """
    draw = ImageDraw.Draw(ctx.img)
    draw.fontmode = "1"

    x = ctx.coords.parse_x(element["x"])
    if "y" not in element:
        y = ctx.pos_y + int(coerce_number(element.get("y_padding", 10), 10))
    else:
        y = ctx.coords.parse_y(element["y"])
    # Get text properties
    size = ctx.coords.parse_size(element.get("size", 20), is_width=False)
    font_name = element.get("font", "ppb.ttf")
    font = ctx.fonts.get_font(font_name, size)

    # Get alignment and default color
    align = element.get("align", "left")
    default_color = ctx.colors.resolve(element.get("color", "black"))
    anchor = element.get("anchor")
    spacing = element.get("spacing", 5)
    stroke_width = int(coerce_number(element.get("stroke_width", 0), 0))
    stroke_fill = ctx.colors.resolve(element.get("stroke_fill", "white"))

    # Process text content
    text = str(element["value"])
    max_width = element.get("max_width")
    if max_width is not None:
        max_width = ctx.coords.parse_size(max_width, is_width=True)

    if coerce_bool(element.get("exact_layout", False)):
        block = layout_text(
            text,
            font,
            max_width,
            truncate=bool(element.get("truncate", False)),
            max_lines=element.get("max_lines"),
            spacing=int(coerce_number(spacing, 5)),
            stroke_width=stroke_width,
            parse_colors=bool(element.get("parse_colors", False)),
            default_color=element.get("color", "black"),
        )
        height = block.metrics.height
        ctx.pos_y = _draw_block(ctx, draw, block, font, (x, y), anchor or "la", align, height, stroke_fill)
        return

    # Handle text wrapping if max_width is specified
    final_text = break_text(text, font, max_width, truncate=element.get("truncate", False))

    # Set appropriate anchor based on line count
    if not anchor:
        anchor = "la" if "\n" in final_text else "lt"

    # Draw the text
    if element.get("parse_colors", False):
        segments = parse_colored_text(final_text, element.get("color", "black"))

        # Check if text contains newlines
        has_newlines = "\n" in final_text

        if has_newlines:
            # Split text into lines
            seg_lines = split_segments_by_newlines(segments)

            # Calculate vertical positions
            line_y_positions, total_height = calculate_multiline_positions(seg_lines, font, spacing)

            # Apply vertical anchor offset to the entire block
            adjusted_y = calculate_anchor_offset_y(y, total_height, anchor)

            # Draw each line
            for line_segments, line_y_offset in zip(seg_lines, line_y_positions):
                # Calculate horizontal positions for this line
                line_segments, line_width = calculate_segment_positions(line_segments, font, x, align, anchor)

                # Calculate absolute y position for this line
                line_y = adjusted_y + line_y_offset

                # Draw each segment in the line
                for segment in line_segments:
                    color = ctx.colors.resolve(segment.color)
                    draw.text(
                        (segment.start_x, line_y),
                        segment.text,
                        fill=color,
                        font=font,
                        anchor="lt",
                        spacing=spacing,
                        stroke_width=stroke_width,
                        stroke_fill=stroke_fill,
                    )
            ctx.pos_y = adjusted_y + total_height
        else:
            # Apply the vertical anchor component (e.g. 'mm', 'mb') to the single
            # line too — Pillow honours it on the non-parse path, so parse_colors
            # must not silently drop it.
            line_height = _line_height(font)
            adjusted_y = calculate_anchor_offset_y(y, line_height, anchor)
            segments, total_width = calculate_segment_positions(segments, font, x, align, anchor)

            for segment in segments:
                color = ctx.colors.resolve(segment.color)
                draw.text(
                    (segment.start_x, adjusted_y),
                    segment.text,
                    fill=color,
                    font=font,
                    anchor="lt",
                    spacing=spacing,
                    stroke_width=stroke_width,
                    stroke_fill=stroke_fill,
                )
            ctx.pos_y = adjusted_y + line_height
    else:
        bbox = draw.textbbox((x, y), final_text, font=font, anchor=anchor, spacing=spacing, align=align)
        draw.text(
            (x, y),
            final_text,
            fill=default_color,
            font=font,
            anchor=anchor,
            align=align,
            spacing=spacing,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        ctx.pos_y = int(bbox[3])


@element_handler(ElementType.MULTILINE, requires=["x", "value", "delimiter", "offset_y"])
def draw_multiline(ctx: DrawingContext, element: dict[str, Any]) -> None:
    """Draw multiline text with delimiter.

    Renders multiple lines of text separated by a delimiter character.
    Supports similar formatting options as the _draw_text method.

    Args:
        ctx: Drawing context
        element: Element dictionary with multiline text properties
    """
    draw = ImageDraw.Draw(ctx.img)
    draw.fontmode = "1"

    # Get text properties
    size = ctx.coords.parse_size(element.get("size", 20), is_width=False)
    font_name = element.get("font", "ppb.ttf")
    font = ctx.fonts.get_font(font_name, size)
    color = ctx.colors.resolve(element.get("color", "black"))
    align = element.get("align", "left")
    anchor = element.get("anchor", "lm")
    stroke_width = int(coerce_number(element.get("stroke_width", 0), 0))
    stroke_fill = ctx.colors.resolve(element.get("stroke_fill", "white"))
    offset_y = int(coerce_number(element["offset_y"]))

    x = ctx.coords.parse_x(element["x"])
    # Support both 'y' (standard) and 'start_y' (legacy) for backward compatibility
    if "y" in element:
        current_y = ctx.coords.parse_y(element["y"])
    elif "start_y" in element:
        current_y = ctx.coords.parse_y(element["start_y"])
    else:
        current_y = ctx.pos_y + int(coerce_number(element.get("y_padding", 10), 10))

    # Split text using delimiter. str()-coerce the value because HA templates may
    # render a non-string (e.g. a number) here.
    value = str(element["value"])
    if coerce_bool(element.get("exact_layout", False)):
        # Only the delimiter breaks lines here, so line endings of every kind are dropped.
        exact_lines = value.replace("\r\n", "").replace("\n", "").split(element["delimiter"])
        anchor = anchor or "lm"
        block = layout_text(
            "\n".join(line.replace("\r", "") for line in exact_lines),
            font,
            spacing=offset_y - line_pitch(font, 0, stroke_width),
            stroke_width=stroke_width,
            parse_colors=bool(element.get("parse_colors", False)),
            default_color=element.get("color", "black"),
        )
        # Every line hangs on ``x`` by itself and ``y`` belongs to the first line, as in legacy
        # plain drawing, so ``align`` has no effect.
        first_height = block.metrics.height - (len(block.lines) - 1) * offset_y
        ctx.pos_y = _draw_block(
            ctx,
            draw,
            block,
            font,
            (x, current_y),
            anchor,
            "left",
            first_height,
            stroke_fill,
            anchor_lines=True,
        )
        return

    lines = value.replace("\n", "").split(element["delimiter"])
    max_y = current_y
    for line in lines:
        if element.get("parse_colors", False):
            segments = parse_colored_text(str(line), element.get("color", "black"))
            segments, total_width = calculate_segment_positions(segments, font, x, align, anchor)

            for segment in segments:
                color = ctx.colors.resolve(segment.color)
                draw.text(
                    (segment.start_x, current_y),
                    segment.text,
                    fill=color,
                    font=font,
                    anchor="lt",
                    stroke_width=stroke_width,
                    stroke_fill=stroke_fill,
                )
        else:
            draw.text(
                (x, current_y),
                str(line),
                fill=color,
                font=font,
                anchor=anchor,
                stroke_width=stroke_width,
                stroke_fill=stroke_fill,
            )
        current_y += offset_y
        max_y = current_y

    ctx.pos_y = max_y


def _draw_block(
    ctx: DrawingContext,
    draw: ImageDraw.ImageDraw,
    block: TextBlock,
    font: ImageFont.FreeTypeFont,
    position: tuple[int, int],
    anchor: str,
    align: str,
    anchor_height: int,
    stroke_fill: Any,
    *,
    anchor_lines: bool = False,
) -> int:
    """Draw a block laid out by ``layout_text()`` and return the y just below it.

    The anchor refers to the measured box, never to the ink, so changing text (such as the
    digits of a clock) keeps its baseline.

    Args:
        ctx: Drawing context, used to resolve colors.
        draw: Draw object to draw on.
        block: The laid out text.
        font: Font the block was laid out with.
        position: The anchor point.
        anchor: Two letters as in Pillow: ``l``/``m``/``r``, then ``a``/``t`` (top), ``m``
            (middle), ``s`` (first baseline) or ``b``/``d`` (bottom).
        align: ``left``, ``center`` or ``right``: places narrower lines inside the block.
        anchor_height: Height that a middle or bottom anchor refers to.
        stroke_fill: Resolved color of the stroke.
        anchor_lines: Anchor each line independently on x for ``multiline``.
    """
    metrics = block.metrics
    if len(anchor) != 2 or anchor[0] not in "lmr" or anchor[1] not in "atmsbd":
        raise ValueError(f"Unsupported text anchor {anchor!r}")
    if align not in ("left", "center", "right"):
        _LOGGER.warning("Unknown alignment '%s', defaulting to left", align)

    top = position[1]
    match anchor[1]:
        case "m":
            top -= anchor_height // 2
        case "s":
            top -= metrics.baseline
        case "b" | "d":
            top -= anchor_height

    budget = _MAX_REPAINTED_CHARACTERS
    lines_without_colors = 0
    for index, line in enumerate(block.lines):
        # Round once when centering each line independently of its neighbors.
        width = line.width if anchor_lines else metrics.width
        left = position[0] - {"l": 0, "m": width // 2, "r": width}[anchor[0]]
        spare = width - line.width
        line_x = left + block.stroke_width + {"center": spare // 2, "right": spare}.get(align, 0)
        baseline = top + metrics.baseline + index * block.pitch
        if _is_outside_canvas(line, font, (line_x, baseline), block.stroke_width, ctx.img.size):
            continue
        if block.stroke_width:
            # Stroke the whole line first, so it cannot cover glyphs of another color.
            draw.text(
                (line_x, baseline),
                line.text,
                fill=stroke_fill,
                font=font,
                anchor="ls",
                stroke_width=block.stroke_width,
                stroke_fill=stroke_fill,
            )
        runs = _visible_runs(line, font, line_x, ctx.img.width)
        cost = sum(end for end, _ in runs)
        if len(runs) > 1 and cost > budget:
            runs = [(len(line.text), block.default_color)]
            lines_without_colors += 1
        elif len(runs) > 1:
            budget -= cost
        # Longest first, each repainting the start of the one before. Drawing the colors side by
        # side instead would move glyphs: Pillow shifts a text whose first glyph reaches left of
        # its origin (``j``, ``y``), and the kerning between two colors would be lost.
        for end, color in reversed(runs):
            draw.text((line_x, baseline), line.text[:end], fill=ctx.colors.resolve(color), font=font, anchor="ls")
    if lines_without_colors:
        _LOGGER.warning(
            "Text has too many color changes; drew %d of its %d lines in one color",
            lines_without_colors,
            len(block.lines),
        )
    return top + metrics.height


def _is_outside_canvas(
    line: TextLine,
    font: ImageFont.FreeTypeFont,
    origin: tuple[int, int],
    stroke_width: int,
    canvas_size: tuple[int, int],
) -> bool:
    """Return whether no ink of a line drawn at ``origin``, stroke included, is on the canvas."""
    x, baseline = origin
    ascent, descent = font.getmetrics()
    # Pillow can place ink a little off the box it reports, see the note on ``j`` in _draw_block().
    slack = ascent + descent
    near_above = baseline + descent + stroke_width + slack >= 0
    near_below = baseline - ascent - stroke_width - slack <= canvas_size[1]
    near_left = x + line.width + slack >= 0
    near_right = x - stroke_width - slack <= canvas_size[0]
    if near_above and near_below and near_left and near_right:
        return False
    # Stacked accents can reach far outside the font's own height, so ask for the real box.
    left, top, right, bottom = font.getbbox(line.text, mode="1", stroke_width=stroke_width, anchor="ls")
    return bool(
        x + right + slack < 0
        or x + left - slack > canvas_size[0]
        or baseline + bottom + slack < 0
        or baseline + top - slack > canvas_size[1]
    )


def _visible_runs(line: TextLine, font: ImageFont.FreeTypeFont, x: int, canvas_width: int) -> list[tuple[int, str]]:
    """Return the color runs of a line drawn at ``x``, without those right of the canvas."""
    runs = line.runs()
    # A glyph can reach left of its own origin, but not by more than its height.
    edge = canvas_width + sum(font.getmetrics())

    def is_visible(run: int) -> bool:
        return x + font.getlength(line.text[: runs[run - 1][0]], mode="1") < edge

    visible = bisect_left(range(1, len(runs)), True, key=lambda run: not is_visible(run))
    return runs[: visible + 1]


def _line_height(font: ImageFont.FreeTypeFont) -> int:
    """Return a line height in pixels using ascender/descender-bearing sample chars."""
    bbox = font.getbbox("Ay")
    return int(bbox[3] - bbox[1])


def get_wrapped_text(text: str, font: ImageFont.ImageFont, line_length: int) -> str:
    """Wrap text to fit within a given width.

    Breaks text into multiple lines to fit within the specified width.

    Args:
        text: Text to wrap
        font: Font to measure text width with
        line_length: Maximum line length in pixels

    Returns:
        str: Text with newlines inserted for wrapping
    """
    lines = [""]
    for word in text.split():
        line = f"{lines[-1]} {word}".strip()
        if font.getlength(line) <= line_length:
            lines[-1] = line
        else:
            lines.append(word)
    return "\n".join(lines)


def calculate_segment_positions(
    segments: List[TextSegment],
    font: ImageFont.FreeTypeFont,
    start_x: int,
    alignment: str = "left",
    anchor: str | None = None,
) -> Tuple[List[TextSegment], float]:
    """Calculate x positions for each text segment based on alignment.

    Determines the starting x position for each text segment based on
    the overall alignment and font metrics.

    Args:
        segments: List of text segments
        font: Font to measure text width with
        start_x: Base starting x position
        alignment: Text alignment (left, center, right)
        anchor: Anchor point for text

    Returns:
        tuple: (modified segments with positions, total width)
    """

    total_width = sum(font.getlength(segment.text) for segment in segments)

    current_x: float = start_x
    match alignment.lower():
        case "left":
            pass  # start_x is already correct
        case "center":
            current_x -= total_width / 2
        case "right":
            current_x -= total_width
        case _:
            # Default to left alignment for unknown values
            _LOGGER.warning("Unknown alignment '%s', defaulting to left", alignment)
    # Apply anchor-based horizontal offset
    if anchor:
        anchor_horizontal = anchor[0]  # First char: l/m/r
        if anchor_horizontal == "m":  # Middle
            current_x -= total_width / 2
        elif anchor_horizontal == "r":  # Right
            current_x -= total_width
        # else: left anchor, no adjustment needed

    for segment in segments:
        segment.start_x = int(current_x)
        current_x += font.getlength(segment.text)

    return segments, total_width


def split_segments_by_newlines(segments: List[TextSegment]) -> List[List[TextSegment]]:
    """
    Split text segments by newline characters into separate lines.

    Args:
        segments: List of text segments (may contain \\n characters)

    Returns:
        List of lines, where each line is a list of TextSegment objects.
    """
    lines: list[list[TextSegment]] = [[]]

    for segment in segments:
        if "\n" not in segment.text:
            # No newlines, add to current line
            lines[-1].append(segment)
        else:
            # Split segments by newlines
            parts = segment.text.split("\n")
            for i, part in enumerate(parts):
                if part:
                    lines[-1].append(TextSegment(text=part, color=segment.color))
                if i < len(parts) - 1:
                    lines.append([])

    # Remove empty lines
    return [line for line in lines if line]


def calculate_multiline_positions(
    lines: List[List[TextSegment]], font: ImageFont.FreeTypeFont, spacing: int
) -> Tuple[List[int], int]:
    """
    Calculate y positions for each line and total height.

    Args:
        lines: List of lines, where each line is a list of TextSegment objects.
        font: Font to measure text height with
        spacing: Spacing between lines in pixels

    Returns:
        tuple: (list of y positions for each line, total block height)
    """
    # Get line height from font metrics
    bbox = font.getbbox("Ay")  # Use chars with ascenders/descenders
    line_height = int(bbox[3] - bbox[1])

    # Calculate y positions
    line_positions = []
    current_y = 0

    for i in range(len(lines)):
        line_positions.append(current_y)
        current_y += line_height + spacing

    # Total height is position of last line + line height
    total_height = line_positions[-1] + line_height if line_positions else 0

    return line_positions, total_height


def calculate_anchor_offset_y(base_y: int, total_height: int, anchor: str | None) -> int:
    """
    Calculate y offset based on the vertical anchor component.

    Args:
        base_y: Base y coordinate from element
        total_height: Total height of text block
        anchor: Anchor string (e.g. 'mm', 'lt', 'rb')
    """
    if not anchor or len(anchor) < 2:
        return base_y

    anchor_vertical = anchor[1]
    if anchor_vertical == "m":
        return base_y - total_height // 2
    elif anchor_vertical == "b":
        return base_y - total_height
    return base_y
