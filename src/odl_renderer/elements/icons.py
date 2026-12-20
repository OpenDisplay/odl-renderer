"""Icon element handlers.

Icons are drawn as glyphs of an icon font. The bundled Material Design Icons
font (https://pictogrammers.com/library/mdi/, updated by ``scripts/update_mdi.py``)
is always available; further sets arrive as ``icon_sets`` on the drawing context
and are selected by prefix, e.g. ``"phu:eggs"``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import ImageDraw, ImageFont

from odl_renderer.colors import BLACK
from odl_renderer.coordinates import coerce_number
from odl_renderer.iconsets import IconSet
from odl_renderer.registry import element_handler
from odl_renderer.types import DrawingContext, ElementType

_LOGGER = logging.getLogger(__name__)


def _build_mdi_index() -> dict[str, str]:
    """Load the MDI icon index from the bundled metadata file.

    The metadata is stored as a pre-flattened ``{name: codepoint}`` dict so this
    is a direct JSON load with no transformation. Called once at module import time
    so the blocking ``open()`` happens in an executor, not during an async render.
    """
    assets_dir = Path(__file__).parent.parent / "assets"
    metadata_path = assets_dir / "materialdesignicons-webfont_meta.json"

    try:
        with open(metadata_path, encoding="utf-8") as f:
            index: dict[str, str] = json.load(f)
    except Exception as err:
        raise ValueError(f"Failed to load MDI metadata: {err}") from err

    _LOGGER.debug("Loaded %d MDI icons", len(index))
    return index


# Loaded once at module import time: no blocking I/O during async renders.
MDI_PREFIX = "mdi"
MDI_ICON_SET = IconSet(
    Path(__file__).parent.parent / "assets" / "materialdesignicons-webfont.ttf",
    _build_mdi_index(),
)


def _get_mdi_index() -> Mapping[str, str]:
    """Return the pre-loaded MDI icon index."""
    return MDI_ICON_SET.index


def _get_mdi_font(size: int) -> ImageFont.FreeTypeFont:
    """Return the cached MDI font for the given size, loading it on first use."""
    return MDI_ICON_SET.get_font(size)


def _resolve_icon(ctx: DrawingContext, value: Any) -> tuple[IconSet, str]:
    """Find the icon set and character for an icon value such as ``"phu:eggs"``.

    A value without a prefix, or with the ``mdi`` prefix, names a Material
    Design Icon. Any other prefix selects a set passed as ``icon_sets``.

    Raises:
        ValueError: If the prefix names no icon set or the set lacks the icon.
    """
    prefix, separator, name = str(value).partition(":")
    if not separator:
        prefix, name = MDI_PREFIX, prefix

    if prefix == MDI_PREFIX:
        char = MDI_ICON_SET.char(name)
        if char is None:
            raise ValueError(f"Icon '{name}' not found. Search icons at https://pictogrammers.com/library/mdi/")
        return MDI_ICON_SET, char

    icon_set = (ctx.icon_sets or {}).get(prefix)
    if icon_set is None:
        available = ", ".join([MDI_PREFIX, *sorted(ctx.icon_sets or {})])
        raise ValueError(f"Unknown icon set '{prefix}'. Available: {available}")
    char = icon_set.char(name)
    if char is None:
        raise ValueError(f"Icon '{name}' not found in icon set '{prefix}'")
    return icon_set, char


@element_handler(ElementType.ICON, requires=["x", "y", "value", "size"])
def draw_icon(ctx: DrawingContext, element: dict[str, Any]) -> None:
    """Draw one icon.

    Renders an icon from the bundled MDI font, or from an icon set passed to
    ``generate_image`` as ``icon_sets`` when the value carries its prefix.

    Args:
        ctx: Drawing context
        element: Element dictionary with:
                - value: Icon name (e.g., "home", "mdi:cog", "phu:eggs")
                - x, y: Position (supports percentages)
                - size: Icon size in pixels
                - color or fill: Icon color (default: black)
                - anchor: Pillow text anchor (default: "la")
                - stroke_width: Stroke width in pixels (default: 0)
                - stroke_fill: Stroke color (default: "white")

    Example:
        {"type": "icon", "value": "home", "x": 50, "y": 50, "size": 48}
    """
    x = ctx.coords.parse_x(element["x"])
    y = ctx.coords.parse_y(element["y"])

    icon_set, char = _resolve_icon(ctx, element["value"])
    font = icon_set.get_font(ctx.coords.parse_size(element["size"], is_width=False))
    color = ctx.colors.resolve(element.get("color") or element.get("fill", "black")) or BLACK
    anchor = element.get("anchor", "la")
    stroke_width = int(coerce_number(element.get("stroke_width", 0), 0))
    stroke_fill = ctx.colors.resolve(element.get("stroke_fill", "white"))

    draw = ImageDraw.Draw(ctx.img)
    # Set on the draw object: draw.text() takes a fontmode keyword without
    # complaint and ignores it, which leaves grey anti-aliased edges.
    draw.fontmode = "1"
    draw.text(
        (x, y),
        char,
        font=font,
        fill=color,
        anchor=anchor,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )

    bbox = draw.textbbox((x, y), char, font=font, anchor=anchor)
    ctx.pos_y = int(bbox[3])


@element_handler(ElementType.ICON_SEQUENCE, requires=["x", "y", "icons", "size"])
def draw_icon_sequence(ctx: DrawingContext, element: dict[str, Any]) -> None:
    """Draw a sequence of icons.

    Renders multiple icons in a row with consistent spacing. Icons may come
    from different icon sets; an icon that cannot be resolved is skipped with
    a warning and takes no slot.

    Args:
        ctx: Drawing context
        element: Element dictionary with:
                - icons: List of icon names (e.g., ["home", "mdi:cog", "phu:eggs"])
                - x, y: Starting position
                - size: Icon size in pixels
                - spacing: Space between icons (default: size/4)
                - direction: "right", "left", "up", or "down" (default: "right")
                - color or fill: Icon color (default: black)
                - anchor: Pillow text anchor (default: "la")
                - stroke_width: Stroke width in pixels (default: 0)
                - stroke_fill: Stroke color (default: "white")

    Example:
        {"type": "icon_sequence", "icons": ["home", "cog"], "x": 10, "y": 10, "size": 32}
    """
    x_start = ctx.coords.parse_x(element["x"])
    y_start = ctx.coords.parse_y(element["y"])

    size = ctx.coords.parse_size(element["size"], is_width=False)
    spacing = int(coerce_number(element.get("spacing", size // 4), size // 4))
    color = ctx.colors.resolve(element.get("color") or element.get("fill", "black")) or BLACK
    anchor = element.get("anchor", "la")
    stroke_width = int(coerce_number(element.get("stroke_width", 0), 0))
    stroke_fill = ctx.colors.resolve(element.get("stroke_fill", "white"))
    direction = element.get("direction", "right")

    draw = ImageDraw.Draw(ctx.img)
    draw.fontmode = "1"

    current_x, current_y = x_start, y_start
    max_x, max_y = x_start, y_start

    for value in element["icons"]:
        try:
            icon_set, char = _resolve_icon(ctx, value)
        except ValueError as err:
            _LOGGER.warning("Skipping icon '%s': %s", value, err)
            continue
        # Outside the try: an invalid size or an unusable font fails the element.
        font = icon_set.get_font(size)

        draw.text(
            (current_x, current_y),
            char,
            font=font,
            fill=color,
            anchor=anchor,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )

        bbox = draw.textbbox((current_x, current_y), char, font=font, anchor=anchor)
        max_x = max(max_x, int(bbox[2]))
        max_y = max(max_y, int(bbox[3]))

        if direction == "right":
            current_x += size + spacing
        elif direction == "left":
            current_x -= size + spacing
        elif direction == "down":
            current_y += size + spacing
        elif direction == "up":
            current_y -= size + spacing

    ctx.pos_y = int(max_y)
