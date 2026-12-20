"""Drawcustom - Pure image rendering from drawing instructions."""

from .colors import (
    BLACK,
    BLUE,
    DARK_GRAY,
    GREEN,
    HALF_BLACK,
    HALF_RED,
    HALF_YELLOW,
    LIGHT_GRAY,
    RED,
    WHITE,
    YELLOW,
    ColorResolver,
)
from .coordinates import CoordinateParser
from .core import generate_image, should_show_element
from .fonts import FontManager
from .iconify import IconSetLoadError, load_iconify_set
from .iconsets import IconPath, IconSet, ParsedIconSet, build_icon_font, parse_iconify
from .measure import TextMetrics, line_pitch, measure_text
from .types import DrawingContext, ElementType, SourceGuard, SourceKind, SourceNotAllowedError, TextSegment
from .warmup import warmup

__version__ = "0.5.19"

__all__ = [
    "warmup",
    "generate_image",
    "should_show_element",
    "ElementType",
    "DrawingContext",
    "TextSegment",
    "SourceGuard",
    "SourceKind",
    "SourceNotAllowedError",
    "ColorResolver",
    "CoordinateParser",
    "FontManager",
    "IconPath",
    "IconSet",
    "IconSetLoadError",
    "load_iconify_set",
    "ParsedIconSet",
    "build_icon_font",
    "parse_iconify",
    "TextMetrics",
    "line_pitch",
    "measure_text",
    "WHITE",
    "BLACK",
    "RED",
    "YELLOW",
    "HALF_BLACK",
    "HALF_RED",
    "HALF_YELLOW",
    "DARK_GRAY",
    "LIGHT_GRAY",
    "BLUE",
    "GREEN",
]
