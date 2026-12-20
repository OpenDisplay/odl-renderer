"""Icon sets beyond the bundled Material Design Icons.

An icon set is a font plus a ``{name: codepoint}`` index. This module turns
icon path data (for example from an Iconify JSON collection) into such a font,
so that any monochrome icon set renders through the same text path as MDI.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# Iconify's defaults when a collection or icon omits a dimension.
_DEFAULT_DIMENSIONS: dict[str, float] = {"left": 0, "top": 0, "width": 16, "height": 16}

_ELEMENT_RE = re.compile(r'\s*<([A-Za-z][\w:.-]*)((?:\s+[\w:.-]+="[^"]*")*)\s*(?:/>|>\s*</\1\s*>)\s*')
_ATTRIBUTE_RE = re.compile(r'([\w:.-]+)="([^"]*)"')
_FIRST_TAG_RE = re.compile(r"<([A-Za-z][\w:.-]*)")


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


def _path_data(body: str) -> tuple[str | None, str]:
    """Extract path data from an icon body.

    Returns:
        ``(d, "")`` when the body consists solely of supported ``<path>``
        elements, otherwise ``(None, reason)``.
    """
    elements: list[tuple[str, str]] = []
    position = 0
    while position < len(body):
        match = _ELEMENT_RE.match(body, position)
        if match is None or match.end() == position:
            elements = []
            break
        elements.append((match.group(1), match.group(2)))
        position = match.end()

    if not elements:
        tag = _FIRST_TAG_RE.search(body)
        if tag is not None and tag.group(1) != "path":
            return None, f"unsupported element <{tag.group(1)}>"
        return None, "unparseable body"

    parts: list[str] = []
    for tag_name, raw_attributes in elements:
        if tag_name != "path":
            return None, f"unsupported element <{tag_name}>"
        d = ""
        for name, value in _ATTRIBUTE_RE.findall(raw_attributes):
            if name == "d":
                d = value.strip()
            elif name == "fill":
                if value != "currentColor":
                    return None, f"unsupported fill '{value}'"
            elif name == "fill-rule":
                if value == "evenodd":
                    return None, "fill-rule evenodd"
                if value != "nonzero":
                    return None, "unsupported attribute 'fill-rule'"
            elif name != "clip-rule":
                return None, f"unsupported attribute '{name}'"
        if not d:
            return None, "missing path data"
        parts.append(d)
    return " ".join(parts), ""


def _dimensions(source: Mapping[str, Any], defaults: Mapping[str, float]) -> dict[str, float] | None:
    """Read left/top/width/height from a mapping, or None when one is not a number."""
    result: dict[str, float] = {}
    for key, default in defaults.items():
        value = source.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        result[key] = value
    return result


def parse_iconify(data: Mapping[str, Any]) -> ParsedIconSet:
    """Parse an Iconify JSON icon collection into path data.

    Pure data transformation without I/O. Only icons made solely of
    monochrome ``<path>`` elements are accepted; every other icon is listed
    in ``skipped`` with the reason.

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
