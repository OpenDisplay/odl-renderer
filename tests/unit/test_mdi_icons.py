"""The bundled MDI font and name table: one release, real names before aliases."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import ImageFont

from odl_renderer.elements.icons import _get_mdi_index

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "src" / "odl_renderer" / "assets"


def _update_mdi():
    spec = importlib.util.spec_from_file_location("update_mdi", ROOT / "scripts" / "update_mdi.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Names that are also another icon's alias in MDI 7.4.47; each must draw its own icon (#45 in
# OpenDisplay/Home_Assistant_Integration: help drew a lifebuoy, cart a go-kart, water waves).
OWN_CODEPOINTS = {
    "help": "F02D6",  # alias of lifebuoy, handshake
    "cart": "F0110",  # alias of go-kart
    "water": "F058C",  # alias of waves, wave, liquid-spot
    "fire": "F0238",  # alias of smoke
    "printer": "F042A",  # alias of tray and its variants
    "cellphone": "F011C",  # alias of devices
    "battery": "F0079",  # alias of fuel-cell
    "diamond": "F0B8A",  # alias of rhombus
    "arrow-left": "F004D",
    "lifebuoy": "F087E",
    "waves": "F078D",
}


@pytest.mark.parametrize(("name", "codepoint"), OWN_CODEPOINTS.items())
def test_an_icon_name_draws_its_own_icon_not_the_one_it_is_an_alias_of(name: str, codepoint: str) -> None:
    assert _get_mdi_index()[name] == codepoint


def test_every_name_has_a_glyph_in_the_bundled_font() -> None:
    # The font and the names come from one release (scripts/update_mdi.py). A table newer than the
    # font leaves names that draw nothing: the table from 7.3.96 had 38 with the 7.2.96 font.
    font = ImageFont.truetype(str(ASSETS / "materialdesignicons-webfont.ttf"), 16)
    empty = [name for name, cp in _get_mdi_index().items() if font.getmask(chr(int(cp, 16))).getbbox() is None]
    assert not empty, f"{len(empty)} icon names have no glyph in the font, e.g. {empty[:5]}"


def test_the_release_is_recorded() -> None:
    record = json.loads((ASSETS / "materialdesignicons-version.json").read_text(encoding="utf-8"))
    assert record["version"].count(".") == 2


def test_an_alias_never_replaces_an_icon_name_whatever_the_order() -> None:
    meta = [
        {"name": "lifebuoy", "codepoint": "F087E", "aliases": ["help", "life-preserver"]},
        {"name": "help", "codepoint": "F02D6", "aliases": ["question-mark"]},
        {"name": "handshake", "codepoint": "F0602", "aliases": ["help", ""]},
    ]

    index = _update_mdi().build_index(meta)

    assert index == {
        "handshake": "F0602",
        "help": "F02D6",
        "life-preserver": "F087E",
        "lifebuoy": "F087E",
        "question-mark": "F02D6",
    }
