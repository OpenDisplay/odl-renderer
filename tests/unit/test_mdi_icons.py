"""The bundled MDI font and name table."""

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


# Each of these is also another icon's alias (help: lifebuoy, cart: go-kart, water: waves).
OWN_CODEPOINTS = {
    "help": "F02D6",
    "cart": "F0110",
    "water": "F058C",
    "fire": "F0238",
    "printer": "F042A",
    "cellphone": "F011C",
    "battery": "F0079",
    "diamond": "F0B8A",
    "arrow-left": "F004D",
    "lifebuoy": "F087E",
    "waves": "F078D",
}


@pytest.mark.parametrize(("name", "codepoint"), OWN_CODEPOINTS.items())
def test_an_icon_name_draws_its_own_icon_not_the_one_it_is_an_alias_of(name: str, codepoint: str) -> None:
    assert _get_mdi_index()[name] == codepoint


def test_every_name_has_a_glyph_in_the_bundled_font() -> None:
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


def test_the_summary_lists_removed_and_moved_names() -> None:
    old = {"abc": "F0002", "help": "F087E", "invoice-add": "F1A68", "home": "F02DC"}
    new = {"abc": "F0001", "alphabetical": "F0001", "help": "F02D6", "home": "F02DC"}

    meta = [
        {"name": "alphabetical", "codepoint": "F0001", "aliases": ["abc"]},
        {"name": "help", "codepoint": "F02D6", "aliases": []},
        {"name": "home", "codepoint": "F02DC", "aliases": []},
    ]

    summary = _update_mdi().summarize(old, new, meta)

    assert summary.startswith("1 names added, 1 removed, 2 now draw another icon.")
    assert "- `invoice-add`" in summary
    assert "| `abc` | F0002 | F0001 (`alphabetical`) |" in summary
    assert "| `help` | F087E | F02D6 (`help`) |" in summary
    assert "`home`" not in summary
