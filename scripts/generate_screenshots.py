"""Generate README screenshots for each element type.

Reads element examples directly from README.md and renders each one
to docs/screenshots/<element_name>.png at 296x128 pixels.
"""

from __future__ import annotations

import ast
import asyncio
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import aiohttp
from PIL import ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from odl_renderer import IconSet, generate_image, load_iconify_set

OUTPUT_DIR = Path(__file__).parent.parent / "docs" / "screenshots"
README_PATH = Path(__file__).parent.parent / "README.md"
CANVAS_WIDTH = 296
CANVAS_HEIGHT = 128

ELEMENT_HEADING_RE = re.compile(r"^### `([a-z_]+)`$")
# A yaml block, optionally named by a `<!-- screenshot: name -->` comment on the line before.
# The first block of a section without a name is the example of the element itself.
CODE_BLOCK_RE = re.compile(r"(?:<!-- screenshot: ([a-z_]+) -->\n)?```yaml\n(.*?)```", re.DOTALL)
# Icon sets named by an example (e.g. "maki:cafe") are downloaded here on first use.
ICON_SET_CACHE_DIR = Path.home() / ".cache" / "odl-renderer" / "icon_sets"
DLIMG_REAL_URL = "https://picsum.photos/seed/odl/200/150"


class MockDataProvider:
    """Minimal DataProvider for plot screenshots — returns a seeded random walk."""

    async def get_history(
        self,
        entity_ids: list[str],
        start: datetime,
        end: datetime,
    ) -> dict[str, list[dict[str, str]]]:
        result = {}
        for index, entity_id in enumerate(entity_ids):
            # Each entity gets its own walk (a single series keeps the original one).
            # With several, the first falls and the others rise, so they cross.
            rng = random.Random(42 + index)
            records = []
            current = start
            value = 20.0 if index == 0 else 8.0
            drift = 0.7 if index else 0.0
            if index == 0 and len(entity_ids) > 1:
                value, drift = 26.0, -0.6
            while current <= end:
                records.append(
                    {
                        "state": str(round(value, 1)),
                        "last_changed": current.isoformat(),
                    }
                )
                value += (rng.random() - 0.5) * 2 + drift
                current += timedelta(hours=1)
            result[entity_id] = records
        return result


def parse_element_examples(readme: str) -> dict[str, Any]:
    """Extract element config dicts keyed by element name."""
    examples = {}
    for section in re.split(r"\n(?=### `[a-z_]+`)", readme):
        first_line = section.split("\n")[0].strip()
        heading_match = ELEMENT_HEADING_RE.match(first_line)
        if not heading_match:
            continue
        element_name = heading_match.group(1)
        for index, block_match in enumerate(CODE_BLOCK_RE.finditer(section)):
            name = block_match.group(1) or (element_name if index == 0 else None)
            if name is None:
                continue
            try:
                examples[name] = ast.literal_eval(block_match.group(2).strip())
            except (ValueError, SyntaxError) as e:
                print(f"  WARN could not parse {name}: {e}")
    return examples


async def load_icon_sets(elements: list[Any], session: aiohttp.ClientSession) -> dict[str, IconSet]:
    """Load every non-MDI icon set the elements name, keyed by its Iconify prefix."""
    values: list[Any] = []
    for element in elements:
        values.append(element.get("value") if element.get("type") == "icon" else None)
        values.extend(element.get("icons", []) if element.get("type") == "icon_sequence" else [])
    prefixes = {value.partition(":")[0] for value in values if isinstance(value, str) and ":" in value}
    return {
        prefix: await load_iconify_set(prefix, ICON_SET_CACHE_DIR, session) for prefix in sorted(prefixes - {"mdi"})
    }


async def render_element(name: str, config: Any, session: aiohttp.ClientSession) -> None:
    """Render a single element config to a PNG file."""

    # An example may be a single element dict or a list of elements (used by the
    # annotated rotation/mirror demos, where helper elements illustrate the pivot).
    elements = config if isinstance(config, list) else [config]
    image = await generate_image(
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        elements=elements,
        background="white",
        session=session,
        data_provider=MockDataProvider(),
        icon_sets=await load_icon_sets(elements, session),
    )
    image = ImageOps.expand(image, border=1, fill="black")
    image.save(OUTPUT_DIR / f"{name}.png")
    print(f"  OK  {name}.png")


async def main() -> int:
    """Parse README examples and render each element to a PNG."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    readme = README_PATH.read_text()
    examples = parse_element_examples(readme)
    only = set(sys.argv[1:])
    if only:
        examples = {name: config for name, config in examples.items() if name in only}
    print(f"Found {len(examples)} element examples")

    failed = []
    async with aiohttp.ClientSession() as session:
        for name, config in examples.items():
            try:
                await render_element(name, config, session)
            except Exception as e:
                print(f"  FAIL {name}: {e}")
                failed.append(name)

    if failed:
        print(f"\nFailed: {', '.join(failed)}")
        return 1
    print(f"\nAll {len(examples)} screenshots saved to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
