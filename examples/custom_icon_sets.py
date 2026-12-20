"""Icons from an icon set other than the bundled Material Design Icons.

Requires the optional extra: ``pip install "odl-renderer[icons]"``.

The first run downloads the Maki set (CC0) from Iconify's icon-sets repository
on GitHub and converts it to a font (a few seconds). Later runs read
the cached font and need neither the network nor fonttools.
"""

import asyncio
from pathlib import Path

from odl_renderer import IconSetLoadError, generate_image, load_iconify_set

CACHE_DIR = Path.home() / ".cache" / "odl-renderer" / "icon_sets"


async def main():
    """Generate an image mixing a downloaded icon set with MDI."""

    # Load each icon set once and reuse the object for every render: loaded
    # fonts are cached on it. "maki" is the set's prefix on Iconify.
    try:
        maki = await load_iconify_set("maki", cache_dir=CACHE_DIR)
    except IconSetLoadError as err:
        print(f"Could not load the icon set: {err}")
        return

    image = await generate_image(
        width=296,
        height=128,
        elements=[
            # "maki:" is the prefix chosen below in icon_sets.
            {"type": "icon", "value": "maki:lighthouse", "x": 50, "y": 50, "size": 48, "anchor": "mm"},
            {"type": "icon", "value": "maki:bicycle", "x": 148, "y": 50, "size": 48, "color": "red", "anchor": "mm"},
            # The bundled MDI icons stay available, with or without "mdi:".
            {"type": "icon", "value": "mdi:home", "x": 246, "y": 50, "size": 48, "anchor": "mm"},
            # A sequence can mix sets. Unknown icons are skipped with a warning.
            {
                "type": "icon_sequence",
                "icons": ["maki:cafe", "maki:restaurant", "mdi:weather-sunny", "maki:ferry"],
                "x": 100,
                "y": 104,
                "size": 24,
                "spacing": 12,
                "anchor": "mm",
            },
        ],
        background="white",
        # The key is the prefix used in element values; it is free to choose.
        icon_sets={"maki": maki},
    )

    image.save("custom_icon_sets_example.png")
    print("Icons saved to custom_icon_sets_example.png")


if __name__ == "__main__":
    asyncio.run(main())
