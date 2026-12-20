# Icon sets beyond MDI

Status: draft, awaiting approval
Date: 2026-12-19

## Intent

odl-renderer draws icons from one bundled font, Material Design Icons. Users
want other icon sets too, starting with
[custom-brand-icons](https://github.com/elax46/custom-brand-icons) (`phu:` in
Home Assistant). Pillow has no SVG support, and a full SVG renderer is a heavy
answer to a small problem: these icon sets are a viewBox plus path data per
icon, nothing more.

The renderer should draw an icon from any registered set as fast and as crisply
as it draws MDI today, and adding a further set should need no renderer change.

## Goals

- `{"type": "icon", "value": "phu:eggs", ...}` renders, with the same options
  as MDI icons (anchor, stroke, colour, size). Same for `icon_sequence`.
- Render speed for a custom set equals MDI: one cached FreeType font per size.
- Non-anti-aliased output, as for MDI since commit d69a518.
- Any icon set published in Iconify's JSON format can be converted, as long as
  its icons are plain monochrome paths.
- No new dependency for users who only want MDI.

## Non-goals

- Locating Home Assistant plugins, or deciding which sets a user wants.
- Fetching or caching anything during a render. Download and caching exist
  only in the explicit loader described below, which the caller invokes ahead
  of rendering.
- Shipping prebuilt icon fonts. That is the separate data package under
  Follow-up.
- Parsing the JavaScript files that HACS icon plugins install. Possible later;
  it would feed the same builder.
- Multi-colour icons, gradients, strokes, transforms or any SVG element other
  than `<path>`.
- Changes to the Home Assistant integration. That is a follow-up project in its
  own repository (see the last section).

## Anti-goals

- Brand logos must not enter this repository or its PyPI package, neither as
  assets nor as test fixtures. The copyright licence (MIT) would allow it, but
  the logos are third-party trademarks. Conversion happens on the user's
  machine from data the user's machine downloaded.
- No global mutable registry. Two callers in one process must not see each
  other's icon sets.

## Constraints

- Icon handlers are synchronous and run in the drawing worker thread. Nothing
  in the render path may fetch or build.
- Custom icons must sit exactly where an MDI icon of the same size would, so a
  layout does not shift when an icon is swapped. The bundled MDI font has
  unitsPerEm 512, ascent 448, descent -64, advance width 512; a 24-unit grid
  maps to the full em, flipped vertically and shifted down by 64 units.
- SVG's default fill rule is nonzero, which is also what font outlines use.
  Paths that ask for `fill-rule="evenodd"` cannot be represented faithfully.

## Approaches

1. **Convert the set to a font, render through the existing text path
   (chosen).** Paths become glyphs via fonttools; the prefix picks the font.
   Fast, crisp, keeps every icon option working. Costs a build step and
   fonttools.
2. **Rasterise paths in pure Python at render time.** No build step, but Pillow
   cannot fill shapes with holes, so the hole handling would be hand-written,
   and every render pays for curve flattening unless bitmaps are cached.
3. **A real SVG library (resvg, cairo).** Handles arbitrary SVG, but adds a
   native dependency to Home Assistant installs and always anti-aliases, which
   dithers badly on e-paper. Only justified for multi-colour icons, a non-goal.

Decided in conversation:

- Approach 1.
- The font is built at runtime on the user's machine, not shipped, because of
  the trademark point above.
- Iconify's JSON format is the first (and for now only) input format. Checked:
  the set is published there as `cbi`, MIT licensed. Measured on 2026-12-19
  against the full set: 1,891 icons plus 90 plain aliases, every one 24x24;
  1,832 icons (97%) are nothing but `<path fill="currentColor" d="...">`
  elements (16 of those have several paths). The other 59 carry a `fill-rule`
  attribute, 9 of them also `clip-rule`. No other element or attribute occurs.

## Design

A new module, `src/odl_renderer/iconsets.py`, with three pieces. Names are
proposals; the shape is what matters.

```python
from odl_renderer.iconsets import IconSet, build_icon_font, parse_iconify

parsed = parse_iconify(iconify_json)        # dict loaded by the caller
parsed.icons     # {"eggs": IconPath(left, top, width, height, d), ...}
parsed.skipped   # {"some-icon": "unsupported element <circle>", ...}

font_bytes, index = build_icon_font(parsed.icons)   # needs fonttools
# the caller may write font_bytes and index to disk and reuse them next start

brand = IconSet(font=font_bytes, index=index)       # font: bytes or path

image = await generate_image(
    296, 128, elements,
    icon_sets={"phu": brand, "cbi": brand},
)
```

**`parse_iconify(data) -> ParsedIconSet`** Pure data transformation, no I/O.
Honours the set-level and per-icon `left`, `top`, `width`, `height`. An icon is
accepted only when its body consists solely of `<path>` elements whose only
attributes are `d` and, optionally, `fill="currentColor"`; several such paths
are concatenated. `fill-rule="nonzero"` and `clip-rule` on a path are also
accepted, since neither changes the outline. Everything else is skipped with a
reason, including `fill-rule="evenodd"`: for `cbi` that is at most 59 icons
(3%), accepted for the first version. Plain aliases map to the parent icon;
aliases that rotate or flip are skipped. Skipped icons are simply absent from
the index, so they fail at render time like any unknown name; the caller is
expected to log `parsed.skipped` once at build time.

**`build_icon_font(icons) -> (bytes, dict[str, str])`** Imports fonttools
lazily and raises a clear error naming the extra if it is missing. Each icon's
viewBox is scaled to the em square with the MDI metrics listed under
Constraints. A viewBox that is not square is scaled uniformly by its larger
side and centred in the em, and the advance width stays one em, so every icon
occupies the same size-by-size box as an MDI icon and `icon_sequence` spacing
keeps working. Glyphs are assigned code points from U+F0000 upward. The index has
the same `{name: hex codepoint}` shape as the bundled MDI metadata. fonttools
is declared as an optional extra, `odl-renderer[icons]`, and added to the
development dependency group so the normal test run and CI always exercise the
builder. The minimum version is the lowest one the builder verifies; check it
against the version Home Assistant pins.

**`IconSet`** Holds the font source, the index, and its own per-size font
cache. MDI becomes a built-in `IconSet` created at import, as today. One
instance is meant to be shared across concurrent renders. The cache behaves
like today's module-level MDI cache: no lock (a race only loads the same font
twice) and no size bound.

**Rendering.** `generate_image` gains `icon_sets: Mapping[str, IconSet] | None`,
carried on `DrawingContext`. The icon handlers split the value on the first
`:`. No prefix or `mdi` selects the built-in set; passing an `mdi` key in
`icon_sets` raises `ValueError`. Unknown prefixes and unknown names follow the
existing split between the two handlers: `icon` raises `ValueError` (naming
the prefix and the registered ones), `icon_sequence` logs a warning and skips
that icon. The drawing code itself is unchanged.

**Download and cache (added 2026-12-19 after plan review).** A separate
module, `src/odl_renderer/iconify.py`, offers one coroutine so that callers do
not each rewrite the same fetch, build and cache steps:

```python
from odl_renderer.iconify import load_iconify_set

brand = await load_iconify_set("cbi", cache_dir="/config/odl_icons", session=session)
image = await generate_image(296, 128, elements, icon_sets={"phu": brand})
```

On a cache hit it reads two files from `cache_dir` and touches neither the
network nor fonttools. On a miss it downloads the set's JSON from Iconify's
public `icon-sets` repository, parses and builds in a worker thread, writes the
font and an index file atomically, and returns the `IconSet`. The prefix is
validated against Iconify's naming rule before it is used in a URL or a file
name. The existing `allow_source` URL policy applies to the download. This
softens the "pure rendering" boundary deliberately; the renderer already
fetches images over HTTP with the caller's session, and rendering itself still
never fetches. `parse_iconify`, `build_icon_font` and `IconSet` remain usable
on their own for callers that obtain icon data some other way.

## Testing

- Unit: `parse_iconify` on hand-written fixtures covering accepted bodies,
  each skip reason, aliases and per-icon dimensions.
- Unit: `build_icon_font` produces a font Pillow can load, with the expected
  metrics.
- Integration: a tiny fixture set of invented geometric shapes rendered through
  `generate_image`; pixels land where expected, output has no grey edges, and
  unknown prefix and unknown name fail as specified.
- Fidelity: MDI is also on Iconify. Building one MDI icon from its Iconify path
  and rendering it next to the bundled font's glyph should give near-identical
  pixels at 24, 48 and 96 px. This is the check that the metrics are right.
- Fixtures contain no brand logos.

## Left to the builder

- TrueType (`glyf`) versus CFF outlines. SVG curves are cubic, so CFF avoids a
  cubic-to-quadratic conversion and should build faster; the choice must not
  change the non-anti-aliased output noticeably. Decide by the fidelity test.
- Build time is unmeasured. Measure it for an 1,886-icon set and state it in
  the docstring so callers know to run the build off the event loop. If it
  exceeds roughly ten seconds on a laptop, raise it before proceeding.
- How the icon body is parsed (a strict regular expression or an XML parser).
  The data comes from the network via the caller, so an XML parser must not be
  open to entity-expansion attacks.
- Exact names, dataclass layout, and where the docs for the new parameter go.

## Follow-up, not part of this work

- **Home Assistant integration.** Call `load_iconify_set` for the sets a user
  enables, with a cache directory under the config directory, report a failed
  download clearly, and pass `icon_sets` (mapping `phu` to the `cbi` set) on
  each render.
- **Optional data package** (working name `odl-renderer-icons`), agreed on
  2026-12-19 as a later, separate project: prebuilt fonts and indexes for a
  few permissively licensed, non-brand sets, exposed as ready `IconSet`
  objects. It needs no fonttools and no download at the user's end. Brand sets
  stay out of it and keep using the loader.
