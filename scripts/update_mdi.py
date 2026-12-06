"""Update the bundled Material Design Icons font and name table from one npm release.

uv run --no-project python scripts/update_mdi.py [--version 7.4.47] [--summary changes.md]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

REGISTRY = "https://registry.npmjs.org"
ASSETS = Path(__file__).resolve().parent.parent / "src" / "odl_renderer" / "assets"
FONT_FILE = "materialdesignicons-webfont.ttf"
META_FILE = "materialdesignicons-webfont_meta.json"
VERSION_FILE = "materialdesignicons-version.json"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def _release(package: str, version: str) -> dict:
    return json.loads(_get(f"{REGISTRY}/{package}/{version}"))


def _tarball(release: dict) -> tarfile.TarFile:
    dist = release["dist"]
    data = _get(dist["tarball"])
    algorithm, _, expected = dist["integrity"].partition("-")
    if algorithm != "sha512" or base64.b64encode(hashlib.sha512(data).digest()).decode() != expected:
        sys.exit(f"{release['name']} {release['version']}: the tarball does not match its integrity hash")
    return tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")


def _member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.extractfile(f"package/{name}")
    if member is None:
        sys.exit(f"package/{name} is missing from the tarball")
    return member.read()


def build_index(meta: list[dict]) -> dict[str, str]:
    """``{name: codepoint}``: every icon's own name, then aliases only where no icon has that name."""
    index = {icon["name"]: icon["codepoint"] for icon in meta}
    for icon in meta:
        for alias in icon.get("aliases", []):
            if alias:
                index.setdefault(alias, icon["codepoint"])
    return dict(sorted(index.items()))


def summarize(old: dict[str, str], new: dict[str, str], meta: list[dict]) -> str:
    """Markdown listing the names that no longer resolve and those that now draw another icon."""
    names = {icon["codepoint"]: icon["name"] for icon in meta}
    removed = sorted(set(old) - set(new))
    moved = sorted(name for name in set(old) & set(new) if old[name] != new[name])
    added = len(set(new) - set(old))
    lines = [f"{added} names added, {len(removed)} removed, {len(moved)} now draw another icon."]
    if removed:
        lines += ["", "### Names that no longer resolve", ""]
        lines += [f"- `{name}`" for name in removed]
    if moved:
        lines += ["", "### Names that now draw another icon", "", "| Name | Before | Now |", "|---|---|---|"]
        lines += [f"| `{n}` | {old[n]} | {new[n]} (`{names.get(new[n], '?')}`) |" for n in moved]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="latest", help="MDI release, e.g. 7.4.47 (default: the latest)")
    parser.add_argument("--summary", type=Path, help="write the name changes to this Markdown file")
    args = parser.parse_args()

    font_release = _release("@mdi/font", args.version)
    version = font_release["version"]
    svg_release = _release("@mdi/svg", version)

    font = _member(_tarball(font_release), f"fonts/{FONT_FILE}")
    meta = json.loads(_member(_tarball(svg_release), "meta.json"))
    old = json.loads((ASSETS / META_FILE).read_text(encoding="utf-8"))
    index = build_index(meta)

    (ASSETS / FONT_FILE).write_bytes(font)
    (ASSETS / META_FILE).write_text(json.dumps(index, indent=0) + "\n", encoding="utf-8")
    (ASSETS / VERSION_FILE).write_text(json.dumps({"version": version}, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.write_text(summarize(old, index, meta), encoding="utf-8")
    print(f"MDI {version}: {len(meta)} icons, {len(index) - len(meta)} aliases")


if __name__ == "__main__":
    main()
