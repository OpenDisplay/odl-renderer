import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from odl_renderer import IconSetLoadError, SourceNotAllowedError, generate_image, load_iconify_set

SHAPES = {
    "prefix": "shapes",
    "lastModified": 1700000000,
    "width": 24,
    "height": 24,
    "icons": {
        "square": {"body": '<path fill="currentColor" d="M2 2h20v20H2z"/>'},
        "ring": {"body": '<path fill="currentColor" fill-rule="evenodd" d="M2 2h20v20H2zM6 6h12v12H6z"/>'},
    },
    "aliases": {"box": {"parent": "square"}},
}


@pytest.fixture
async def server():
    hits = {"count": 0}

    async def shapes(request):
        hits["count"] += 1
        return web.json_response(SHAPES)

    async def not_json(request):
        return web.Response(text="<html>oops</html>")

    async def empty_set(request):
        return web.json_response({"prefix": "none", "icons": {"c": {"body": '<circle r="1"/>'}}})

    async def huge(request):
        return web.Response(body=b" " * 2048)

    async def deeply_nested(request):
        return web.Response(text="[" * 200_000)

    async def grown(request):
        icons = {"aaa": {"body": '<path fill="currentColor" d="M11 11h2v2h-2z"/>'}, **SHAPES["icons"]}
        return web.json_response({**SHAPES, "icons": icons})

    app = web.Application()
    app.router.add_get("/nested.json", deeply_nested)
    app.router.add_get("/grown.json", grown)
    app.router.add_get("/shapes.json", shapes)
    app.router.add_get("/not-json.json", not_json)
    app.router.add_get("/empty.json", empty_set)
    app.router.add_get("/huge.json", huge)
    srv = TestServer(app)
    await srv.start_server()
    srv.hits = hits
    yield srv
    await srv.close()


def _url(server, name="shapes"):
    return str(server.make_url(f"/{name}.json"))


async def test_downloads_builds_and_renders(server, tmp_path):
    icons = await load_iconify_set("shapes", tmp_path, url=_url(server))
    image = await generate_image(
        60, 60, [{"type": "icon", "value": "s:box", "x": 6, "y": 6, "size": 48}], icon_sets={"s": icons}
    )
    assert image.convert("L").getextrema()[0] == 0
    assert icons.char("square") is not None and icons.char("ring") is None


async def test_cache_files_are_written(server, tmp_path):
    await load_iconify_set("shapes", tmp_path / "nested" / "dir", url=_url(server))
    meta = json.loads((tmp_path / "nested" / "dir" / "shapes.json").read_text())
    assert meta["version"] == 1 and meta["prefix"] == "shapes" and meta["last_modified"] == 1700000000
    assert set(meta["icons"]) == {"square", "box"}
    assert meta["skipped"] == {"ring": "fill-rule evenodd"}
    assert [p.name for p in (tmp_path / "nested" / "dir").iterdir() if p.suffix != ".json"] == ["shapes.ttf"]


async def test_second_load_uses_cache_without_network(server, tmp_path):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    icons = await load_iconify_set("shapes", tmp_path, url="http://127.0.0.1:9/unreachable.json")
    assert icons.char("square") is not None
    assert server.hits["count"] == 1


async def test_cache_hit_does_not_need_fonttools(server, tmp_path, monkeypatch):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    import sys

    for module in [m for m in sys.modules if m == "fontTools" or m.startswith("fontTools.")]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, "fontTools", None)
    assert (await load_iconify_set("shapes", tmp_path, url=_url(server))).char("square") is not None


async def test_missing_fonttools_fails_before_download(server, tmp_path, monkeypatch):
    import sys

    for module in [m for m in sys.modules if m == "fontTools" or m.startswith("fontTools.")]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, "fontTools", None)
    with pytest.raises(ImportError, match=r"odl-renderer\[icons\]"):
        await load_iconify_set("shapes", tmp_path, url=_url(server))
    assert server.hits["count"] == 0


async def test_refresh_downloads_again(server, tmp_path):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    await load_iconify_set("shapes", tmp_path, url=_url(server), refresh=True)
    assert server.hits["count"] == 2


async def test_corrupt_cache_index_is_rebuilt(server, tmp_path):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    (tmp_path / "shapes.json").write_text("{not json")
    assert (await load_iconify_set("shapes", tmp_path, url=_url(server))).char("square") is not None
    assert server.hits["count"] == 2


@pytest.mark.parametrize("prefix", ["", "../etc", "a/b", "A", "a b", "a.json", "-a", "a-", "x" * 65])
async def test_invalid_prefix_raises_before_anything_else(prefix, tmp_path):
    with pytest.raises(ValueError):
        await load_iconify_set(prefix, tmp_path, url="http://127.0.0.1:9/x.json")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("missing", "not found on Iconify"),
        ("not-json", "Failed to load icon set"),
        ("empty", "Failed to load icon set"),
    ],
)
async def test_download_failures_raise_load_error(server, tmp_path, name, message):
    with pytest.raises(IconSetLoadError, match=message):
        await load_iconify_set("shapes", tmp_path, url=_url(server, name))
    assert list(tmp_path.iterdir()) == []


async def test_unreachable_host_raises_load_error(tmp_path):
    with pytest.raises(IconSetLoadError, match="Failed to load icon set 'shapes'"):
        await load_iconify_set("shapes", tmp_path, url="http://127.0.0.1:9/shapes.json")


async def test_oversized_body_is_refused(server, tmp_path, monkeypatch):
    monkeypatch.setattr("odl_renderer.iconify.MAX_DOWNLOAD_BYTES", 1024)
    with pytest.raises(IconSetLoadError, match="exceeds"):
        await load_iconify_set("shapes", tmp_path, url=_url(server, "huge"))


async def test_failed_refresh_keeps_existing_cache(server, tmp_path):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    with pytest.raises(IconSetLoadError):
        await load_iconify_set("shapes", tmp_path, url=_url(server, "missing"), refresh=True)
    assert (await load_iconify_set("shapes", tmp_path, url="http://127.0.0.1:9/x.json")).char("square") is not None


async def test_allow_source_can_refuse_the_download(server, tmp_path):
    seen = []

    def guard(kind, source):
        seen.append((kind, source))
        return False

    with pytest.raises(SourceNotAllowedError):
        await load_iconify_set("shapes", tmp_path, url=_url(server), allow_source=guard)
    assert seen == [("url", _url(server))] and server.hits["count"] == 0


def test_default_url_points_at_iconify():
    from odl_renderer.iconify import ICONIFY_URL_TEMPLATE

    assert ICONIFY_URL_TEMPLATE.format(prefix="cbi") == (
        "https://raw.githubusercontent.com/iconify/icon-sets/master/json/cbi.json"
    )


async def _ink_box(icons, name="square", size=48):
    element = {"type": "icon", "value": f"s:{name}", "x": 6, "y": 6, "size": size}
    image = await generate_image(60, 60, [element], icon_sets={"s": icons})
    return image.convert("L").point(lambda p: 255 if p < 128 else 0).getbbox()


async def test_deeply_nested_json_raises_load_error(server, tmp_path):
    with pytest.raises(IconSetLoadError, match="Failed to load icon set"):
        await load_iconify_set("shapes", tmp_path, url=_url(server, "nested"))


@pytest.mark.parametrize("damage", ["truncate", "empty", "garbage"])
async def test_damaged_cached_font_is_rebuilt(server, tmp_path, damage):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    font = tmp_path / "shapes.ttf"
    content = font.read_bytes()
    font.write_bytes({"truncate": content[: len(content) // 2], "empty": b"", "garbage": b"x" * len(content)}[damage])
    icons = await load_iconify_set("shapes", tmp_path, url=_url(server))
    assert server.hits["count"] == 2
    assert await _ink_box(icons) == pytest.approx((10, 10, 50, 50), abs=1)


async def test_refresh_does_not_change_icons_of_a_live_icon_set(server, tmp_path):
    old = await load_iconify_set("shapes", tmp_path, url=_url(server))
    new = await load_iconify_set("shapes", tmp_path, url=_url(server, "grown"), refresh=True)
    assert new.char("aaa") is not None and old.char("aaa") is None
    # Size 48 was never loaded on the old object, so its font is opened only now.
    # "box" had the first code point, which the rebuilt font gives to "aaa".
    assert await _ink_box(old, "box") == pytest.approx((10, 10, 50, 50), abs=1)
    assert await _ink_box(new) == pytest.approx((10, 10, 50, 50), abs=1)


async def test_font_from_another_build_is_not_paired_with_the_index(server, tmp_path):
    await load_iconify_set("shapes", tmp_path, url=_url(server))
    index_file = (tmp_path / "shapes.json").read_bytes()
    await load_iconify_set("shapes", tmp_path, url=_url(server, "grown"), refresh=True)
    (tmp_path / "shapes.json").write_bytes(index_file)  # as after a crash between the two writes
    icons = await load_iconify_set("shapes", tmp_path, url=_url(server))
    assert server.hits["count"] == 2  # shapes twice; "grown" is a different route
    assert await _ink_box(icons, "box") == pytest.approx((10, 10, 50, 50), abs=1)
