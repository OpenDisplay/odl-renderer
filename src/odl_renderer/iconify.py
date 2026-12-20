"""Download, build and cache icon sets published by Iconify.

Rendering never fetches anything. ``load_iconify_set`` is the one explicit
entry point that does, and it is meant to be awaited ahead of rendering.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import aiohttp

from .iconsets import IconSet, _require_fonttools, build_icon_font, parse_iconify
from .types import SourceGuard, check_source

_LOGGER = logging.getLogger(__name__)

ICONIFY_URL_TEMPLATE = "https://raw.githubusercontent.com/iconify/icon-sets/master/json/{prefix}.json"
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60

# Raise this whenever parsing or building changes what an icon set converts
# to, so that caches written by an older version are rebuilt instead of
# silently keeping the older result.
_CACHE_VERSION = 2
_FONT_SUFFIX = ".ttf"
_MAX_PREFIX_LENGTH = 64
# Iconify's rule for collection prefixes. The prefix ends up in a URL and in
# file names, so nothing else is let through.
_PREFIX_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


# Icon sets this process has loaded, by (cache directory, prefix), and loads in
# progress. Callers that name the same directory and prefix share one IconSet,
# and so one copy of the font in memory. Nothing here affects rendering: a set
# is only ever handed to a caller that asks for it.
_loaded: dict[tuple[str, str], IconSet] = {}
_pending: dict[tuple[str, str], asyncio.Future[IconSet]] = {}


class IconSetLoadError(Exception):
    """An icon set could not be downloaded or converted."""


def _read_cache(cache_dir: Path, prefix: str) -> IconSet | None:
    """Return the cached icon set, or None when there is no complete entry."""
    font_path = cache_dir / f"{prefix}{_FONT_SUFFIX}"
    try:
        meta = json.loads((cache_dir / f"{prefix}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("version") != _CACHE_VERSION:
        return None
    index = meta.get("icons")
    if not isinstance(index, dict):
        return None
    try:
        font = font_path.read_bytes()
    except OSError:
        return None
    # The index is only valid for the exact font it was built with. A damaged
    # font, or one left by another build, counts as no cache entry.
    if hashlib.sha256(font).hexdigest() != meta.get("font_sha256"):
        return None
    return IconSet(font, index)


def _write_atomically(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so that readers never see a partial file."""
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "wb") as temp_file:
            temp_file.write(data)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _build_and_store(cache_dir: Path, prefix: str, raw: bytes) -> IconSet:
    """Convert downloaded Iconify JSON and store the result in the cache."""
    data: Any = json.loads(raw)
    parsed = parse_iconify(data)
    font, index = build_icon_font(parsed.icons)

    if parsed.skipped:
        _LOGGER.info("Icon set '%s': %d icons skipped as unsupported", prefix, len(parsed.skipped))
        for name, reason in parsed.skipped.items():
            _LOGGER.debug("Icon set '%s': skipped '%s': %s", prefix, name, reason)

    last_modified = data.get("lastModified")
    meta = {
        "version": _CACHE_VERSION,
        "prefix": prefix,
        "last_modified": last_modified if isinstance(last_modified, (int, float)) else None,
        "font_sha256": hashlib.sha256(font).hexdigest(),
        "icons": index,
        "skipped": parsed.skipped,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    font_path = cache_dir / f"{prefix}{_FONT_SUFFIX}"
    _write_atomically(font_path, font)
    # Written last: its presence marks a complete cache entry.
    _write_atomically(cache_dir / f"{prefix}.json", json.dumps(meta).encode("utf-8"))
    # Backed by the bytes, not the file: a later refresh replaces the file, and
    # this object must keep drawing from the font its index belongs to.
    return IconSet(font, index)


async def _download(session: aiohttp.ClientSession, url: str, prefix: str) -> bytes:
    """Fetch ``url`` with a time limit and a size cap."""
    timeout = aiohttp.ClientTimeout(total=DOWNLOAD_TIMEOUT_SECONDS)
    async with session.get(url, timeout=timeout) as response:
        if response.status == 404:
            raise IconSetLoadError(f"Icon set '{prefix}' not found on Iconify")
        if response.status != 200:
            raise IconSetLoadError(f"Failed to load icon set '{prefix}': HTTP {response.status}")
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.content.iter_chunked(65536):
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
                raise IconSetLoadError(
                    f"Failed to load icon set '{prefix}': download exceeds {MAX_DOWNLOAD_BYTES} bytes"
                )
            chunks.append(chunk)
        return b"".join(chunks)


async def load_iconify_set(
    prefix: str,
    cache_dir: str | os.PathLike[str],
    session: aiohttp.ClientSession | None = None,
    *,
    url: str | None = None,
    allow_source: SourceGuard | None = None,
    refresh: bool = False,
) -> IconSet:
    """Return an Iconify icon set as an IconSet, downloading it on first use.

    The first call for a prefix downloads the collection from Iconify's public
    ``icon-sets`` repository, builds a font from it in a worker thread and
    stores the font and its index in ``cache_dir``. Later calls read those two
    files only: no network access and no fonttools. For scale, a set of about
    1,900 icons took 2 seconds on first load (download plus build) and under a
    millisecond from the cache, on a 2020s laptop.

    Within one process, calls naming the same ``cache_dir`` and ``prefix``
    return the same object, so several callers (for example two Home Assistant
    integrations) share one copy of the font, and a set requested by several
    callers at once is built only once. Pass the returned object to every
    ``generate_image`` call.

    Args:
        prefix: The Iconify collection prefix, e.g. ``"cbi"`` or ``"tabler"``.
        cache_dir: Directory for the cached font and index; created if missing.
        session: Optional aiohttp session to reuse for the download.
        url: Download address replacing the Iconify default, e.g. a mirror.
        allow_source: Optional URL policy, as for ``generate_image``; consulted
            with kind ``"url"`` before a download.
        refresh: Download and rebuild even when a cache entry exists. On
            failure the existing entry is left in place. On success, later
            calls return the new set; objects handed out earlier keep drawing
            what they drew before.

    Returns:
        The icon set, holding the font in memory. It keeps working unchanged
        if the cache is refreshed or removed later.

    Raises:
        ValueError: If ``prefix`` is not a valid Iconify prefix.
        ImportError: If a build is needed and fonttools is not installed.
        SourceNotAllowedError: If ``allow_source`` refuses the download.
        IconSetLoadError: If the download or the conversion fails.
    """
    if not isinstance(prefix, str) or len(prefix) > _MAX_PREFIX_LENGTH or _PREFIX_RE.fullmatch(prefix) is None:
        raise ValueError(f"Invalid Iconify prefix: {prefix!r}")
    directory = Path(cache_dir)
    key = (os.path.abspath(directory), prefix)

    if not refresh:
        loaded = _loaded.get(key)
        if loaded is not None:
            return loaded
        pending = _pending.get(key)
        if pending is not None and pending.get_loop() is asyncio.get_running_loop():
            # Another caller is already loading this set: wait for its result.
            return await asyncio.shield(pending)

    task = asyncio.ensure_future(_load(directory, prefix, session, url, allow_source, refresh))
    if not refresh:
        _pending[key] = task

    def _finished(done: asyncio.Future[IconSet]) -> None:
        if _pending.get(key) is done:
            del _pending[key]
        if not done.cancelled() and done.exception() is None:
            _loaded[key] = done.result()

    task.add_done_callback(_finished)
    # Shielded: a caller that gives up does not abort the load for the others.
    return await asyncio.shield(task)


async def _load(
    directory: Path,
    prefix: str,
    session: aiohttp.ClientSession | None,
    url: str | None,
    allow_source: SourceGuard | None,
    refresh: bool,
) -> IconSet:
    """Read an icon set from the disk cache, or download and build it."""
    if not refresh:
        cached = await asyncio.to_thread(_read_cache, directory, prefix)
        if cached is not None:
            return cached

    _require_fonttools()
    source = url if url is not None else ICONIFY_URL_TEMPLATE.format(prefix=prefix)
    check_source(allow_source, "url", source)

    try:
        if session is None:
            async with aiohttp.ClientSession() as temporary_session:
                raw = await _download(temporary_session, source, prefix)
        else:
            raw = await _download(session, source, prefix)
        return await asyncio.to_thread(_build_and_store, directory, prefix, raw)
    except IconSetLoadError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, ArithmeticError, RecursionError) as err:
        raise IconSetLoadError(f"Failed to load icon set '{prefix}': {err or type(err).__name__}") from err
