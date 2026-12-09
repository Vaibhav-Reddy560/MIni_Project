"""Finding a place in Bengaluru by name, with Apple Maps (MapKit local search, as PathOS does).

Used for "Getting there" (search any place) and to put a mail's venue ("IIM Bangalore") on the map
when it is neither a campus room nor a known area. Only the place's name is sent, to Apple, as the
app's own search does; answers are kept on this machine so a venue is looked up once.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .. import config

SOURCE = config.ROOT / "tools" / "swift" / "placesearch.swift"
BINARY = config.ROOT / "tools" / "bin" / "placesearch"
CACHE = config.INTERIM / "app_state" / "places.json"


def _binary() -> Path | None:
    if BINARY.exists() and BINARY.stat().st_mtime >= SOURCE.stat().st_mtime:
        return BINARY
    if shutil.which("swiftc") is None:
        return None
    BINARY.parent.mkdir(parents=True, exist_ok=True)
    built = subprocess.run(["swiftc", "-O", str(SOURCE), "-o", str(BINARY)], capture_output=True, text=True)
    return BINARY if built.returncode == 0 else None


def _cache() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def search(query: str, use_cache: bool = True) -> list[dict]:
    """Places matching `query`, best first: [{"name", "address", "latitude", "longitude"}]."""
    query = " ".join(str(query).split())
    if len(query) < 3:
        return []
    cache = _cache()
    key = query.lower()
    if use_cache and key in cache:
        return cache[key]
    binary = _binary()
    if binary is None:
        return []
    try:
        done = subprocess.run([str(binary), query], capture_output=True, text=True, timeout=20)
        found = json.loads(done.stdout or "[]")
    except (subprocess.TimeoutExpired, ValueError):
        return []
    cache[key] = found
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    return found


def locate(name: str) -> tuple[float, float] | None:
    found = search(name)
    return (found[0]["latitude"], found[0]["longitude"]) if found else None
