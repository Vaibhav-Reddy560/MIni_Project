"""Copies PathOS's data off the phone, read-only.

`xcrun devicectl` copies files out of the app's data container on a paired iPhone (the app is
installed from Xcode, so its container is readable). Nothing on the phone is written or changed:
the copy goes one way, into data/raw/device.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .. import config

SOURCES = ("Documents", f"Library/Preferences/{config.PATHOS_BUNDLE_ID}.plist")


class DeviceUnavailable(RuntimeError):
    pass


def _devicectl(*args: str, timeout: int = 120) -> str:
    result = subprocess.run(["xcrun", "devicectl", *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise DeviceUnavailable(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def find_iphone() -> dict:
    """The first paired iPhone that's reachable right now."""
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "devices.json"
        _devicectl("list", "devices", "--json-output", str(out))
        devices = json.loads(out.read_text()).get("result", {}).get("devices", [])
    for device in devices:
        props = device.get("hardwareProperties", {})
        state = device.get("connectionProperties", {}).get("tunnelState", "")
        if props.get("deviceType") == "iPhone" and state not in ("unavailable", ""):
            return device
    names = ", ".join(d.get("deviceProperties", {}).get("name", "?") for d in devices) or "none"
    raise DeviceUnavailable(
        f"No reachable iPhone (paired: {names}). Unlock the phone and connect it by cable, or put it on "
        "the same Wi-Fi as this Mac, then try again."
    )


def extract(destination: Path = config.DEVICE_COPY) -> Path:
    """Copies the backup files and the preferences plist into `destination`."""
    device = find_iphone()
    identifier = device["identifier"]
    destination.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        target = destination / source
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        _devicectl(
            "device", "copy", "from", "--device", identifier,
            "--domain-type", "appDataContainer", "--domain-identifier", config.PATHOS_BUNDLE_ID,
            "--source", source, "--destination", str(target), timeout=300,
        )
    return destination
