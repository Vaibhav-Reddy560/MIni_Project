"""PathOS's colours, read from the app's own palette file (read-only), so the demo can't drift from
the app. Colours carry meaning: components take a role, never a raw colour.

* you (Aurora) — the student and their actions: the leave-by time, the primary button;
* world (Ion) — what the project discovers: mail, events, places, transit;
* attention (Amber) — worth a glance: a flagged reading, a cancellation, a task due soon;
* critical (Coral) — urgent: a high chance of being late.
"""
from __future__ import annotations

import re

from .. import config

FALLBACK = {"void": 0x090B0D, "deepSurface": 0x101418, "elevatedSurface": 0x181E22, "ice": 0xE8F0ED, "mist": 0x8E9B98,
            "aurora": 0xB8F36B, "ion": 0x65E6D0, "amber": 0xFFBF69, "coral": 0xFF4438}


def _read() -> dict[str, int]:
    path = config.PATHOS_REPO / "Shared" / "PathOSPalette.swift"
    colours = dict(FALLBACK)
    try:
        for name, value in re.findall(r"static let (\w+): UInt32 = 0x([0-9A-Fa-f]{6})", path.read_text()):
            colours[name] = int(value, 16)
    except OSError:
        pass
    return colours


HEX = {name: f"#{value:06X}" for name, value in _read().items()}
VOID, DEEP, ELEVATED = HEX["void"], HEX["deepSurface"], HEX["elevatedSurface"]
ICE, MIST = HEX["ice"], HEX["mist"]
ROLES = {"you": HEX["aurora"], "world": HEX["ion"], "attention": HEX["amber"], "critical": HEX["coral"]}


def rgba(hex_colour: str, alpha: float) -> str:
    value = int(hex_colour.lstrip("#"), 16)
    return f"rgba({value >> 16 & 255}, {value >> 8 & 255}, {value & 255}, {alpha})"
