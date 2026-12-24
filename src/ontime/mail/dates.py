"""Finding dates and times in mail, and turning phrases like "this Friday, 2 pm" into a moment.

Two detectors:

* `apple` — Apple's NSDataDetector through a small Swift helper (tools/swift/datedetect.swift),
  exactly what PathOS's rules use. Built on first use where Swift is available (macOS).
* `python` — a regex detector for the formats Indian college mail uses, for everywhere else and for
  normalising spans the extraction model finds.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

from .. import config

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_PATTERNS = [
    re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH}\.?,?(?:\s+(\d{{4}}))?\b", re.I),        # 28 Nov 2026
    re.compile(rf"\b{_MONTH}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", re.I),        # Nov 28, 2026
    re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b"),                                          # 28/11/2026
    re.compile(r"\b(today|tomorrow|tonight)\b", re.I),
    re.compile(r"\b(?:this|next|on)?\s*(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I),
]
TIME_PATTERN = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?\s?m\.?\b|\b([01]?\d|2[0-3]):([0-5]\d)\b", re.I)


def parse_date(phrase: str, received: date) -> date | None:
    """One date phrase, resolved against the day the mail arrived."""
    p = phrase.strip().lower()
    if p in ("today", "tonight"):
        return received
    if p == "tomorrow":
        return received + timedelta(days=1)
    # An explicit date wins over a weekday name beside it: "Friday, 4 Dec" is the 4th.
    m = DATE_PATTERNS[0].search(phrase)
    if m:
        return _ymd(m.group(3), MONTHS[m.group(2)[:3].lower()], int(m.group(1)), received)
    m = DATE_PATTERNS[1].search(phrase)
    if m:
        return _ymd(m.group(3), MONTHS[m.group(1)[:3].lower()], int(m.group(2)), received)
    m = DATE_PATTERNS[2].search(phrase)
    if m:
        year = int(m.group(3))
        return _ymd(str(year + 2000 if year < 100 else year), int(m.group(2)), int(m.group(1)), received)
    for name in WEEKDAYS:
        if name in p:
            ahead = (WEEKDAYS.index(name) - received.weekday()) % 7
            return received + timedelta(days=ahead or (7 if "next" in p else 0))
    return None


def is_explicit(phrase: str) -> bool:
    """Whether a date phrase names a calendar day ("4 January", "04/01/2027"), not a weekday or "tomorrow"."""
    return any(pattern.search(phrase) for pattern in DATE_PATTERNS[:3])


def _ymd(year: str | None, month: int, day: int, received: date) -> date | None:
    try:
        if year:
            return date(int(year), month, day)
        candidate = date(received.year, month, day)
        return candidate if candidate >= received - timedelta(days=30) else date(received.year + 1, month, day)
    except ValueError:
        return None


def parse_time(phrase: str) -> str | None:
    m = TIME_PATTERN.search(phrase)
    if not m:
        return None
    if m.group(1):
        hour, minute, meridiem = int(m.group(1)), int(m.group(2) or 0), m.group(3).lower()
        if hour > 12:
            return None
        hour = hour % 12 + (12 if meridiem == "p" else 0)
    else:
        hour, minute = int(m.group(4)), int(m.group(5))
    return f"{hour:02d}:{minute:02d}"


def find_dates(text: str, received: date) -> list[tuple[int, int, date]]:
    found = []
    for pattern in DATE_PATTERNS:
        for m in pattern.finditer(text):
            resolved = parse_date(m.group(0), received)
            if resolved and not any(a <= m.start() < b for a, b, _ in found):
                found.append((m.start(), m.end(), resolved))
    return sorted(found)


def first_upcoming(text: str, received: datetime) -> datetime | None:
    """The Python detector's answer to the question PathOS asks: the first date not already past,
    at its time if one is given nearby."""
    day0 = received.date()
    for start, end, day in find_dates(text, day0):
        if day >= day0:
            window = text[start:end + 40]
            t = parse_time(window)
            moment = datetime.combine(day, time.fromisoformat(t) if t else time(0, 0))
            return moment
    return None


# ---------------------------------------------------------------------------------------------
# Apple's detector, through Swift


@lru_cache(maxsize=1)
def _apple_binary() -> Path | None:
    source = config.ROOT / "tools" / "swift" / "datedetect.swift"
    binary = config.ROOT / "tools" / "bin" / "datedetect"
    if binary.exists() and binary.stat().st_mtime >= source.stat().st_mtime:
        return binary
    if shutil.which("swiftc") is None:
        return None
    binary.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["swiftc", "-O", str(source), "-o", str(binary)], capture_output=True, text=True)
    return binary if result.returncode == 0 else None


def apple_available() -> bool:
    return _apple_binary() is not None


def apple_first_upcoming(texts: list[str], received: list[datetime]) -> list[datetime | None]:
    """NSDataDetector's first upcoming date for each text, in one process."""
    binary = _apple_binary()
    if binary is None:
        raise RuntimeError("Swift isn't available; use the python detector.")
    lines = "\n".join(json.dumps({"text": t, "now": r.astimezone().isoformat(timespec="seconds")}) for t, r in zip(texts, received))
    result = subprocess.run([str(binary)], input=lines + "\n", capture_output=True, text=True, timeout=600)
    out = []
    for line in result.stdout.strip().splitlines():
        value = json.loads(line)["start"]
        out.append(datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None)
    return out
