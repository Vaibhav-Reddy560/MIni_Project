"""What a grid of cells means as a timetable: which session is on which day, from when to when.

Finds which way the days run (down the side or across the top), reads each time slot's header in
whatever format it's written ("9.00 - 9.55", "9:00 AM -\\n9:55 AM", "09:00 to 09:55", start times
only), skips breaks, follows labs merged across slots, and splits each cell into subject and room.
Cells it is unsure of — low OCR confidence, a subject seen nowhere else in the table, an unreadable
time — are flagged for a person to check rather than silently trusted.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

from .grid import Grid

DAYS = {"MONDAY": 2, "TUESDAY": 3, "WEDNESDAY": 4, "THURSDAY": 5, "FRIDAY": 6, "SATURDAY": 7, "SUNDAY": 1}
SHORT = {d[:3]: n for d, n in DAYS.items()}
BREAK = re.compile(r"(?i)\b(?:break|lunch|recess|tea)\b|^\W*(?:[B]\W*[R]\W*[E]\W*[A]\W*[K]|[L]\W*[U]\W*[N]\W*[C]\W*[H])")
TIME = re.compile(r"(\d{1,2})\s*[:.]\s*(\d{2})\s*([AaPp]\.?\s?[Mm]\.?)?")
ROOM = re.compile(
    r"(?i)\(?\b(?:(?:[A-Z]{1,4}-)?(?:CR|LH|LAB|NB|CC|LT|SH)[\s-]?\d{1,3}"   # CR-3, MEL-CR3, MBA-CR4, MEL-CR-01, LH 203
    r"|(?:[A-Z]{1,4}-)CR[\s-]?[Il|]\d{0,2}"                                   # OCR's "MBA-CRI" for MBA-CR1
    r"|[A-Z]{1,3}-\d{2,4}"                                                    # C-508, NB-301
    r"|ROOM\s*\d{1,4})\b\)?|\(\d{3}\)")                                     # Room 112, (707)
LOW_CONF = 40.0    # Vision reports 0.3 for text it's unsure of; Tesseract's scale is 0-100


def weekday(text: str) -> int | None:
    letters = re.sub(r"[^A-Za-z]", "", text).upper()
    if len(letters) < 2:
        return None
    if letters in DAYS:
        return DAYS[letters]
    if letters[:3] in SHORT and len(letters) <= 9:
        return SHORT[letters[:3]]
    close = difflib.get_close_matches(letters, list(DAYS) + list(SHORT), n=1, cutoff=0.75)
    return (DAYS.get(close[0]) or SHORT.get(close[0])) if close else None


def times(text: str) -> list[int]:
    """Minutes since midnight for each time in a header, in the order written."""
    found = []
    for h, m, meridiem in TIME.findall(text):
        hour, minute = int(h), int(m)
        if hour > 23 or minute > 59:
            continue
        if meridiem:
            p = meridiem.lower().startswith("p")
            hour = hour % 12 + (12 if p else 0)
        found.append(hour * 60 + minute)
    return found


def _afternoon(values: list[int]) -> list[int]:
    """Times written without AM/PM: anything before 8 o'clock is the afternoon, and a slot never ends
    before it starts."""
    out = []
    for v in values:
        if v < 8 * 60:
            v += 12 * 60
        out.append(v)
    return out


def is_break(text: str) -> bool:
    """BREAK, LUNCH, TEA or RECESS, even written one letter per line ("S\\nH\\nO\\nR\\nT…")."""
    letters = re.sub(r"[^A-Za-z]", "", text).upper()
    return bool(BREAK.search(text)) or any(word in letters for word in ("BREAK", "LUNCH", "RECESS", "TEABR"))


ELECTIVE = re.compile(r"\b([A-Z][A-Za-z]{1,7})\s*:\s*")


def split_electives(text: str) -> list[tuple[str, str | None]]:
    """A slot that lists its electives as "KDD: rooms  IOT: room  ITSMF: room" is one session each."""
    flat = " ".join(line.strip() for line in text.splitlines() if line.strip())
    marks = list(ELECTIVE.finditer(flat))
    if len(marks) < 2 or marks[0].start() > 3:
        return []
    out = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        rooms = flat[m.end(): nxt.start() if nxt else len(flat)]
        rooms = ", ".join(r.strip(" ,|") for r in re.split(r"\s*\|\s*", rooms) if r.strip(" ,|"))
        out.append((m.group(1).upper() if m.group(1).isupper() else m.group(1), rooms or None))
    return out


def split_cell(text: str) -> tuple[str, str | None]:
    """Subject and room. The room is a recognisable room code anywhere in the cell."""
    flat = " ".join(line.strip() for line in text.splitlines() if line.strip())
    flat = re.sub(r"[^\x20-\x7E]+", "", flat)          # OCR noise ("C-508îŘ"); timetables here are English
    room = None
    # A bracketed place ("[PhysicsDept, Building No. 19]") is where, not what.
    place = re.search(r"[\[(]([^\])]*\b(?:Building|Bldg|Block|Dept|Department|Floor|Room)\b[^\])]*)[\])]?", flat, re.I)
    if place:
        room = place.group(1).strip(" ,")
        flat = (flat[:place.start()] + flat[place.end():]).strip()
    m = ROOM.search(flat) if room is None else None
    if m:
        room = m.group(0).strip("() ")
        room = re.sub(r"(?i)(CR[\s-]?)[Il|]", r"\g<1>1", room)
        flat = (flat[:m.start()] + flat[m.end():]).strip()
    flat = re.sub(r"\(\s*(?:Prof|Dr)\b[^)]*\)?", "", flat)        # "(Prof. NM, Prof. RV)": who teaches it, not what
    flat = re.sub(r"\(\s*[PL]\s*\)", " lab", flat)               # "DAV(P)": the practical, as PathOS writes it
    subject = re.sub(r"\s+", " ", flat).strip(" -–,")
    # Brackets left over from a removed "(room)" go; a subject's own "(B1)" stays.
    while subject.endswith(("(", "()")) or (subject.endswith(")") and subject.count(")") > subject.count("(")):
        subject = subject[:-2 if subject.endswith("()") else -1].strip(" -–,")
    while subject.startswith(")") or (subject.startswith("(") and subject.count("(") > subject.count(")")):
        subject = subject[1:].strip(" -–,")
    return subject, room


def parse(grid: Grid) -> dict:
    n_rows, n_cols = grid.shape
    text = {(r, c): (grid.at(r, c).text if grid.at(r, c) else "") for r in range(n_rows) for c in range(n_cols)}
    # Which way do days run? Count day names down each of the first columns and along the first rows.
    down = max(((c, sum(weekday(text[(r, c)]) is not None for r in range(n_rows))) for c in range(min(2, n_cols))), key=lambda x: x[1])
    across = max(((r, sum(weekday(text[(r, c)]) is not None for c in range(n_cols))) for r in range(min(3, n_rows))), key=lambda x: x[1])
    transposed = across[1] > down[1]
    sessions, flags, problems = [], [], []
    if not transposed:
        day_col = down[0]
        day_rows = [r for r in range(n_rows) if weekday(text[(r, day_col)]) is not None]
        if not day_rows:
            return {"sessions": [], "flags": [], "problems": ["no days found"], "transposed": False}
        header_rows = range(0, day_rows[0])
        slot_axis = range(day_col + 1, n_cols)
        slot_text = {c: "\n".join(text[(r, c)] for r in header_rows) for c in slot_axis}
        day_of = {r: weekday(text[(r, day_col)]) for r in day_rows}
        cell_at = lambda line, slot: grid.at(line, slot)          # noqa: E731
        span_of = lambda cell: (cell.c0, cell.c1)                 # noqa: E731
        lines = day_rows
    else:
        day_row = across[0]
        day_cols = [c for c in range(n_cols) if weekday(text[(day_row, c)]) is not None]
        if not day_cols:
            return {"sessions": [], "flags": [], "problems": ["no days found"], "transposed": True}
        slot_axis = range(day_row + 1, n_rows)
        slot_text = {r: "\n".join(text[(r, c)] for c in range(0, day_cols[0])) for r in slot_axis}
        day_of = {c: weekday(text[(day_row, c)]) for c in day_cols}
        cell_at = lambda line, slot: grid.at(slot, line)          # noqa: E731
        span_of = lambda cell: (cell.r0, cell.r1)                 # noqa: E731
        lines = day_cols

    # Slot times: start and end per slot; a start-only header ends where the next slot starts.
    slot_times: dict[int, tuple[int, int] | None] = {}
    slots = list(slot_axis)
    raw = {s: times(slot_text[s]) for s in slots}
    flat = _afternoon([t for s in slots for t in raw[s][:2]])
    cursor = 0
    for s in slots:
        values = raw[s][:2]
        values = flat[cursor:cursor + len(values)]
        cursor += len(raw[s][:2])
        if len(values) >= 2 and values[1] > values[0]:
            slot_times[s] = (values[0], values[1])
        elif len(values) == 1:
            slot_times[s] = (values[0], None)
        else:
            slot_times[s] = None
    for i, s in enumerate(slots):
        if slot_times[s] and slot_times[s][1] is None:
            following = next((slot_times[t][0] for t in slots[i + 1:] if slot_times[t]), None)
            slot_times[s] = (slot_times[s][0], following) if following else None
    # Slots run back to back: an unreadable slot starts when the one before ends and ends when the
    # one after starts.
    for i, s in enumerate(slots):
        if slot_times[s] is None and 0 < i < len(slots) - 1:
            before, after = slot_times[slots[i - 1]], slot_times[slots[i + 1]]
            if before and after and after[0] > before[1]:
                slot_times[s] = (before[1], after[0])
    unreadable = [s for s in slots if slot_times[s] is None]
    if unreadable:
        problems.append(f"{len(unreadable)} time slot(s) unreadable")

    seen = set()
    for line in lines:
        for s in slots:
            cell = cell_at(line, s)
            if cell is None or id(cell) in seen and span_of(cell)[0] != s:
                continue
            first, last = span_of(cell)
            if first != s or (cell.r0 if not transposed else cell.c0) != line:
                continue        # a cell is read once: at its first slot, on its first day
            content = cell.text.strip()
            if not content or is_break(content):
                continue
            # A cell merged across several days is a break (labs merge across slots, never days).
            days_spanned = (cell.r1 - cell.r0) if not transposed else (cell.c1 - cell.c0)
            if days_spanned >= 2:
                continue
            covered = [t for t in slots if first <= t <= last]
            if not covered or slot_times.get(covered[0]) is None or slot_times.get(covered[-1]) is None:
                problems.append(f"no time for a cell on day {day_of[line]}")
                continue
            for subject, room in split_electives(content) or [split_cell(content)]:
                if not subject:
                    continue
                sessions.append({"weekday": day_of[line], "start": slot_times[covered[0]][0],
                                 "end": slot_times[covered[-1]][1], "subject": subject, "room": room,
                                 "conf": round(cell.conf, 1), "box": [round(float(v), 1) for v in cell.box]})
    sessions = join_back_to_back(consensus(sessions))
    counts = Counter(_norm(s["subject"]) for s in sessions)
    frequent = [name for name, n in counts.items() if n >= 2]
    for session in sessions:
        reasons = []
        if session["conf"] < LOW_CONF:
            reasons.append("hard to read")
        own = _norm(session["subject"])
        if counts[own] == 1 and "/" not in session["subject"]:
            # A misreading changes a letter or two; it doesn't add a word ("SML lab" isn't a misread "SML").
            near = [f for f in frequent if f != own and abs(len(f) - len(own)) <= 2 and min(len(f), len(own)) >= 3
                    and 0.6 <= difflib.SequenceMatcher(None, own, f).ratio() < 1.0]
            if near:
                reasons.append("looks like a misreading of a subject seen elsewhere")
        if reasons:
            flags.append({**session, "why": ", ".join(reasons)})
        session["flagged"] = bool(reasons)
    return {"sessions": sessions, "flags": flags, "problems": problems, "transposed": transposed}


def join_back_to_back(sessions: list[dict]) -> list[dict]:
    """Two cells in a row for the same subject on the same day are one longer session (a two-period
    practical written twice), as PathOS saves them."""
    out: list[dict] = []
    for s in sorted(sessions, key=lambda s: (s["weekday"], s["start"], s["subject"])):
        prev = next((o for o in reversed(out) if o["weekday"] == s["weekday"] and o["subject"] == s["subject"]
                     and o["end"] == s["start"]), None)
        if prev is not None:
            prev["end"] = s["end"]
            prev["box"] = [min(prev["box"][0], s["box"][0]), min(prev["box"][1], s["box"][1]),
                           max(prev["box"][2], s["box"][2]), max(prev["box"][3], s["box"][3])]
            prev["conf"] = min(prev["conf"], s["conf"])
        else:
            out.append(dict(s))
    return out


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _digit_swapped(a: str, b: str) -> bool:
    """True when two spellings differ where both have digits: a different number, not a misreading."""
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag == "replace" and any(c.isdigit() for c in a[i1:i2]) and any(c.isdigit() for c in b[j1:j2]):
            return True
    return False


def consensus(sessions: list[dict], threshold: float = 0.85) -> list[dict]:
    """Subjects repeat across a week, so a one-off misreading of a name ("Compiler Desgin") is
    snapped to the spelling the timetable uses most ("Compiler Design"). Only names of five letters
    or more, a letter apart at most, and never electives: among short codes a misreading and a
    different subject ("ML" and "SML") can't be told apart, so those are left for a person to check.
    One digit is never swapped for another: "MEL-CR-506" and "MEL-CR-508" are two rooms, not one
    misread. A stray, dropped or letter-for-digit character ("Room 10g") is still corrected."""
    for key in ("subject", "room"):
        spellings = Counter(s[key] for s in sessions if s.get(key))
        ranked = [w for w, _ in spellings.most_common()]
        for s in sessions:
            value = s.get(key)
            if not value or spellings[value] > 1 or "/" in value:
                continue
            for candidate in ranked:
                if spellings[candidate] < 2 or candidate == value:
                    continue
                a, b = _norm(value), _norm(candidate)
                if _digit_swapped(a, b):
                    continue
                if a and b and min(len(a), len(b)) >= 5 and abs(len(a) - len(b)) <= 1 \
                        and difflib.SequenceMatcher(None, a, b).ratio() >= threshold:
                    s[key] = candidate
                    break
    return sessions
