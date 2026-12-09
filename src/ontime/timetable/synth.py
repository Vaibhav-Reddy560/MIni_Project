"""Synthetic college timetables, drawn with their exact structure: free labels for the vision model.

Hand-labelling the rows, columns and merged cells of real timetable photos is slow, so the table
model learns from timetables drawn here (the idea behind training text detectors on synthetic
images; Gupta, Vedaldi and Zisserman, 2016) and is tested on real photos and held-out styles.

Each drawing is a plausible Indian college timetable: days down the side or across the top, time
slots in one of many header formats, tea and lunch breaks merged down the grid, two- and three-hour
labs spanning slots, electives, rooms, a title block, sometimes a faculty table, lines drawn fully,
partly or not at all. Then it is made to look photographed: perspective, tilt, blur, shadow, noise,
JPEG. Every row, column, header and merged cell box is kept through those warps, as are the
sessions the timetable means.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import config

FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"), Path("/System/Library/Fonts"), Path("/Library/Fonts"),
             Path("/usr/share/fonts/truetype"), Path("C:/Windows/Fonts")]
# Sans, serif, slab and monospace faces, so no one family's widths are all the model knows; the test
# fonts below stay unseen.
TRAIN_FONTS = ["Arial", "Times New Roman", "Tahoma", "Trebuchet MS", "Arial Narrow", "Helvetica", "Palatino", "Baskerville",
               "Rockwell", "Optima", "Microsoft Sans Serif", "Menlo", "Monaco", "Andale Mono", "PTMono"]
TEST_FONTS = ["Georgia", "Courier New", "Verdana"]          # never seen in training

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
SWIFT_WEEKDAY = {name: i + 2 for i, name in enumerate(DAY_NAMES)}     # Monday = 2 … Saturday = 7
SUBJECT_POOL = [("DL", "Deep Learning"), ("CN", "Computer Networks"), ("CD", "Compiler Design"), ("NLP", "Natural Language Processing"),
                ("RMI", "Research Methodology"), ("EVS", "Environmental Studies"), ("CNS", "Cryptography"), ("SML", "Statistical ML"),
                ("DAV", "Data Analytics & Visualization"), ("OS", "Operating Systems"), ("SE", "Software Engineering"),
                ("CV", "Computer Vision"), ("BDA", "Big Data Analytics"), ("ML", "Machine Learning"), ("DBMS", "Database Systems"),
                ("IOT", "Internet of Things"), ("AI", "Artificial Intelligence"), ("NIC", "Nature Inspired Computing")]
EXTRAS = ["Library", "Mentoring", "Tutorial", "Proctor Meet", "Sports", "Club Activity"]
ROOM_STYLES = [lambda r: f"CR-{r}", lambda r: f"LH {200 + r}", lambda r: f"MEL-CR{r}", lambda r: f"Room {100 + r * 3}",
               lambda r: f"({r}0{r})", lambda r: f"NB-{300 + r}"]
LAB_ROOMS = [lambda r: f"LAB-{r}", lambda r: f"MEL-LAB{r}", lambda r: f"Lab {r}", lambda r: f"CC-{r}"]


# ---------------------------------------------------------------------------------------------
# What a timetable says


@dataclass
class Slot:
    start: int      # minutes since midnight
    end: int
    kind: str       # "class" or "break"
    label: str = ""  # "TEA BREAK", "LUNCH"


@dataclass
class Placement:
    day: str
    first: int      # slot index
    last: int
    subject: str
    room: str | None = None
    lab: bool = False


@dataclass
class Timetable:
    days: list[str]
    slots: list[Slot]
    placements: list[Placement]

    def sessions(self) -> list[dict]:
        return [{"weekday": SWIFT_WEEKDAY[p.day], "start": self.slots[p.first].start, "end": self.slots[p.last].end,
                 "subject": p.subject, "room": p.room} for p in self.placements]


def random_timetable(rng: random.Random) -> Timetable:
    start = rng.choice([8 * 60 + 30, 9 * 60, 9 * 60 + 30, 8 * 60])
    length = rng.choice([55, 60, 50])
    slots: list[Slot] = []
    t = start
    tea_after = rng.choice([2, 3])
    lunch_after = rng.choice([4, 5])
    classes = rng.choice([6, 7, 7, 8])
    for i in range(classes):
        slots.append(Slot(t, t + length, "class"))
        t += length
        if i + 1 == tea_after:
            gap = rng.choice([15, 20, 25])
            slots.append(Slot(t, t + gap, "break", rng.choice(["TEA BREAK", "SHORT BREAK", "BREAK", "Tea Break"])))
            t += gap
        if i + 1 == lunch_after:
            gap = rng.choice([45, 55, 60])
            slots.append(Slot(t, t + gap, "break", rng.choice(["LUNCH BREAK", "LUNCH", "Lunch Break", "RECESS"])))
            t += gap
    days = DAY_NAMES[:rng.choice([5, 6, 6])]
    count = rng.randint(5, 8)
    subjects = rng.sample(SUBJECT_POOL, count)
    use_codes = rng.random() < 0.6
    room_style = rng.choice(ROOM_STYLES)
    lab_style = rng.choice(LAB_ROOMS)
    rooms = {s[0]: room_style(rng.randint(1, 9)) for s in subjects}
    with_rooms = rng.random() < 0.75
    placements = []
    class_slots = [i for i, s in enumerate(slots) if s.kind == "class"]
    for day in days:
        i = 0
        free_runs = []
        # Lab blocks: two or three consecutive class slots with no break between.
        blocks = []
        for a in range(len(slots)):
            for width in (3, 2):
                b = a + width - 1
                if b < len(slots) and all(slots[k].kind == "class" for k in range(a, b + 1)):
                    blocks.append((a, b))
        lab = rng.choice(blocks) if blocks and rng.random() < 0.65 else None
        taken = set(range(lab[0], lab[1] + 1)) if lab else set()
        if lab:
            code, name = rng.choice(subjects)
            label = f"{code if use_codes else name} LAB" if rng.random() < 0.7 else f"{code} Lab"
            if rng.random() < 0.25:
                label += rng.choice([" (B1)", " (Batch 1)", " - A1"])
            placements.append(Placement(day, lab[0], lab[1], label, lab_style(rng.randint(1, 5)) if with_rooms else None, True))
        for k in class_slots:
            if k in taken:
                continue
            roll = rng.random()
            if roll < 0.12:
                continue                       # a free period
            if roll < 0.17:
                placements.append(Placement(day, k, k, rng.choice(EXTRAS), None))
                continue
            code, name = rng.choice(subjects)
            subject = code if use_codes else name
            if rng.random() < 0.06:
                other = rng.choice(subjects)
                subject = f"{subject} / {other[0] if use_codes else other[1]}"     # electives in one slot
            placements.append(Placement(day, k, k, subject, rooms[code] if with_rooms else None))
        _ = i, free_runs
    placements.sort(key=lambda p: (DAY_NAMES.index(p.day), p.first))
    return Timetable(days, slots, placements)


def from_sessions(sessions: list[dict]) -> Timetable:
    """A timetable built from known sessions — used to draw the student's real schedule. Electives
    taught in the same slot share one cell ("IOT / ITSMF / KDD"), as a printed timetable shows them."""
    grouped: dict[tuple, dict] = {}
    for s in sessions:
        key = (s["weekday"], s["start"], s["end"])
        if key in grouped:
            grouped[key]["subject"] += " / " + s["subject"]
            grouped[key]["room"] = grouped[key]["room"] or s.get("room")
        else:
            grouped[key] = {**s}
    sessions = list(grouped.values())
    bounds = sorted({s["start"] for s in sessions} | {s["end"] for s in sessions})
    slots = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        busy = any(s["start"] <= a and s["end"] >= b for s in sessions)
        slots.append(Slot(a, b, "class" if busy else "break", "" if busy else ("LUNCH" if b - a >= 40 else "BREAK")))
    index = {s.start: i for i, s in enumerate(slots)}
    end_index = {s.end: i for i, s in enumerate(slots)}
    days = [d for d in DAY_NAMES if any(SWIFT_WEEKDAY[d] == s["weekday"] for s in sessions)]
    placements = []
    for s in sessions:
        day = next(d for d, n in SWIFT_WEEKDAY.items() if n == s["weekday"])
        placements.append(Placement(day, index[s["start"]], end_index[s["end"]], s["subject"], s.get("room"),
                                    "lab" in s["subject"].lower()))
    # A slot nobody is in on any day is a break only if it's short or lunch-like; else it's a free class slot.
    return Timetable(days, slots, sorted(placements, key=lambda p: (DAY_NAMES.index(p.day), p.first)))


# ---------------------------------------------------------------------------------------------
# How it's drawn


@dataclass
class Style:
    font: str
    font_size: int
    header_bold: bool
    lines: str                  # all, horizontal, outer_and_header, none
    line_width: int
    header_fill: tuple | None
    lab_fill: tuple | None
    break_vertical: bool
    transposed: bool
    time_format: int
    day_format: int
    period_row: bool
    title: bool
    faculty_table: bool
    room_on_new_line: bool
    paper: tuple = (255, 255, 255)
    ink: tuple = (20, 20, 20)
    extra: dict = field(default_factory=dict)


def random_style(rng: random.Random, fonts: list[str]) -> Style:
    shade = rng.choice([None, (225, 225, 225), (210, 230, 250), (250, 235, 200), (220, 240, 220)])
    return Style(
        font=rng.choice(fonts), font_size=rng.randint(15, 22), header_bold=rng.random() < 0.7,
        lines=rng.choices(["all", "horizontal", "outer_and_header", "none"], [0.40, 0.20, 0.20, 0.20])[0],
        line_width=rng.choice([1, 1, 2, 2, 3]), header_fill=shade,
        lab_fill=rng.choice([None, None, (255, 245, 210), (230, 245, 255)]), break_vertical=rng.random() < 0.55,
        transposed=rng.random() < 0.25, time_format=rng.randrange(7), day_format=rng.randrange(4),
        period_row=rng.random() < 0.25, title=rng.random() < 0.8, faculty_table=rng.random() < 0.25,
        room_on_new_line=rng.random() < 0.8, paper=rng.choice([(255, 255, 255), (250, 248, 240), (245, 245, 245)]),
    )


def _fmt(minutes: int, style: int) -> str:
    h, m = divmod(minutes, 60)
    h12 = (h - 1) % 12 + 1
    if style in (0, 4):
        return f"{h12}:{m:02d}"
    if style == 1:
        return f"{h12}.{m:02d}"
    if style == 2:
        return f"{h:02d}:{m:02d}"
    if style == 3:
        return f"{h12}:{m:02d} {'AM' if h < 12 else 'PM'}"
    if style == 5:
        return f"{h12}:{m:02d}"
    return f"{h12}.{m:02d}"


def time_header(slot: Slot, style: int) -> str:
    a, b = _fmt(slot.start, style), _fmt(slot.end, style)
    return {0: f"{a}-{b}", 1: f"{a} - {b}", 2: f"{a} to {b}", 3: f"{a} -\n{b}", 4: f"{a}\nto\n{b}",
            5: f"{a} – {b}", 6: f"{a}-{b}"}[style]


def day_label(day: str, style: int) -> str:
    return {0: day.upper()[:3], 1: day, 2: day[:3], 3: day.upper()}[style]


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def _font(name: str, size: int, bold: bool = False):
    candidates = [f"{name} Bold.ttf" if bold else f"{name}.ttf", f"{name}.ttf", f"{name}.ttc"]
    for folder in FONT_DIRS:
        for candidate in candidates:
            path = folder / candidate
            if path.exists():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def _fit(draw, text, font_name, size, bold, width, height):
    """The largest font size (≤ size) at which text fits the box."""
    for s in range(size, 8, -1):
        font = _font(font_name, s, bold)
        box = draw.multiline_textbbox((0, 0), text, font=font, spacing=2, align="center")
        if box[2] - box[0] <= width - 8 and box[3] - box[1] <= height - 6:
            return font
    return _font(font_name, 9, bold)


def render(tt: Timetable, style: Style, rng: random.Random) -> tuple[Image.Image, dict]:
    """Draws the timetable flat. Returns the image and its structure in pixels."""
    slots = tt.slots
    # Grid: header rows × (label column + one column per slot), or transposed.
    header_rows = 2 if style.period_row else 1
    cls_w = rng.randint(105, 160)
    brk_w = rng.randint(45, 75) if style.break_vertical else rng.randint(70, 110)
    label_w = rng.randint(110, 160)
    head_h = rng.randint(48, 78) if style.time_format in (3, 4) else rng.randint(38, 56)
    body_h = rng.randint(58, 92)
    if not style.transposed:
        col_w = [label_w] + [cls_w if s.kind == "class" else brk_w for s in slots]
        row_h = [rng.randint(30, 40)] * (header_rows - 1) + [head_h] + [body_h] * len(tt.days)
    else:
        col_w = [label_w] + [rng.randint(125, 165)] * len(tt.days)
        row_h = [rng.randint(30, 40)] * (header_rows - 1) + [rng.randint(36, 48)] + \
                [rng.randint(56, 80) if s.kind == "class" else rng.randint(30, 40) for s in slots]
    margin = rng.randint(30, 70)
    title_lines = []
    if style.title:
        title_lines = [rng.choice(["B.M.S. COLLEGE OF ENGINEERING", "COLLEGE OF ENGINEERING, BENGALURU", "INSTITUTE OF TECHNOLOGY"]),
                       rng.choice(["Department of Artificial Intelligence and Machine Learning", "Department of Computer Science & Engineering",
                                   "Department of Information Science"]),
                       f"TIME TABLE - {rng.choice(['ODD', 'EVEN'])} SEMESTER 2026-27   |   Semester: {rng.randint(3, 7)}   Section: {rng.choice('ABCDE')}",
                       rng.choice(["w.e.f. 18/08/2026", "With effect from 18-08-2026", ""])]
    title_h = sum(30 for line in title_lines if line) + (20 if title_lines else 0)
    width = sum(col_w) + 2 * margin
    faculty_h = 0
    faculty_rows = []
    if style.faculty_table:
        codes = sorted({p.subject.split(" ")[0] for p in tt.placements if not p.lab})[:7]
        faculty_rows = [(c, "Prof. " + rng.choice(["Ramesh K", "Shobha G", "Anitha M", "Deepa R", "Suresh B", "Lakshmi N"])) for c in codes]
        faculty_h = 40 + 30 * (len(faculty_rows) + 1)
    height = margin * 2 + title_h + sum(row_h) + faculty_h
    image = Image.new("RGB", (width, height), style.paper)
    draw = ImageDraw.Draw(image)
    y = margin
    for i, line in enumerate(title_lines):
        if not line:
            continue
        font = _font(style.font, 22 if i == 0 else 17, bold=i == 0)
        draw.text((width / 2, y + 12), line, font=font, fill=style.ink, anchor="mm")
        y += 30
    if title_lines:
        y += 20
    x0, y0 = margin, y
    xs = np.cumsum([x0] + col_w).tolist()
    ys = np.cumsum([y0] + row_h).tolist()
    n_rows, n_cols = len(row_h), len(col_w)

    # Logical cells: (r0, r1, c0, c1, text, kind)
    cells = []
    head = header_rows
    if not style.transposed:
        if style.period_row:
            cells.append((0, 0, 0, 0, "Period", "header"))
            n = 0
            for c, s in enumerate(slots, start=1):
                if s.kind == "class":
                    cells.append((0, 0, c, c, ROMAN[n], "header"))
                    n += 1
        cells.append((head - 1, head - 1, 0, 0, rng.choice(["Day / Time", "DAY", "Time\nDay", "Days", ""]), "header"))
        for c, s in enumerate(slots, start=1):
            cells.append((head - 1, head - 1, c, c, time_header(s, style.time_format), "header"))
        for r, day in enumerate(tt.days, start=head):
            cells.append((r, r, 0, 0, day_label(day, style.day_format), "day"))
        for c, s in enumerate(slots, start=1):
            if s.kind == "break":
                cells.append((head, n_rows - 1, c, c, "\n".join(s.label.replace(" ", "")) if style.break_vertical else s.label, "break"))
        for p in tt.placements:
            r = head + tt.days.index(p.day)
            text = p.subject if not p.room else (f"{p.subject}\n{p.room}" if style.room_on_new_line else f"{p.subject} ({p.room})")
            cells.append((r, r, p.first + 1, p.last + 1, text, "lab" if p.lab else "class"))
    else:
        if style.period_row:
            cells.append((0, 0, 0, 0, "", "header"))
        cells.append((head - 1, head - 1, 0, 0, rng.choice(["Time / Day", "TIME", "Timings"]), "header"))
        for c, day in enumerate(tt.days, start=1):
            cells.append((head - 1, head - 1, c, c, day_label(day, style.day_format), "day"))
            if style.period_row:
                cells.append((0, 0, c, c, "", "header"))
        for r, s in enumerate(slots, start=head):
            cells.append((r, r, 0, 0, time_header(s, style.time_format), "header"))
            if s.kind == "break":
                cells.append((r, r, 1, n_cols - 1, s.label, "break"))
        for p in tt.placements:
            c = 1 + tt.days.index(p.day)
            text = p.subject if not p.room else (f"{p.subject}\n{p.room}" if style.room_on_new_line else f"{p.subject} ({p.room})")
            cells.append((head + p.first, head + p.last, c, c, text, "lab" if p.lab else "class"))

    def box(r0, r1, c0, c1):
        return [xs[c0], ys[r0], xs[c1 + 1], ys[r1 + 1]]

    # Fills first, then lines, then text.
    for r0, r1, c0, c1, text, kind in cells:
        b = box(r0, r1, c0, c1)
        fill = style.header_fill if kind in ("header", "day") else (style.lab_fill if kind == "lab" else None)
        if fill:
            draw.rectangle(b, fill=fill)
    covered = {}
    for r0, r1, c0, c1, *_ in cells:
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                covered[(r, c)] = (r0, r1, c0, c1)
    lw = style.line_width
    if style.lines in ("all", "horizontal", "outer_and_header"):
        draw.rectangle([xs[0], ys[0], xs[-1], ys[-1]], outline=style.ink, width=lw)
    if style.lines == "outer_and_header":
        draw.line([xs[0], ys[head], xs[-1], ys[head]], fill=style.ink, width=lw)
        draw.line([xs[1], ys[0], xs[1], ys[-1]], fill=style.ink, width=lw)
    if style.lines in ("all", "horizontal"):
        for r in range(1, n_rows):
            for c in range(n_cols):
                above, below = covered.get((r - 1, c)), covered.get((r, c))
                if above is None or below is None or above != below:
                    draw.line([xs[c], ys[r], xs[c + 1], ys[r]], fill=style.ink, width=lw)
    if style.lines == "all":
        for c in range(1, n_cols):
            for r in range(n_rows):
                left, right = covered.get((r, c - 1)), covered.get((r, c))
                if left is None or right is None or left != right:
                    draw.line([xs[c], ys[r], xs[c], ys[r + 1]], fill=style.ink, width=lw)
    for r0, r1, c0, c1, text, kind in cells:
        if not text:
            continue
        b = box(r0, r1, c0, c1)
        bold = style.header_bold and kind in ("header", "day")
        font = _fit(draw, text, style.font, style.font_size, bold, b[2] - b[0], b[3] - b[1])
        draw.multiline_text(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), text, font=font, fill=style.ink, anchor="mm",
                            spacing=2, align="center")
    # A faculty table under the timetable (a second table, not part of the schedule).
    other_tables = []
    if faculty_rows:
        fy = ys[-1] + 40
        fx = [x0, x0 + 140, x0 + 420]
        font = _font(style.font, 15)
        for i, (code, teacher) in enumerate([("Code", "Faculty")] + faculty_rows):
            draw.rectangle([fx[0], fy + 30 * i, fx[2], fy + 30 * (i + 1)], outline=style.ink, width=1)
            draw.line([fx[1], fy + 30 * i, fx[1], fy + 30 * (i + 1)], fill=style.ink, width=1)
            draw.text((fx[0] + 8, fy + 30 * i + 15), code, font=font, fill=style.ink, anchor="lm")
            draw.text((fx[1] + 8, fy + 30 * i + 15), teacher, font=font, fill=style.ink, anchor="lm")
        other_tables.append([fx[0], fy, fx[2], fy + 30 * (len(faculty_rows) + 1)])

    structure = {
        "table": [xs[0], ys[0], xs[-1], ys[-1]],
        "rows": [[xs[0], ys[r], xs[-1], ys[r + 1]] for r in range(n_rows)],
        "columns": [[xs[c], ys[0], xs[c + 1], ys[-1]] for c in range(n_cols)],
        "header": [[xs[0], ys[0], xs[-1], ys[head]]],
        "spanning": [box(r0, r1, c0, c1) for r0, r1, c0, c1, _, _ in cells if (r1 > r0 or c1 > c0)],
        "cells": [{"rows": [r0, r1], "cols": [c0, c1], "text": text, "kind": kind, "bbox": box(r0, r1, c0, c1)}
                  for r0, r1, c0, c1, text, kind in cells],
        "header_rows": head, "transposed": style.transposed, "other_tables": other_tables,
    }
    return image, structure


# ---------------------------------------------------------------------------------------------
# Making it look photographed


def photograph(image: Image.Image, structure: dict, rng: random.Random, strength: float = 1.0) -> tuple[Image.Image, dict]:
    """Perspective, tilt, blur, light and compression, with every box carried through the warp."""
    src = np.array(image)
    h, w = src.shape[:2]
    pad = int(max(h, w) * 0.06 * strength) + 10
    desk = tuple(int(v) for v in rng.choice([(120, 110, 100), (70, 70, 75), (180, 170, 160), (40, 45, 50)]))
    canvas = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=desk)
    H0 = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], dtype=np.float64)
    ch, cw = canvas.shape[:2]
    # Training photos lean only a little (the reader levels a photo before looking at it); held-out
    # test photos lean and keystone as much as a hurried phone shot does.
    jitter = 0.05 if strength > 1 else 0.035 * strength
    max_angle = 4.0 if strength > 1 else 2.5 * strength
    corners = np.float32([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]])
    moved = corners + np.float32([[rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h] for _ in range(4)])
    angle = rng.uniform(-max_angle, max_angle)
    centre = (cw / 2, ch / 2)
    R = np.vstack([cv2.getRotationMatrix2D(centre, angle, 1.0), [0, 0, 1]])
    P = cv2.getPerspectiveTransform(corners, moved).astype(np.float64)
    H = R @ P
    warped = cv2.warpPerspective(canvas, H, (cw, ch), borderMode=cv2.BORDER_CONSTANT, borderValue=desk)
    out = warped.astype(np.float32)
    # Light: an uneven shadow, brightness and contrast.
    gx, gy = np.meshgrid(np.linspace(0, 1, cw), np.linspace(0, 1, ch))
    direction = rng.uniform(0, 2 * math.pi)
    shade = 1 - 0.35 * strength * rng.random() * (np.cos(direction) * gx + np.sin(direction) * gy)
    out *= shade[..., None]
    out = out * rng.uniform(0.85, 1.15) + rng.uniform(-20, 20)
    out += np.random.default_rng(rng.randint(0, 10**9)).normal(0, 4 * strength, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    blur = rng.choice([0, 0, 1, 1, 3]) if strength > 0.3 else 0
    if blur:
        out = cv2.GaussianBlur(out, (blur, blur), 0)
    quality = rng.randint(45, 92)
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    out = cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    M = H @ H0
    moved_structure = transform_structure(structure, M)
    moved_structure["photo"] = {"angle": round(angle, 2), "jitter": jitter, "blur": blur, "quality": quality}
    return Image.fromarray(out), moved_structure


def transform_box(b, M) -> list[float]:
    pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[2], b[3], 1], [b[0], b[3], 1]], dtype=np.float64).T
    t = M @ pts
    t = t[:2] / t[2]
    return [float(t[0].min()), float(t[1].min()), float(t[0].max()), float(t[1].max())]


def transform_structure(structure: dict, M) -> dict:
    out = dict(structure)
    out["table"] = transform_box(structure["table"], M)
    for key in ("rows", "columns", "header", "spanning", "other_tables"):
        out[key] = [transform_box(b, M) for b in structure.get(key, [])]
    out["cells"] = [{**c, "bbox": transform_box(c["bbox"], M)} for c in structure["cells"]]
    return out


# ---------------------------------------------------------------------------------------------
# Datasets


def make_one(rng: random.Random, fonts: list[str], photo_p: float, strength: float, tt: Timetable | None = None,
             style: Style | None = None) -> tuple[Image.Image, dict]:
    tt = tt or random_timetable(rng)
    style = style or random_style(rng, fonts)
    image, structure = render(tt, style, rng)
    if rng.random() < photo_p:
        image, structure = photograph(image, structure, rng, strength)
    structure["sessions"] = tt.sessions()
    structure["style"] = {k: v for k, v in asdict(style).items() if k != "extra"}
    return image, structure


def build(folder: Path, n: int, held_out: bool, seed: int, photo_p: float = 0.7, offset: int = 0) -> Path:
    """n images and their labels under folder/{images,labels}, numbered from `offset`."""
    rng = random.Random(seed)
    fonts = TEST_FONTS if held_out else TRAIN_FONTS
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        image, structure = make_one(rng, fonts, photo_p, strength=1.2 if held_out else 1.0)
        name = f"{'test' if held_out else 'train'}_{offset + i:05d}"
        image.save(folder / "images" / f"{name}.jpg", quality=92)
        (folder / "labels" / f"{name}.json").write_text(json.dumps(structure))
    return folder


def build_real_schedule(folder: Path, sessions: list[dict], variants: int = 6, seed: int = config.SEED) -> Path:
    """The student's real weekly schedule, drawn in several college styles (flat and photographed)."""
    rng = random.Random(seed)
    tt = from_sessions(sessions)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(variants):
        style = random_style(rng, TEST_FONTS + TRAIN_FONTS)
        style.transposed = False
        image, structure = make_one(rng, [], photo_p=1.0 if i % 2 else 0.0, strength=0.8, tt=tt, style=style)
        name = f"real_schedule_{i:02d}"
        image.save(folder / "images" / f"{name}.jpg", quality=92)
        (folder / "labels" / f"{name}.json").write_text(json.dumps(structure))
    return folder
