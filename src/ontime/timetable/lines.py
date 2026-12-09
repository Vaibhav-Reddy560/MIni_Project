"""A ruled table's grid, read from its printed lines.

Most college timetables are ruled: every row and column is bounded by a printed line, and a merged
cell (a two-hour lab, a lunch break down the whole week) is simply where a line is missing. On such
a table the lines say exactly where rows and columns are, while a learned structure model can only
estimate them, and estimates worst on layouts unlike its training pages (a section banner across the
top, uneven row heights). So when a table is fully ruled its grid is taken from the lines; when it
isn't (no lines, only horizontal ones, only an outer border), the fine-tuned Table Transformer reads
it as before.

The lines are found the classic way (as in lattice-mode table extraction): threshold the ink,
keep only long horizontal and vertical runs with morphological opening, and read their positions
off projection profiles.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

MIN_SPAN = 0.3          # a row or column line runs through at least this share of the table
MERGE_PX = 8            # line positions closer than this are one (thick or doubled) line


def masks(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical line masks: long straight runs of ink."""
    gray = np.array(image.convert("L"))
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    h, w = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 30), 1)))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 30))))
    # Close small breaks (a faint stretch of a scanned line) along each line's own direction.
    horizontal = cv2.dilate(horizontal, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    vertical = cv2.dilate(vertical, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
    return horizontal > 0, vertical > 0


def ruled_region(image: Image.Image, hint: list[float], pad: int = 12) -> list[float] | None:
    """The ruled table around a detected table box: the connected lattice of lines that overlaps the
    box most. The detector's box can cut a row off or reach into a second table; the lines can't."""
    horizontal, vertical = masks(image)
    lattice = cv2.dilate((horizontal | vertical).astype(np.uint8), np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(lattice, connectivity=8)
    x0, y0, x1, y1 = hint
    best, best_overlap = None, 0.0
    for k in range(1, n):
        left, top, width, height, _ = stats[k]
        ix = max(0.0, min(x1, left + width) - max(x0, left))
        iy = max(0.0, min(y1, top + height) - max(y0, top))
        overlap = ix * iy
        if overlap > best_overlap:
            best, best_overlap = (left, top, left + width, top + height), overlap
    if best is None or best_overlap < 0.3 * (x1 - x0) * (y1 - y0):
        return None
    W, H = image.size
    return [max(0, best[0] - pad), max(0, best[1] - pad), min(W, best[2] + pad), min(H, best[3] + pad)]


def ruled_regions(image: Image.Image, min_share: float = 0.05, pad: int = 12) -> list[list[float]]:
    """Every ruled area on the page big enough to be a table, largest first: the candidates when the
    detector found no table (the timetable is one of them, the faculty table maybe another)."""
    horizontal, vertical = masks(image)
    lattice = cv2.dilate((horizontal | vertical).astype(np.uint8), np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(lattice, connectivity=8)
    W, H = image.size
    found = []
    for k in range(1, n):
        left, top, width, height, _ = stats[k]
        if width * height >= min_share * W * H and width > 0.2 * W and height > 0.08 * H:
            found.append([max(0, left - pad), max(0, top - pad), min(W, left + width + pad), min(H, top + height + pad)])
    return sorted(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


def _positions(profile: np.ndarray, threshold: float) -> list[float]:
    """Centres of the runs where the profile reaches the threshold."""
    hits = np.flatnonzero(profile >= threshold)
    if not len(hits):
        return []
    groups, start = [], hits[0]
    for a, b in zip(hits, hits[1:]):
        if b - a > MERGE_PX:
            groups.append((start + a) / 2)
            start = b
    groups.append((start + hits[-1]) / 2)
    return groups


def ruled_grid(image: Image.Image) -> dict | None:
    """Rows, columns and merged cells of a fully ruled table, in the structure model's format
    ({"row": [(box, score)], "column": …, "spanning": …, "header": []}); None if it isn't ruled."""
    horizontal, vertical = masks(image)
    h, w = horizontal.shape
    ys = _positions(horizontal.sum(axis=1), MIN_SPAN * w)
    xs = _positions(vertical.sum(axis=0), MIN_SPAN * h)
    if len(ys) < 4 or len(xs) < 4:
        return None                      # not ruled both ways: leave it to the structure model
    left, right, top, bottom = xs[0], xs[-1], ys[0], ys[-1]
    # The outer lines must enclose the table: verticals reach most of the way down, and vice versa.
    near = lambda v: max(0, int(v) - 2)        # noqa: E731  (a line at the crop's edge: never a negative index)
    if (vertical[int(top):int(bottom), near(left):int(left) + 3].any(axis=1).mean() < 0.6
            or horizontal[near(top):int(top) + 3, int(left):int(right)].any(axis=0).mean() < 0.6):
        return None
    rows = [[left, a, right, b] for a, b in zip(ys, ys[1:])]
    columns = [[a, top, b, bottom] for a, b in zip(xs, xs[1:])]
    # Fully ruled means the interior lines really cross the table: most interior verticals run
    # through most rows, and most interior horizontals across most columns (a page edge, a second
    # table or a header rule alone doesn't make a grid).
    def solid(mask, positions, spans, vertical_line):
        hits = 0
        for pos in positions[1:-1]:
            seen = []
            for a, b in spans:
                inset = (b - a) * 0.2
                seg = (mask[int(a + inset):int(b - inset) + 1, max(0, int(pos) - 4):int(pos) + 5] if vertical_line
                       else mask[max(0, int(pos) - 4):int(pos) + 5, int(a + inset):int(b - inset) + 1])
                seen.append(seg.size > 0 and (seg.any(axis=1) if vertical_line else seg.any(axis=0)).mean() > 0.25)
            hits += sum(seen) / max(1, len(seen)) >= 0.5
        return hits >= max(2, 0.6 * (len(positions) - 2))
    if not (solid(vertical, xs, list(zip(ys, ys[1:])), True) and solid(horizontal, ys, list(zip(xs, xs[1:])), False)):
        return None

    def present(mask, x0, x1, y0, y1) -> bool:
        part = mask[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
        if part.size == 0:
            return True
        along = part.any(axis=1) if x1 - x0 < y1 - y0 else part.any(axis=0)
        # A missing line measures ~0; a faint scanned one breaks up but still covers a good part.
        return bool(along.mean() > 0.25)

    # Merged cells are rectangles. First, within each row, cells either side of a missing line are
    # one piece; then two pieces in neighbouring rows stack only if they are exactly as wide and the
    # line between them is missing all along — so an empty merged area can never chain into a lab
    # above it through one faint stretch of line.
    pieces = []                                  # [r0, r1, c0, c1]
    for i, (_, ya, _, yb) in enumerate(rows):
        inset = (yb - ya) * 0.2
        c0 = 0
        for j in range(len(columns)):
            last = j == len(columns) - 1
            if last or present(vertical, xs[j + 1] - 4, xs[j + 1] + 4, ya + inset, yb - inset):
                pieces.append([i, i, c0, j])
                c0 = j + 1
    stacked = []
    for piece in sorted(pieces):
        above = next((q for q in stacked if q[1] == piece[0] - 1 and q[2] == piece[2] and q[3] == piece[3]), None)
        if above is not None:
            xa, xb = xs[piece[2]], xs[piece[3] + 1]
            inset = (xb - xa) * 0.1
            y = ys[piece[0]]
            if not present(horizontal, xa + inset, xb - inset, y - 4, y + 4):
                above[1] = piece[1]
                continue
        stacked.append(list(piece))
    spanning = [([xs[c0], ys[r0], xs[c1 + 1], ys[r1 + 1]], 1.0) for r0, r1, c0, c1 in stacked
                if r1 > r0 or c1 > c0]
    return {"table": [([left, top, right, bottom], 1.0)], "exact": True, "row": [(r, 1.0) for r in rows],
            "column": [(c, 1.0) for c in columns], "spanning": spanning, "header": [], "projected": []}
