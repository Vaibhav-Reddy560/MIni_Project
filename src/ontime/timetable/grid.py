"""From detected rows, columns and merged cells to a grid of cells with their text."""
from __future__ import annotations

from dataclasses import dataclass, field

import re

import numpy as np

from .ocr import Word
from .tatr import nms


@dataclass
class Cell:
    r0: int
    r1: int
    c0: int
    c1: int
    box: list[float]
    words: list[Word] = field(default_factory=list)
    override: str | None = None          # text read from the cell on its own, when it was re-read
    override_conf: float | None = None

    @property
    def text(self) -> str:
        """Words in reading order, a line break between lines."""
        if self.override is not None:
            return self.override
        if not self.words:
            return ""
        ordered = sorted(self.words, key=lambda w: (w.centre[1], w.centre[0]))
        lines, current, last_y = [], [], None
        height = np.median([w.box[3] - w.box[1] for w in ordered])
        for w in ordered:
            if last_y is not None and abs(w.centre[1] - last_y) > 0.6 * height:
                lines.append(current)
                current = []
            current.append(w)
            last_y = w.centre[1] if last_y is None else (last_y + w.centre[1]) / 2
        lines.append(current)
        return "\n".join(" ".join(w.text for w in sorted(line, key=lambda w: w.centre[0])) for line in lines)

    @property
    def conf(self) -> float:
        if self.override_conf is not None:
            return self.override_conf
        return float(np.mean([w.conf for w in self.words])) if self.words else 0.0


@dataclass
class Grid:
    rows: list[list[float]]
    columns: list[list[float]]
    header_rows: int
    cells: list[Cell]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows), len(self.columns)

    def at(self, r: int, c: int) -> Cell | None:
        for cell in self.cells:
            if cell.r0 <= r <= cell.r1 and cell.c0 <= c <= cell.c1:
                return cell
        return None


def _merge_overlapping(boxes: list[list[float]], axis: int) -> list[list[float]]:
    """Rows (axis=1) or columns (axis=0) that overlap by more than half of the smaller become one."""
    boxes = sorted(boxes, key=lambda b: (b[axis] + b[axis + 2]) / 2)
    merged: list[list[float]] = []
    for b in boxes:
        if merged:
            p = merged[-1]
            overlap = min(p[axis + 2], b[axis + 2]) - max(p[axis], b[axis])
            smaller = min(p[axis + 2] - p[axis], b[axis + 2] - b[axis])
            if smaller > 0 and overlap > 0.5 * smaller:
                merged[-1] = [min(p[0], b[0]), min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])]
                continue
        merged.append(list(b))
    return merged


def _line_at(gray, x: float, y0: float, y1: float, reach: int = 20) -> bool:
    """Whether a vertical ruling line runs near x between y0 and y1: some pixel column within `reach`
    is dark all the way down (text is dark only in patches)."""
    h, w = gray.shape
    xa, xb = max(0, int(x) - reach), min(w, int(x) + reach + 1)
    ya, yb = max(0, int(y0) + 4), min(h, int(y1) - 4)
    if xb <= xa or yb - ya < 6:
        return True                      # too small to judge: assume the detector was right
    return bool(((gray[ya:yb, xa:xb] < 170).mean(axis=0)).max() > 0.8)


def _check_rulings(rows, columns, header_rows, image, words):
    """Use the photo's own ruling lines to correct the detected columns.

    * A boundary with no line in any body row, which a header word straddles, is spurious (the
      detector split one wide header cell's column): the two columns become one.
    * A boundary that has a line in most body rows but not in one is not a boundary there: the cells
      either side are one merged cell. Returns those per row.
    """
    gray = np.array(image.convert("L"))
    # The header is every leading row that holds times (the detector's header box can reach into the
    # first day's row); the body starts after the last of them.
    clock = re.compile(r"\d{1,2}\s*[:.]\s*\d{2}")
    first_body = 1
    for i in range(len(rows)):
        if any(clock.search(w.text) and rows[i][1] <= w.centre[1] <= rows[i][3] for w in words):
            first_body = i + 1
        elif i > 0:
            break
    body = list(range(first_body, len(rows)))
    if len(body) < 2 or len(columns) < 3:
        return columns, {}
    header_words = [w for w in words if w.centre[1] < rows[first_body - 1][3] + 5 and clock.search(w.text)]
    present = {}
    for j in range(len(columns) - 1):
        x = (columns[j][2] + columns[j + 1][0]) / 2
        present[j] = [_line_at(gray, x, rows[i][1], rows[i][3]) for i in body]
    # Only a table ruled with vertical lines can be checked against them: most boundaries must
    # show a line in most rows (a table with just an outer border, or none, is left as detected).
    ruled = sum(1 for v in present.values() if sum(v) / len(v) >= 0.6)
    if ruled < max(2, len(present) / 2):
        return columns, {}
    spurious = set()
    for j, v in present.items():
        x = (columns[j][2] + columns[j + 1][0]) / 2
        straddled = any(w.box[0] < x - 10 and w.box[2] > x + 10 for w in header_words)
        if sum(v) / len(v) < 0.25 and straddled:
            spurious.add(j)
    merged, start, boundary_of = [], 0, {}
    for j in range(len(columns)):
        if j == len(columns) - 1 or j not in spurious:
            merged.append([columns[start][0], min(c[1] for c in columns[start:j + 1]),
                           columns[j][2], max(c[3] for c in columns[start:j + 1])])
            boundary_of[j] = len(merged) - 1
            start = j + 1
    gaps: dict[int, list[int]] = {}
    for j, k in boundary_of.items():
        v = present.get(j)
        if not v or sum(v) / len(v) < 0.6 or k + 1 >= len(merged):
            continue
        x = (columns[j][2] + columns[j + 1][0]) / 2
        for r_index, here in zip(body, v):
            if here:
                continue
            top, bottom = rows[r_index][1], rows[r_index][3]
            in_row = [w for w in words if top <= w.centre[1] <= bottom]
            left = [w for w in in_row if merged[k][0] <= w.centre[0] <= merged[k][2]]
            right = [w for w in in_row if merged[k + 1][0] <= w.centre[0] <= merged[k + 1][2]]
            crossing = any(w.box[0] < x - 5 and w.box[2] > x + 5 for w in in_row)
            # A merged cell's text sits across the missing line or on one side only; two cells with
            # their own text are two sessions, and the line was just too faint to see.
            if crossing or not left or not right:
                gaps.setdefault(r_index, []).append(k)
    return merged, gaps


def build(found: dict, words: list[Word], image=None) -> Grid | None:
    rows = _merge_overlapping([b for b, _ in nms(found["row"], 0.5)], axis=1)
    columns = _merge_overlapping([b for b, _ in nms(found["column"], 0.5)], axis=0)
    if len(rows) < 2 or len(columns) < 2:
        return None
    headers = [b for b, _ in found["header"]]
    header_rows = 0
    if headers:
        h = max(headers, key=lambda b: b[3] - b[1])
        header_rows = sum(1 for r in rows if h[1] - 5 <= (r[1] + r[3]) / 2 <= h[3] + 5)
    gaps: dict[int, list[int]] = {}
    if image is not None:
        columns, gaps = _check_rulings(rows, columns, header_rows, image, words)
    # Every grid position starts as its own cell; spanning boxes merge the positions they cover.
    owner = {}
    cells: list[Cell] = []
    for i, boundaries in gaps.items():        # cells with no ruling line between them are one cell
        j = 0
        while j < len(columns):
            end = j
            while end in boundaries:
                end += 1
            if end > j and not any((i, k) in owner for k in range(j, end + 1)):
                cell = Cell(i, i, j, end, [columns[j][0], rows[i][1], columns[end][2], rows[i][3]])
                cells.append(cell)
                for k in range(j, end + 1):
                    owner[(i, k)] = cell
            j = end + 1
    for sbox, _ in nms(found["spanning"], 0.4):
        inside = [(i, j) for i, r in enumerate(rows) for j, c in enumerate(columns)
                  if sbox[0] - 5 <= (c[0] + c[2]) / 2 <= sbox[2] + 5 and sbox[1] - 5 <= (r[1] + r[3]) / 2 <= sbox[3] + 5]
        if len(inside) < 2:
            continue
        r0, r1 = min(i for i, _ in inside), max(i for i, _ in inside)
        c0, c1 = min(j for _, j in inside), max(j for _, j in inside)
        if any((i, j) in owner for i in range(r0, r1 + 1) for j in range(c0, c1 + 1)):
            continue
        cell = Cell(r0, r1, c0, c1, [columns[c0][0], rows[r0][1], columns[c1][2], rows[r1][3]])
        cells.append(cell)
        for i in range(r0, r1 + 1):
            for j in range(c0, c1 + 1):
                owner[(i, j)] = cell
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            if (i, j) not in owner:
                cell = Cell(i, i, j, j, [c[0], r[1], c[2], r[3]])
                cells.append(cell)
                owner[(i, j)] = cell
    row_mid = np.array([(r[1] + r[3]) / 2 for r in rows])
    col_mid = np.array([(c[0] + c[2]) / 2 for c in columns])
    exact = bool(found.get("exact"))       # rows and columns read off printed lines, not estimated
    for w in words:
        x, y = w.centre
        i = int(np.argmin(np.abs(row_mid - y)))          # the row whose middle is nearest
        j = int(np.argmin(np.abs(col_mid - x)))
        if exact:
            # Between printed lines a word belongs to the cell whose lines enclose it, even when it
            # sits nearer the middle of a short neighbouring row.
            i = next((k for k, r in enumerate(rows) if r[1] <= y <= r[3]), i)
            j = next((k for k, c in enumerate(columns) if c[0] <= x <= c[2]), j)
        # Words well outside the table (titles, the faculty table) belong to no cell.
        if y < rows[0][1] - 15 or y > rows[-1][3] + 15 or x < columns[0][0] - 15 or x > columns[-1][2] + 15:
            continue
        owner[(i, j)].words.append(w)
    return Grid(rows, columns, header_rows, cells)


def reread(grid: Grid, image, engine: str = "auto") -> Grid:
    """Re-reads every cell on its own, enlarged — small, dense timetable text reads far better one
    cell at a time than off the whole page. A cell merged down many rows (a break) keeps its words."""
    from .ocr import cell_text

    for cell in grid.cells:
        if cell.r1 - cell.r0 < 3 and cell.c1 - cell.c0 < 4:
            text, conf = cell_text(image, cell.box, engine)
            if text.strip() or not cell.words:
                cell.override, cell.override_conf = text, conf
    return grid
