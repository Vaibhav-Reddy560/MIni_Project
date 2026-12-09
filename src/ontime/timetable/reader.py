"""Reading a timetable photo, end to end: level, find the table, find its structure, read, parse."""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .. import config
from . import grid as grid_mod
from . import lines, ocr, parse, preprocess, tatr

FINETUNED = config.MODELS / "timetable" / "tatr-timetable"


@dataclass
class TableModel:
    model: object
    torch: object
    name: str

    @classmethod
    def load(cls, which: str = "finetuned") -> "TableModel":
        if which == "finetuned" and (FINETUNED / "config.json").exists():
            model, torch = tatr.load(FINETUNED)
            return cls(model, torch, "fine-tuned")
        model, torch = tatr.load()
        return cls(model, torch, "pretrained")

    @classmethod
    def from_folder(cls, folder: Path, name: str) -> "TableModel":
        model, torch = tatr.load(folder)
        return cls(model, torch, name)


USE_RULED_LINES = True      # off: every table read by the structure model alone (for the ablation)


def structure(levelled: Image.Image, box: list[float] | None, table: TableModel, threshold: float = 0.5):
    """The table's crop and its rows, columns and merged cells: from its printed lines when it is
    fully ruled (lines.py), else from the fine-tuned structure model. Returns (crop, found, how)."""
    crop = preprocess.cut(levelled, box) if box else levelled
    model_found = tatr.predict(table.model, table.torch, crop, threshold)
    if USE_RULED_LINES:
        hint = box or [0, 0, levelled.width, levelled.height]
        region = lines.ruled_region(levelled, hint)
        hint_area = (hint[2] - hint[0]) * (hint[3] - hint[1])
        # Lines joined to the page's edge or to a second table make a lattice far bigger than the
        # table; then only the lines inside the detected table count.
        if region is not None and box is not None and (region[2] - region[0]) * (region[3] - region[1]) > 1.6 * hint_area:
            region = [max(0, hint[0] - 12), max(0, hint[1] - 12), min(levelled.width, hint[2] + 12), min(levelled.height, hint[3] + 12)]
        if region is not None:
            ruled_crop = levelled.crop(tuple(region))
            found = lines.ruled_grid(ruled_crop)
            # The structure model as a check: lines that find far fewer rows or columns than it sees
            # are not the whole grid (a table ruled only in part).
            n_rows = len(tatr.nms(model_found["row"], 0.5)) if model_found.get("row") else 0
            n_cols = len(tatr.nms(model_found["column"], 0.5)) if model_found.get("column") else 0
            if found is not None and len(found["row"]) >= 0.6 * n_rows and len(found["column"]) >= 0.6 * n_cols:
                return ruled_crop, found, "ruling lines"
    return crop, model_found, "structure model"


def read(image: Image.Image, table: TableModel, threshold: float = 0.5, engine: str = "auto",
         overlay: bool = False) -> dict:
    """Sessions from a photo: the reading of the table that yields the most sessions. With
    `overlay`, also the table as read, its rows, columns and merged cells drawn on it."""
    best = {"sessions": [], "flags": [], "problems": ["no table read"]}
    levelled, boxes = preprocess.regions(image)
    candidates = list(boxes)
    if not candidates and USE_RULED_LINES:
        candidates = lines.ruled_regions(levelled)[:3]     # no table detected: try each ruled area
    for box in candidates or [None]:
        crop, found, how = structure(levelled, box, table, threshold)
        words = ocr.words(crop, engine)
        g = grid_mod.build(found, words, crop if how == "structure model" else None)
        if g is None:
            continue
        result = parse.parse(grid_mod.reread(g, crop, engine))
        result["grid_shape"], result["structure_from"] = g.shape, how
        if len(result["sessions"]) > len(best["sessions"]) or "grid_shape" not in best:
            best = result
            if overlay:
                best["overlay"] = draw(crop, g, result)
    return best


def draw(crop: Image.Image, g, result: dict) -> Image.Image:
    """Rows (orange), columns (blue), merged cells (green) and flagged cells (red) on the table."""
    from PIL import ImageDraw

    picture = crop.convert("RGB").copy()
    pen = ImageDraw.Draw(picture, "RGBA")
    for r in g.rows:
        pen.rectangle(r, outline=(230, 120, 20, 200), width=2)
    for c in g.columns:
        pen.rectangle(c, outline=(30, 110, 220, 200), width=2)
    for cell in g.cells:
        if cell.r1 > cell.r0 or cell.c1 > cell.c0:
            pen.rectangle(cell.box, outline=(20, 160, 60, 230), width=3)
    for session in result["sessions"]:
        if session.get("flagged") and session.get("box"):
            pen.rectangle(session["box"], fill=(230, 40, 40, 50), outline=(230, 40, 40, 255), width=3)
    return picture


def read_with_structure(image: Image.Image, label: dict, engine: str = "auto") -> dict:
    """The oracle: the drawn structure instead of a detector, to measure OCR and parsing alone."""
    found = {"row": [(b, 1.0) for b in label["rows"]], "column": [(b, 1.0) for b in label["columns"]],
             "header": [(b, 1.0) for b in label["header"]], "spanning": [(b, 1.0) for b in label["spanning"]]}
    g = grid_mod.build(found, ocr.words(image, engine))
    return parse.parse(grid_mod.reread(g, image, engine)) if g else {"sessions": [], "flags": [], "problems": ["no grid"]}


# ---------------------------------------------------------------------------------------------
# PathOS's own reader, the baseline: Apple Vision's document reader + TimetableGrid, compiled from the
# app's unchanged sources (tools/swift/pathos-timetable).

PATHOS_BINARY = config.ROOT / "tools" / "bin" / "pathos-timetable"


def build_pathos_reader() -> Path | None:
    if PATHOS_BINARY.exists():
        return PATHOS_BINARY
    source = config.PATHOS_REPO / "PathOS"
    files = [config.ROOT / "tools/swift/pathos-timetable/main.swift", source / "Core/Vision/TableReader.swift",
             source / "Core/Logic/TimetableGrid.swift", source / "Core/Logic/TimetableRoutine.swift"]
    if not all(f.exists() for f in files):
        return None
    PATHOS_BINARY.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["swiftc", "-O", "-parse-as-library", "-swift-version", "6", "-target", "arm64-apple-macos26.0",
                             *map(str, files), "-o", str(PATHOS_BINARY)], capture_output=True, text=True)
    return PATHOS_BINARY if result.returncode == 0 else None


PATHOS_CACHE = config.PROCESSED / "timetable" / "pathos_readings.json"


def pathos_read(paths: list[Path], cache: bool = False) -> dict[str, dict]:
    """PathOS's readings of these images. With `cache`, readings of unchanged files are reused
    (keyed by path and modification time), since the app's reader is deterministic."""
    binary = build_pathos_reader()
    if binary is None:
        raise RuntimeError("PathOS's reader needs macOS with Swift and the PathOS sources.")
    stored = json.loads(PATHOS_CACHE.read_text()) if cache and PATHOS_CACHE.exists() else {}
    key = lambda p: f"{Path(p).resolve()}@{Path(p).stat().st_mtime_ns}"  # noqa: E731
    out = {Path(p).name: stored[key(p)] for p in paths if key(p) in stored}
    todo = [p for p in paths if key(p) not in stored]
    for i in range(0, len(todo), 20):
        chunk = [str(p) for p in todo[i:i + 20]]
        started = time.time()
        result = subprocess.run([str(binary), *chunk], capture_output=True, text=True, timeout=1800)
        seconds = (time.time() - started) / max(1, len(chunk))
        for line in result.stdout.strip().splitlines():
            item = json.loads(line)
            reading = {"sessions": [{"weekday": c["weekday"], "start": c["start"], "end": c["end"],
                                     "subject": c["subject"], "room": c.get("room")} for c in item["classes"]],
                       "error": item.get("error"), "seconds": seconds}
            out[Path(item["file"]).name] = reading
            stored[key(item["file"])] = reading
    if cache:
        PATHOS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PATHOS_CACHE.write_text(json.dumps(stored))
    return out
