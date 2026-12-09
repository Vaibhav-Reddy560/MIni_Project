"""Words and where they are, read off a table.

Two engines:

* `vision` — Apple's text recogniser (the one PathOS's own reader uses), through PyObjC. macOS only.
* `tesseract` — open source, everywhere.

`auto` picks Vision where it's available. The whole table is read once for word positions, then the
cells are re-read one at a time, enlarged, which is where small, dense timetable text is read best.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps


@dataclass
class Word:
    text: str
    conf: float
    box: tuple[float, float, float, float]   # in the image's pixels

    @property
    def centre(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


@functools.lru_cache(maxsize=1)
def vision_available() -> bool:
    try:
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
        return True
    except ImportError:
        return False


def engine(name: str = "auto") -> str:
    if name == "auto":
        return "vision" if vision_available() else "tesseract"
    return name


# ---------------------------------------------------------------------------------------------
# Apple Vision


def _vision_lines(image: Image.Image) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """Recognised lines: (text, confidence 0-100, box in pixels)."""
    import Quartz
    import Vision
    from Foundation import NSData

    buffer = cv2.imencode(".png", cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR))[1].tobytes()
    data = NSData.dataWithBytes_length_(buffer, len(buffer))
    source = Quartz.CGImageSourceCreateWithData(data, None)
    cg = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(False)
    request.setRecognitionLanguages_(["en-US"])
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
    ok, _ = handler.performRequests_error_([request], None)
    lines = []
    if not ok:
        return lines
    w, h = image.size
    for observation in request.results() or []:
        candidate = observation.topCandidates_(1)
        if not candidate:
            continue
        text = str(candidate[0].string())
        box = observation.boundingBox()          # normalised, origin bottom-left
        x0, y0 = box.origin.x * w, (1 - box.origin.y - box.size.height) * h
        x1, y1 = x0 + box.size.width * w, y0 + box.size.height * h
        lines.append((text, float(candidate[0].confidence()) * 100, (x0, y0, x1, y1)))
    return lines


# ---------------------------------------------------------------------------------------------
# Tesseract


def erase_rules(gray: np.ndarray) -> np.ndarray:
    """The table's ruling lines painted out, so OCR doesn't read them as "|" or glue words across
    cell borders. Long thin runs of ink, horizontal or vertical, are the lines; text isn't."""
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    h, w = gray.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 40), 1)))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 40))))
    lines = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))
    cleaned = gray.copy()
    cleaned[lines > 0] = 255
    return cleaned


def _tesseract_words(image: Image.Image, min_height: int = 1400) -> list[Word]:
    scale = max(1.0, min_height / image.height)
    big = image.convert("L")
    if scale > 1:
        big = big.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    gray = erase_rules(np.array(ImageOps.autocontrast(big)))
    data = pytesseract.image_to_data(Image.fromarray(gray), config="--psm 11 --oem 1", output_type=pytesseract.Output.DICT)
    found = []
    for text, conf, x, y, w, h in zip(data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"]):
        text = str(text).strip().strip("|")
        if not text or float(conf) < 0:
            continue
        found.append(Word(text, float(conf), (x / scale, y / scale, (x + w) / scale, (y + h) / scale)))
    return found


def _tesseract_cell(crop: Image.Image) -> tuple[str, float]:
    gray = np.array(ImageOps.autocontrast(crop.convert("L")))
    gray = cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    data = pytesseract.image_to_data(Image.fromarray(gray), config="--psm 6 --oem 1", output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list[str]] = {}
    confs = []
    for text, conf, block, par, line in zip(data["text"], data["conf"], data["block_num"], data["par_num"], data["line_num"]):
        text = str(text).strip().strip("|")
        if text and float(conf) >= 0:
            lines.setdefault((block, par, line), []).append(text)
            confs.append(float(conf))
    return "\n".join(" ".join(ws) for ws in lines.values()), (float(np.mean(confs)) if confs else 0.0)


# ---------------------------------------------------------------------------------------------
# The two entry points


def words(image: Image.Image, which: str = "auto") -> list[Word]:
    """Every word (Tesseract) or line (Vision) on the table, with its position."""
    if engine(which) == "vision":
        return [Word(t, c, b) for t, c, b in _vision_lines(image)]
    return _tesseract_words(image)


def cell_text(image: Image.Image, box: list[float], which: str = "auto", inset: int = 4, scale: float = 2.5) -> tuple[str, float]:
    """One cell read on its own, enlarged. The cell's own borders are trimmed off by the inset."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    crop = image.crop((max(0, x0 + inset), max(0, y0 + inset), min(image.width, x1 - inset), min(image.height, y1 - inset)))
    if crop.width < 5 or crop.height < 5:
        return "", 0.0
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
    if engine(which) == "vision":
        padded = ImageOps.expand(crop.convert("RGB"), border=16, fill=(255, 255, 255))
        lines = sorted(_vision_lines(padded), key=lambda item: (item[2][1], item[2][0]))
        if not lines:
            return "", 0.0
        return "\n".join(t for t, _, _ in lines), float(np.mean([c for _, c, _ in lines]))
    return _tesseract_cell(crop)
