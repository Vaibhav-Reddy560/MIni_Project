"""Getting a photo ready to read: level it, square it up, find the table.

As PathOS's TableReader does before Vision reads a table: a table's rows are read by height on the
page, so a tilted photo mixes neighbouring rows. Here the tilt is found by projection profiles (the
angle at which the dark pixels line up into the sharpest rows), the page is squared up when its
outline is visible, and the table is found with Microsoft's pretrained table detector.
"""
from __future__ import annotations

import functools

import cv2
import numpy as np
from PIL import Image

from .. import config

DETECTOR = "microsoft/table-transformer-detection"


def deskew_angle(image: Image.Image, search: float = 6.0, step: float = 0.25) -> float:
    """The rotation (degrees) that makes rows of ink most horizontal."""
    gray = np.array(image.convert("L"))
    scale = 800 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    ink = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = ink.shape
    best, best_score = 0.0, -1.0
    for angle in np.arange(-search, search + step, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        turned = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        profile = turned.sum(axis=1).astype(np.float64)
        score = np.var(profile)
        if score > best_score:
            best, best_score = float(angle), score
    return best


def rotate(image: Image.Image, angle: float) -> Image.Image:
    if abs(angle) < 0.2:
        return image
    return image.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))


def square_up(image: Image.Image) -> Image.Image:
    """Perspective-corrects to the largest four-cornered outline (the page or the table's border),
    when there is one covering a good part of the photo."""
    array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        quad = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(quad) == 4 and cv2.contourArea(quad) > 0.25 * h * w:
            pts = quad.reshape(4, 2).astype(np.float32)
            s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
            ordered = np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)
            width = int(max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3])))
            height = int(max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1])))
            if width < 200 or height < 150:
                continue
            target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(ordered, target)
            return Image.fromarray(cv2.warpPerspective(array, M, (width, height), borderValue=(255, 255, 255)))
    return image


FINETUNED_DETECTOR = config.MODELS / "timetable" / "tatr-detector"
USE_FINETUNED_DETECTOR = True      # switch off to measure what fine-tuning the detector bought


@functools.lru_cache(maxsize=2)
def _detector(finetuned: bool = True):
    import torch
    from transformers import TableTransformerForObjectDetection

    source = str(FINETUNED_DETECTOR) if finetuned and (FINETUNED_DETECTOR / "config.json").exists() else DETECTOR
    model = TableTransformerForObjectDetection.from_pretrained(source).to(config.device()).eval()
    return model, torch


def normalise(image: Image.Image, longest: int):
    """Resize so the longest side is `longest`, ImageNet-normalise, CHW float tensor."""
    import torch

    scale = longest / max(image.size)
    resized = image.convert("RGB").resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
    array = (np.asarray(resized, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return torch.tensor(array.transpose(2, 0, 1), dtype=torch.float32), scale


def find_tables(image: Image.Image, threshold: float = 0.7) -> list[tuple[list[float], float]]:
    """Table boxes in pixels, biggest first, with scores."""
    model, torch = _detector(USE_FINETUNED_DETECTOR)
    tensor, scale = normalise(image, 800)
    with torch.no_grad():
        out = model(pixel_values=tensor[None].to(config.device()))
    probs = out.logits.softmax(-1)[0, :, :-1].cpu().numpy()
    boxes = out.pred_boxes[0].cpu().numpy()
    h, w = tensor.shape[1:]
    found = []
    for p, (cx, cy, bw, bh) in zip(probs, boxes):
        if p.max() >= threshold:
            box = [(cx - bw / 2) * w / scale, (cy - bh / 2) * h / scale, (cx + bw / 2) * w / scale, (cy + bh / 2) * h / scale]
            found.append((box, float(p.max())))
    return sorted(found, key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)


def regions(image: Image.Image) -> tuple[Image.Image, list[list[float]]]:
    """The photo levelled and squared up, and the boxes of up to two tables found on it."""
    image = square_up(image.convert("RGB"))
    image = rotate(image, deskew_angle(image))
    return image, [box for box, _ in find_tables(image)[:2]]


def cut(image: Image.Image, box: list[float], pad: int = 30) -> Image.Image:
    x0, y0, x1, y1 = box
    return image.crop((max(0, x0 - pad), max(0, y0 - pad), min(image.width, x1 + pad), min(image.height, y1 + pad)))


def prepare(image: Image.Image, pad: int = 30) -> list[Image.Image]:
    """The photo levelled and squared up, cut to each table found (or whole if none is found)."""
    image, boxes = regions(image)
    return [cut(image, box, pad) for box in boxes] or [image]
