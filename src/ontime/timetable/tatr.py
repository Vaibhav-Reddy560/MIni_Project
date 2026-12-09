"""Table structure recognition: Microsoft's Table Transformer, fine-tuned on drawn timetables.

The Table Transformer (Smock, Pesala and Abraham, CVPR 2022) is DETR (Carion et al., 2020) trained
on nearly a million tables (PubTables-1M). It finds a table's rows, columns, column header and
spanning (merged) cells as boxes. Timetables are unlike the scientific tables it learned from —
labs merged across slots, breaks merged down the page, no ruling lines at all — so it is fine-tuned
here on synthetic timetables whose structure is known exactly.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config
from .preprocess import normalise

STRUCTURE = "microsoft/table-transformer-structure-recognition-v1.1-all"
LABELS = {"table": 0, "column": 1, "row": 2, "header": 3, "projected": 4, "spanning": 5}


def crop_example(image: Image.Image, label: dict, rng: random.Random, pad_range=(10, 50)):
    """The table cut out with a margin, and every box moved into the crop."""
    x0, y0, x1, y1 = label["table"]
    pad = rng.randint(*pad_range)
    cx0, cy0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    cx1, cy1 = min(image.width, int(x1 + pad)), min(image.height, int(y1 + pad))
    crop = image.crop((cx0, cy0, cx1, cy1))

    def shift(b):
        return [b[0] - cx0, b[1] - cy0, b[2] - cx0, b[3] - cy0]

    boxes, classes = [], []
    for key, cls in (("rows", "row"), ("columns", "column"), ("header", "header"), ("spanning", "spanning")):
        for b in label[key]:
            boxes.append(shift(b))
            classes.append(LABELS[cls])
    boxes.append(shift(label["table"]))
    classes.append(LABELS["table"])
    return crop, np.array(boxes, dtype=np.float32), np.array(classes)


class Dataset:
    def __init__(self, folder: Path, train: bool, seed: int = config.SEED) -> None:
        self.images = sorted((folder / "images").glob("*.jpg"))
        self.folder, self.train, self.rng = folder, train, random.Random(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import torch

        path = self.images[i]
        label = json.loads((self.folder / "labels" / f"{path.stem}.json").read_text())
        image = Image.open(path).convert("RGB")
        crop, boxes, classes = crop_example(image, label, self.rng)
        longest = self.rng.choice([800, 900, 1000]) if self.train else 1000
        tensor, scale = normalise(crop, longest)
        boxes = boxes * scale
        h, w = tensor.shape[1:]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return tensor, torch.tensor(boxes), torch.tensor(classes)


def collate(batch):
    """Pads to the batch's largest image; boxes become (cx, cy, w, h) normalised to the padded size."""
    import torch

    H = max(t.shape[1] for t, _, _ in batch)
    W = max(t.shape[2] for t, _, _ in batch)
    pixels = torch.zeros(len(batch), 3, H, W)
    mask = torch.zeros(len(batch), H, W, dtype=torch.long)
    labels = []
    for i, (t, boxes, classes) in enumerate(batch):
        pixels[i, :, :t.shape[1], :t.shape[2]] = t
        mask[i, :t.shape[1], :t.shape[2]] = 1
        cxcywh = torch.stack([(boxes[:, 0] + boxes[:, 2]) / 2 / W, (boxes[:, 1] + boxes[:, 3]) / 2 / H,
                              (boxes[:, 2] - boxes[:, 0]) / W, (boxes[:, 3] - boxes[:, 1]) / H], dim=1)
        labels.append({"class_labels": classes.long(), "boxes": cxcywh.float()})
    return pixels, mask, labels


def load(path: str | Path | None = None):
    import torch
    from transformers import TableTransformerForObjectDetection

    model = TableTransformerForObjectDetection.from_pretrained(str(path) if path else STRUCTURE)
    return model.to(config.device()), torch


def train(folder: Path, out: Path, epochs: int = 6, batch_size: int = 4, lr: float = 5e-5, backbone_lr: float = 1e-5,
          seed: int = config.SEED, max_steps: int | None = None, log=None, init: Path | None = None,
          dataset=None) -> Path:
    """Fine-tunes from Microsoft's checkpoint, or from `init` (a model already fine-tuned here)."""
    import torch
    from torch.utils.data import DataLoader

    config.seed_everything(seed)
    model, _ = load(init)
    model.train()
    data = dataset if dataset is not None else Dataset(folder, train=True, seed=seed)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": rest, "lr": lr}, {"params": backbone, "lr": backbone_lr}], weight_decay=1e-4)
    steps = epochs * len(loader) if max_steps is None else max_steps
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 200) * max(0.05, 1 - s / steps))
    device = config.device()
    step = 0
    for epoch in range(epochs):
        total, started, n = 0.0, time.time(), 0
        for pixels, mask, labels in loader:
            labels = [{k: v.to(device) for k, v in label.items()} for label in labels]
            out_ = model(pixel_values=pixels.to(device), pixel_mask=mask.to(device), labels=labels)
            optimizer.zero_grad()
            out_.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            schedule.step()
            total += float(out_.loss.detach())
            n += 1
            step += 1
            if max_steps and step >= max_steps:
                break
        print(f"    epoch {epoch + 1}/{epochs}: loss {total / max(1, n):.4f} ({time.time() - started:.0f}s)")
        if log:
            log({"tatr_train_loss": total / max(1, n)}, step=epoch)
        if max_steps and step >= max_steps:
            break
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    return out


def predict(model, torch, image: Image.Image, threshold: float = 0.5) -> dict[str, list]:
    """Boxes in the crop's pixels, by class, each with its score."""
    model.eval()
    tensor, scale = normalise(image, 1000)
    with torch.no_grad():
        out = model(pixel_values=tensor[None].to(config.device()))
    probs = out.logits.softmax(-1)[0, :, :-1].cpu().numpy()
    boxes = out.pred_boxes[0].cpu().numpy()
    h, w = tensor.shape[1:]
    names = {v: k for k, v in LABELS.items()}
    found: dict[str, list] = {k: [] for k in LABELS}
    for p, (cx, cy, bw, bh) in zip(probs, boxes):
        cls = int(p.argmax())
        if p[cls] < threshold:
            continue
        box = [(cx - bw / 2) * w / scale, (cy - bh / 2) * h / scale, (cx + bw / 2) * w / scale, (cy + bh / 2) * h / scale]
        found[names[cls]].append((box, float(p[cls])))
    return found


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(items: list, threshold: float = 0.5) -> list:
    kept = []
    for box, score in sorted(items, key=lambda x: -x[1]):
        if all(_iou(box, k[0]) < threshold for k in kept):
            kept.append((box, score))
    return kept


def structure_scores(predicted: dict, label: dict, iou: float = 0.5) -> dict:
    """Detection precision/recall for rows, columns and spanning cells against the drawn truth."""
    out = {}
    for name, key in (("row", "rows"), ("column", "columns"), ("spanning", "spanning")):
        gold = label[key]
        pred = [b for b, _ in nms(predicted[name])]
        matched, used = 0, set()
        for g in gold:
            best = max(((i, _iou(g, p)) for i, p in enumerate(pred) if i not in used), key=lambda x: x[1], default=(None, 0))
            if best[0] is not None and best[1] >= iou:
                matched += 1
                used.add(best[0])
        out[name] = {"precision": matched / len(pred) if pred else 0.0, "recall": matched / len(gold) if gold else 1.0}
    return out


# ---------------------------------------------------------------------------------------------
# The table detector: where the tables are on the page. Microsoft's, trained on tables in papers,
# misses timetables whose cells are merged across half the page, and boxes the faculty table
# instead. Fine-tuned here on whole drawn pages, every table's box known.

DETECTOR = "microsoft/table-transformer-detection"
DETECTOR_FINETUNED = config.MODELS / "timetable" / "tatr-detector"


class PageDataset:
    def __init__(self, folder: Path, train: bool, seed: int = config.SEED) -> None:
        self.images = sorted((folder / "images").glob("*.jpg"))
        self.folder, self.train, self.rng = folder, train, random.Random(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import torch

        path = self.images[i]
        label = json.loads((self.folder / "labels" / f"{path.stem}.json").read_text())
        image = Image.open(path).convert("RGB")
        boxes = np.array([label["table"]] + label.get("other_tables", []), dtype=np.float32)
        longest = self.rng.choice([700, 800, 900]) if self.train else 800
        tensor, scale = normalise(image, longest)
        boxes = boxes * scale
        h, w = tensor.shape[1:]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return tensor, torch.tensor(boxes), torch.zeros(len(boxes), dtype=torch.long)


def train_detector(folder: Path, out: Path = DETECTOR_FINETUNED, epochs: int = 4, batch_size: int = 4,
                   seed: int = config.SEED, log=None) -> Path:
    import torch
    from torch.utils.data import DataLoader
    from transformers import TableTransformerForObjectDetection

    config.seed_everything(seed)
    model = TableTransformerForObjectDetection.from_pretrained(DETECTOR).to(config.device())
    model.train()
    loader = DataLoader(PageDataset(folder, True, seed), batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": rest, "lr": 5e-5}, {"params": backbone, "lr": 1e-5}], weight_decay=1e-4)
    steps = epochs * len(loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / steps))
    device = config.device()
    for epoch in range(epochs):
        total, n, started = 0.0, 0, time.time()
        for pixels, mask, labels in loader:
            labels = [{k: v.to(device) for k, v in label.items()} for label in labels]
            loss = model(pixel_values=pixels.to(device), pixel_mask=mask.to(device), labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            schedule.step()
            total += float(loss.detach())
            n += 1
        print(f"    detector epoch {epoch + 1}/{epochs}: loss {total / max(1, n):.4f} ({time.time() - started:.0f}s)")
        if log:
            log({"detector_train_loss": total / max(1, n)}, step=epoch)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    return out
