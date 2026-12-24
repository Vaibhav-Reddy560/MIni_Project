"""The details in a mail: its date, time, place and course.

A token-labelling model (BIO tags over cased DistilBERT) trained on the synthetic inbox, where every
span is known exactly; the baseline is extraction by rule (`rules.extract`). Judged two ways on mail
written from held-out templates: span F1 per type, and whether each field comes out right once
normalised ("this Friday, 2 pm" → the actual date and 14:00).
"""
from __future__ import annotations

import math
import re
import time

import numpy as np
import pandas as pd

from .. import config
from . import dates, rules

TYPES = ["DATE", "TIME", "PLACE", "COURSE"]
LABELS = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]
EXTRACT_NAME = "distilbert-base-cased"


class Extractor:
    def __init__(self, name: str = EXTRACT_NAME, max_length: int = 160) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.name, self.max_length = name, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
        self.device = config.device()
        self.model.to(self.device)
        self._torch = torch

    def _encode(self, texts: list[str], spans: list[list] | None = None):
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding=True, return_offsets_mapping=True,
                             return_tensors="pt")
        if spans is None:
            return enc, None
        labels = np.full(enc["input_ids"].shape, -100)
        for row, (offsets, row_spans) in enumerate(zip(enc["offset_mapping"].tolist(), spans)):
            for col, (a, b) in enumerate(offsets):
                if a == b:
                    continue
                labels[row, col] = 0
                for s, e, kind in row_spans:
                    if a >= s and b <= e:
                        labels[row, col] = LABELS.index(("B-" if a == s else "I-") + kind)
                        break
        return enc, self._torch.tensor(labels)

    def fit(self, frame: pd.DataFrame, epochs: int = 3, batch_size: int = 16, lr: float = 5e-5, seed: int = config.SEED):
        torch = self._torch
        torch.manual_seed(seed)
        texts, spans = frame["text"].tolist(), frame["spans"].tolist()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(texts) / batch_size)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
        rng = np.random.default_rng(seed)
        self.model.train()
        for epoch in range(epochs):
            order = rng.permutation(len(texts))
            total, started = 0.0, time.time()
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                enc, labels = self._encode([texts[j] for j in idx], [spans[j] for j in idx])
                out = self.model(input_ids=enc["input_ids"].to(self.device), attention_mask=enc["attention_mask"].to(self.device),
                                 labels=labels.to(self.device))
                optimizer.zero_grad()
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                total += float(out.loss)
            print(f"    epoch {epoch + 1}/{epochs}: loss {total / math.ceil(len(texts) / batch_size):.4f} ({time.time() - started:.0f}s)")
        return self

    def spans(self, texts: list[str], batch_size: int = 32) -> list[list[tuple[int, int, str]]]:
        torch = self._torch
        self.model.eval()
        found = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc, _ = self._encode(batch)
                logits = self.model(input_ids=enc["input_ids"].to(self.device), attention_mask=enc["attention_mask"].to(self.device)).logits
                preds = logits.argmax(-1).cpu().numpy()
                for text, offsets, row in zip(batch, enc["offset_mapping"].tolist(), preds):
                    found.append(snap(text, _decode(offsets, row)))
        return found

    def details(self, text: str, received) -> dict:
        """Normalised fields for one mail, as the weekly plan uses them."""
        return fields_from_spans(text, self.spans([text])[0], pd.Timestamp(received).date())

    def save(self, folder=None):
        folder = folder or config.MODELS / "mail" / "extractor"
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        return folder

    @classmethod
    def load(cls, folder=None) -> "Extractor":
        folder = folder or config.MODELS / "mail" / "extractor"
        return cls(str(folder))


def snap(text: str, spans) -> list[tuple[int, int, str]]:
    """Spans widened to whole words: a tag that starts or stops inside a word ("nar Hall",
    "Learning" of "Deep Learning" aside) is still pointing at that word."""
    out = []
    for a, b, kind in spans:
        while a > 0 and text[a - 1].isalnum():
            a -= 1
        while b < len(text) and text[b].isalnum():
            b += 1
        if out and out[-1][2] == kind and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(b, out[-1][1]), kind)
        else:
            out.append((a, b, kind))
    return out


def _decode(offsets, labels) -> list[tuple[int, int, str]]:
    spans, current = [], None
    for (a, b), label_id in zip(offsets, labels):
        if a == b:
            continue
        label = LABELS[label_id]
        if label == "O":
            if current:
                spans.append(tuple(current))
                current = None
            continue
        prefix, kind = label.split("-")
        if current and kind == current[2] and (prefix == "I" or a <= current[1] + 1):
            current[1] = b
        else:
            if current:
                spans.append(tuple(current))
            current = [a, b, kind]
    if current:
        spans.append(tuple(current))
    return spans


CITY = re.compile(r"(?i)^(?:bangalore|bengaluru)(?:,?\s*(?:karnataka|india))?$|^(?:india|online|virtual|zoom|google meet)$")


def venue(text: str, a: int, b: int) -> str | None:
    """A place span as a place to go. A bare city ("Bangalore" out of "IIM Bangalore") takes the
    capitalised words just before it; a city or "online" alone isn't somewhere to travel to."""
    value = text[a:b].strip()
    if not CITY.match(value):
        return value
    before = re.search(r"((?:\b[A-Z][A-Za-z.&'-]*\s+){1,3})$", text[:a])
    if before:
        return (before.group(1) + value).strip()
    return None


def fields_from_spans(text: str, spans, received) -> dict:
    out = {"date": None, "time": None, "place": None, "course": None}
    # A mail that names a calendar day anywhere means that day: "CIE-2 on Monday … Monday, 4 January"
    # is the 4th, even though the bare "Monday" comes first.
    phrases = [text[a:b].strip() for a, b, kind in spans if kind == "DATE"]
    for phrase in sorted(phrases, key=lambda p: not dates.is_explicit(p)):
        out["date"] = dates.parse_date(phrase, received)
        if out["date"] is not None:
            break
    for a, b, kind in spans:
        value = text[a:b].strip()
        if kind == "DATE":
            continue
        elif kind == "TIME" and out["time"] is None:
            out["time"] = dates.parse_time(value)
        elif kind == "PLACE" and out["place"] is None:
            out["place"] = venue(text, a, b)
        elif kind == "COURSE" and out["course"] is None:
            out["course"] = value
    return out


def span_f1(gold: list[list], predicted: list[list]) -> dict:
    """Exact-match span F1 per type and overall."""
    results = {}
    for kind in TYPES + ["ALL"]:
        tp = fp = fn = 0
        for g, p in zip(gold, predicted):
            gs = {(a, b) for a, b, t in g if kind in ("ALL", t)}
            ps = {(a, b) for a, b, t in p if kind in ("ALL", t)}
            tp += len(gs & ps)
            fp += len(ps - gs)
            fn += len(gs - ps)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        results[kind] = {"precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    return results


def field_accuracy(frame: pd.DataFrame, fields: list[dict]) -> dict:
    """How often each field comes out right, on mail that has one."""
    result = {}
    has_date = frame["true_date"].notna().to_numpy()
    result["date"] = float(np.mean([f["date"] == d for f, d, h in zip(fields, frame["true_date"], has_date) if h])) if has_date.any() else None
    has_time = frame["true_time"].notna().to_numpy()
    result["time"] = float(np.mean([f["time"] == t for f, t, h in zip(fields, frame["true_time"], has_time) if h])) if has_time.any() else None
    for kind in ("PLACE", "COURSE"):
        golds = [{frame_text[a:b].strip() for a, b, t in spans if t == kind} for frame_text, spans in zip(frame["text"], frame["spans"])]
        pairs = [(f[kind.lower()], g) for f, g in zip(fields, golds) if g]
        result[kind.lower()] = float(np.mean([p in g for p, g in pairs])) if pairs else None
    return result


def rule_fields(frame: pd.DataFrame) -> list[dict]:
    return [rules.extract(t, pd.Timestamp(r).to_pydatetime()) for t, r in zip(frame["text"], frame["received_at"])]
