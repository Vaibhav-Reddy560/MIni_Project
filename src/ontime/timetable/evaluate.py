"""Scoring a reading against the timetable it came from.

A session counts as read when its day, start and end are right (the *slot*), and fully read when
its subject matches too (case and punctuation aside, at least 85% similar, so "Compiler Desgin"
read off a blurry photo still counts but "CN" for "CD" doesn't). Rooms are scored on the fully read
sessions that have one.
"""
from __future__ import annotations

import difflib
import re


def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def similar(a: str | None, b: str | None, threshold: float = 0.85) -> bool:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= threshold


def _joined(sessions: list[dict]) -> list[dict]:
    """Back-to-back periods of the same subject on the same day as one session, on both sides, so a
    double period scores the same whether it is written once (as PathOS saves it) or twice."""
    out: list[dict] = []
    for s in sorted(sessions, key=lambda s: (s["weekday"], s["start"])):
        prev = next((o for o in reversed(out) if o["weekday"] == s["weekday"] and o["end"] == s["start"]
                     and _norm(o["subject"]) == _norm(s["subject"])), None)
        if prev is not None:
            prev["end"] = s["end"]
        else:
            out.append(dict(s))
    return out


def match(predicted: list[dict], gold: list[dict]) -> dict:
    predicted, gold = _joined(predicted), _joined(gold)
    used = set()
    slot_tp = full_tp = room_ok = room_n = 0
    for g in gold:
        candidates = [i for i, p in enumerate(predicted) if i not in used and p["weekday"] == g["weekday"]
                      and p["start"] == g["start"] and p["end"] == g["end"]]
        if not candidates:
            continue
        best = max(candidates, key=lambda i: difflib.SequenceMatcher(None, _norm(predicted[i]["subject"]), _norm(g["subject"])).ratio())
        used.add(best)
        slot_tp += 1
        if similar(predicted[best]["subject"], g["subject"]):
            full_tp += 1
            if g.get("room"):
                room_n += 1
                room_ok += int(_norm(predicted[best].get("room")) == _norm(g["room"]))
    return {"gold": len(gold), "predicted": len(predicted), "slot_tp": slot_tp, "full_tp": full_tp,
            "room_ok": room_ok, "room_n": room_n}


def summarise(counts: list[dict]) -> dict:
    gold = sum(c["gold"] for c in counts)
    predicted = sum(c["predicted"] for c in counts)
    out = {"timetables": len(counts), "gold_sessions": gold, "predicted_sessions": predicted}
    for name in ("slot", "full"):
        tp = sum(c[f"{name}_tp"] for c in counts)
        precision = tp / predicted if predicted else 0.0
        recall = tp / gold if gold else 0.0
        out[name] = {"precision": precision, "recall": recall,
                     "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    room_n = sum(c["room_n"] for c in counts)
    out["room_accuracy"] = sum(c["room_ok"] for c in counts) / room_n if room_n else None
    out["timetables_perfect"] = sum(1 for c in counts if c["full_tp"] == c["gold"] == c["predicted"])
    return out
