"""Mail as one table, whether it comes from a PathOS export or the synthetic inbox.

Columns: id, received_at, sender_name, sender_address, sender_domain, subject, body, text, kind
(the gold label, where known), act (1 added / 0 dismissed / NaN undecided), app_kind (what PathOS
proposed), used_ai, source. A real export keeps only PathOS's one-line summary of each mail, so
there `body` is that summary.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .. import config
from ..data.pathos import PathOSExport
from . import synth

KINDS = ["event", "task", "update", "ignore"]


def sender_domain(address: str) -> str:
    domain = str(address).lower().split("@")[-1]
    return re.sub(r"^(?:mail|email|news|noreply|no-reply|notifications?|alerts?)\.", "", domain)


STUDENT = "student"          # a label the student gave with `ontime label-mail`
ASSISTANT = "assistant"      # a label an AI assistant gave, blind, from the written definitions
DRAFT = "draft"              # an early proposal, never checked
_RANK = {DRAFT: 0, ASSISTANT: 1, STUDENT: 2}


def labels(path=None) -> pd.DataFrame:
    """The real mail's kind labels (labels/mail_kinds.csv): messageID, kind, labeller, note. Where a
    mail has more than one label, the student's wins over the assistant's, which wins over a draft."""
    path = path or config.LABELS / "mail_kinds.csv"
    if not path.exists():
        return pd.DataFrame(columns=["messageID", "kind", "labeller", "note"])
    frame = pd.read_csv(path, dtype=str).fillna({"labeller": DRAFT, "note": ""})
    frame["_rank"] = frame["labeller"].map(_RANK).fillna(0).astype(int)
    frame = frame.sort_values("_rank", kind="stable").drop_duplicates("messageID", keep="last")
    return frame.drop(columns="_rank").reset_index(drop=True)


def from_export(export: PathOSExport, labels_path=None) -> pd.DataFrame:
    mail = export.mail
    if not len(mail):
        return pd.DataFrame()
    gold = labels(labels_path).set_index("messageID")
    status = mail["statusRaw"].map({"added": 1, "dismissed": 0}).astype(float)
    frame = pd.DataFrame({
        "id": mail["messageID"], "received_at": pd.to_datetime(mail["receivedAt"]),
        "sender_name": mail["senderName"], "sender_address": mail["senderAddress"],
        "subject": mail["subject"].fillna(""), "body": mail["summary"].fillna(""),
        "kind": mail["messageID"].map(gold["kind"]), "kind_by": mail["messageID"].map(gold["labeller"]),
        "act": status, "app_kind": mail["kindRaw"], "used_ai": mail["usedAI"], "source": "pathos",
    })
    return _finish(frame)


def from_synthetic(n: int = 3000, seed: int = config.SEED, summary_share: float = 0.4, start=None, end=None) -> pd.DataFrame:
    """The synthetic inbox. A share of bodies are cut to one sentence of at most 160 characters, the
    way PathOS's summaries are, so models learn to read both."""
    dates = {k: v for k, v in (("start", start), ("end", end)) if v is not None}
    frame = synth.generate(n, seed=seed, **dates)
    rng = np.random.default_rng(seed)
    short = rng.random(len(frame)) < summary_share
    # PathOS's summaries say what the mail is about, so the cut skips greetings ("Hi Vaibhav,").
    content = frame["body"].str.replace(r"^(?:(?:Hi|Hello|Dear)[^\n]{0,30},?\n)+", "", regex=True)
    first_sentence = content.str.split(r"(?<=[.!?])\s|\n", n=1, regex=True).str[0].str[:160]
    frame["full_body"] = frame["body"]
    frame.loc[short, "body"] = first_sentence[short]
    frame["shortened"] = short
    # Spans were measured on subject + "\n" + full body. A cut that dropped a greeting moves every
    # body span left by the greeting's length; a span is kept only if exactly the same text is at
    # its new place (an earlier version kept them unmoved, teaching the tagger to start mid-word).
    greeting = frame["full_body"].str.len() - content.str.len()
    realigned = []
    for spans, subject, full, body, cut, shift in zip(frame["spans"], frame["subject"], frame["full_body"], frame["body"],
                                                      short, greeting):
        before, after = subject + "\n" + full, subject + "\n" + body
        body_start = len(subject) + 1
        kept = []
        for a, b, kind in spans:
            na, nb = (a - shift, b - shift) if cut and a >= body_start else (a, b)
            if 0 <= na < nb <= len(after) and after[na:nb] == before[a:b]:
                kept.append((na, nb, kind))
        realigned.append(kept)
    frame["spans"] = realigned
    # A cut body can lose the date or time: then there's nothing to find, so no answer to expect.
    has = lambda kind: frame["spans"].map(lambda spans: any(t == kind for _, _, t in spans))  # noqa: E731
    frame.loc[~has("DATE"), "true_date"] = None
    frame.loc[~has("TIME"), "true_time"] = None
    frame["source"] = "synthetic"
    frame["used_ai"] = True
    return _finish(frame)


def _finish(frame: pd.DataFrame) -> pd.DataFrame:
    frame["sender_domain"] = frame["sender_address"].map(sender_domain)
    frame["text"] = frame["subject"] + "\n" + frame["body"]
    frame["model_text"] = "[" + frame["sender_name"].astype(str) + " | " + frame["sender_domain"] + "] " + frame["text"]
    return frame.sort_values("received_at").reset_index(drop=True)


def synthetic_split(frame: pd.DataFrame, val_share: float = 0.1):
    """Test on mail written from templates held out of training (new wording, not just new values);
    train and validate on the rest, validation being the latest slice."""
    test = frame[frame["held_out"]].copy()
    rest = frame[~frame["held_out"]].sort_values("received_at")
    cut = int(len(rest) * (1 - val_share))
    return rest.iloc[:cut].copy(), rest.iloc[cut:].copy(), test


def time_split(frame: pd.DataFrame, test_share: float = 0.25, val_share: float = 0.1):
    """Train on earlier mail, validate and test on later mail."""
    frame = frame.sort_values("received_at").reset_index(drop=True)
    n = len(frame)
    a, b = int(n * (1 - test_share - val_share)), int(n * (1 - test_share))
    return frame.iloc[:a].copy(), frame.iloc[a:b].copy(), frame.iloc[b:].copy()


def sender_history(frame: pd.DataFrame) -> pd.Series:
    """How often this sender's earlier mail was added — before each mail, never after."""
    rate = np.full(len(frame), np.nan)
    seen: dict[str, list[float]] = {}
    for i, (domain, act) in enumerate(zip(frame["sender_domain"], frame["act"])):
        past = seen.get(domain)
        if past:
            rate[i] = float(np.mean(past))
        if not np.isnan(act):
            seen.setdefault(domain, []).append(float(act))
    return pd.Series(rate, index=frame.index)


def validation(path=None) -> pd.DataFrame:
    """Hand-written validation mail (labels/mail_validation.csv): written independently of the real
    test mail, used to diagnose errors and choose settings, so the real mail stays an untouched test."""
    path = path or config.LABELS / "mail_validation.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame["id"] = [f"val-{i}" for i in range(len(frame))]
    frame["received_at"] = pd.to_datetime(frame["received"]).dt.tz_localize(config.TIMEZONE)
    frame["act"], frame["app_kind"], frame["source"] = np.nan, None, "validation"
    return _finish(frame)
