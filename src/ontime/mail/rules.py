"""PathOS's mail rules, ported: the baseline the mail models have to beat.

`MailTriage.heuristic` — used when Apple Intelligence isn't available — decides from a date plus the
words that travel with one: a date and a task word → task; a date and an event word → event; a
task or event word without a date → update; otherwise ignore. Whole-word matches only, so "fest"
doesn't fire on "manifest". Dates come from Apple's detector (through Swift) when available,
else from the Python detector.
"""
from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from . import dates

TASK_WORDS = ["deadline", "due", "submit", "submission", "last date", "register by", "registration closes",
              "complete by", "pay by", "payment due", "renew", "expires", "reminder to"]
EVENT_WORDS = ["invite", "invitation", "invited", "meeting", "webinar", "conference", "workshop", "seminar",
               "session", "interview", "appointment", "event", "hackathon", "fest", "exam", "viva",
               "booking", "reservation", "check-in", "flight", "boarding", "pnr", "e-ticket", "rescheduled"]
_TASK = re.compile(r"(?i)\b(?:" + "|".join(map(re.escape, TASK_WORDS)) + r")\b")
_EVENT = re.compile(r"(?i)\b(?:" + "|".join(map(re.escape, EVENT_WORDS)) + r")\b")


def kind(has_date: bool, text: str) -> str:
    is_task, is_event = bool(_TASK.search(text)), bool(_EVENT.search(text))
    if has_date and is_task:
        return "task"
    if has_date and is_event:
        return "event"
    if is_task or is_event:
        return "update"
    return "ignore"


def classify(frame: pd.DataFrame, detector: str = "auto") -> pd.Series:
    """The rule's kind for every mail in a frame with `text` and `received_at`."""
    texts = (frame["subject"] + "\n" + frame["body"].fillna("").str[:4000]).tolist()
    received = [pd.Timestamp(r).to_pydatetime() for r in frame["received_at"]]
    use_apple = detector == "apple" or (detector == "auto" and dates.apple_available())
    if use_apple:
        found = dates.apple_first_upcoming(texts, received)
    else:
        found = [dates.first_upcoming(t, r) for t, r in zip(texts, received)]
    return pd.Series([kind(d is not None, t) for d, t in zip(found, texts)], index=frame.index)


# ---------------------------------------------------------------------------------------------
# Detail extraction by rule, the extraction model's baseline

PLACE_CUE = re.compile(r"(?i)\b(?:at|in|venue:)\s+(?:the\s+)?([A-Z][\w&,.'-]*(?:\s+(?:[A-Z0-9][\w&.'-]*|of|the|\d+(?:st|nd|rd|th)?|floor|block|room|hall)){0,5})")
COURSE_CUE = re.compile(r"(?i)\b(?:in|of|for)\s+([A-Z][A-Za-z&]+(?:\s+(?:and\s+)?[A-Z][A-Za-z&]+){1,4})")


def extract(text: str, received: datetime) -> dict:
    """Date, time, place and course by rule: the first upcoming date, the first time, the words after
    'at'/'in'/'Venue:', and a capitalised phrase after 'in'/'of'/'for'."""
    out = {"date": None, "time": None, "place": None, "course": None}
    found = dates.find_dates(text, received.date())
    upcoming = [d for _, _, d in found if d >= received.date()]
    out["date"] = upcoming[0] if upcoming else None
    out["time"] = dates.parse_time(text)
    m = PLACE_CUE.search(text)
    if m:
        candidate = m.group(1).strip(" ,.")
        if not dates.find_dates(candidate, received.date()) and not dates.parse_time(candidate):
            out["place"] = candidate
    m = COURSE_CUE.search(text)
    if m:
        out["course"] = m.group(1).strip(" ,.")
    return out
