"""Labelling real mail in the terminal, so the real-mail test is checked by the person whose mail it is.

Each mail is shown as the models see it — sender, subject and PathOS's one-line summary — and without
any proposed answer, so neither a draft label nor a model's guess can steer the choice. Mail with a
draft label comes first (to confirm or correct it), then a random sample of the rest: random, not
"most uncertain", because a test chosen by the model's own doubt would no longer be a fair test.
Every answer is saved at once to labels/mail_kinds.csv with labeller "student"; a draft for the same
mail stays in the file for the record but no longer counts.
"""
from __future__ import annotations

import sys
import textwrap
import time

import pandas as pd

from .. import config
from ..data.pathos import PathOSExport
from . import data

KEYS = {"e": "event", "t": "task", "u": "update", "i": "ignore"}
MIN_SECONDS = 1.5       # an answer faster than this can't have come from reading the mail

GUIDE = """
Which kind of mail is it? One key, then Enter.

  e  event    something at a set time you might attend: a class, talk, exam, meeting, fest
  t  task     something you have to do or submit, usually by a date: an assignment, form, fee, registration
  u  update   news that matters to you but asks nothing of you: results, a class moved or cancelled,
              a notice, an order's or ride's status
  i  ignore   promotions, newsletters, ads, social-media and app notifications

  s  skip     not sure: leave it unlabelled        b  back   redo the previous mail
  q  quit     stop here (every answer so far is already saved)
"""


def queue(real: pd.DataFrame, n: int, seed: int = config.SEED) -> pd.DataFrame:
    """Draft-labelled mail first (oldest first), then a random sample of unlabelled mail, n in all;
    mail the student has already labelled is left out."""
    mine = real["kind_by"] == data.STUDENT
    drafts = real[real["kind"].notna() & ~mine]
    rest = real[real["kind"].isna()]
    extra = rest.sample(min(max(n - len(drafts), 0), len(rest)), random_state=seed).sort_values("received_at")
    return pd.concat([drafts, extra]).head(n)


def _save(path, message_id: str, kind: str | None) -> None:
    """Writes (or, with kind None, removes) the student's label for one mail."""
    frame = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["messageID", "kind", "labeller", "note"])
    frame = frame[~((frame["messageID"] == message_id) & (frame["labeller"] == data.STUDENT))]
    if kind:
        frame = pd.concat([frame, pd.DataFrame([{"messageID": message_id, "kind": kind, "labeller": data.STUDENT, "note": ""}])])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _show(row: pd.Series, position: int, total: int) -> None:
    when = pd.Timestamp(row["received_at"]).strftime("%a %d %b %Y, %H:%M")
    print(f"\n─── {position} of {total} ─── {when}")
    one_line = lambda value: " ".join(str(value).split())       # subjects can carry line breaks
    print(f"From:    {one_line(row['sender_name'])} <{row['sender_address']}>")
    print(f"Subject: {one_line(row['subject'])}")
    summary = " ".join(str(row["body"]).split())
    if summary:
        print(textwrap.fill(summary, width=100, initial_indent="Summary: ", subsequent_indent="         "))


def _ask() -> tuple[str, float]:
    """One answer, and how long after the mail appeared it came. Anything typed or pasted before the
    mail appeared is thrown away, so a block of keys can't answer several mails at once."""
    if sys.stdin.isatty():
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    shown = time.monotonic()
    try:
        key = input("Kind [e/t/u/i, s skip, b back, q quit]: ").strip().lower()[:1]
    except EOFError:
        key = "q"
    return key, time.monotonic() - shown


def run(export: PathOSExport, n: int = 100, seed: int = config.SEED) -> dict:
    path = config.LABELS / "mail_kinds.csv"
    real = data.from_export(export, path)
    todo = queue(real, n, seed)
    already = int((real["kind_by"] == data.STUDENT).sum())
    print(f"{len(todo)} mails to label ({already} already labelled by you).")
    print(GUIDE)
    answered: list[str] = []
    i = 0
    while i < len(todo):
        row = todo.iloc[i]
        _show(row, i + 1, len(todo))
        key, seconds = _ask()
        if key in KEYS and seconds < MIN_SECONDS:
            print("Too quick: read the mail above, then answer.")
            continue
        if key == "q":
            break
        if key == "b":
            if i > 0:
                i -= 1
                _save(path, todo.iloc[i]["id"], None)
                if todo.iloc[i]["id"] in answered:
                    answered.remove(todo.iloc[i]["id"])
            continue
        if key == "s":
            i += 1
            continue
        if key not in KEYS:
            print("Please press e, t, u or i (or s, b, q).")
            continue
        _save(path, row["id"], KEYS[key])
        answered.append(row["id"])
        i += 1
    mine = data.from_export(export, path)
    mine = mine[mine["kind_by"] == data.STUDENT]
    total = int(len(mine))
    print(f"\nSaved {len(answered)} labels this time; {total} real mails are labelled by you in all: "
          + ", ".join(f"{(mine['kind'] == k).sum()} {k}" for k in KEYS.values()) + ".")
    return {"this_time": len(answered), "total_by_student": total}
