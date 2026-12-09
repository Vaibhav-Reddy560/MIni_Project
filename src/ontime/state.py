"""What the student has told the project, kept on this machine between runs.

* **schedule** — the weekly sessions read off a timetable photo (module 1), once they've said "use
  this as my weekly schedule";
* **inbox** — their mail, fetched from their own mailboxes (or a mailbox file) and read by module 2,
  one part per source;
* **accounts** — which mailboxes to fetch from (a college and a personal one, say): address and
  server only. Passwords live in the macOS Keychain (or an environment variable), never in a file or
  a log.

Everything here is under data/interim/app_state/, which version control ignores.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import pandas as pd

from . import config

FOLDER = config.INTERIM / "app_state"


def _write(name: str, value: dict) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / name).write_text(json.dumps(value, indent=1, default=str))


def _read(name: str) -> dict | None:
    path = FOLDER / name
    return json.loads(path.read_text()) if path.exists() else None


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# Schedule -------------------------------------------------------------------------------------


def save_schedule(sessions: list[dict], source: str) -> None:
    keep = [{k: s.get(k) for k in ("weekday", "start", "end", "subject", "room")} for s in sessions]
    _write("schedule.json", {"sessions": keep, "source": source, "saved_at": now()})


def schedule() -> tuple[list[dict], str] | None:
    saved = _read("schedule.json")
    if not saved or not saved.get("sessions"):
        return None
    return saved["sessions"], f"{saved['source']} (saved {saved['saved_at'][:10]})"


def forget_schedule() -> None:
    (FOLDER / "schedule.json").unlink(missing_ok=True)


# Inbox ----------------------------------------------------------------------------------------
# One part per source — each connected mailbox, a mailbox file, PathOS's backup — so fetching one
# mailbox never throws away another's mail. Read back, the parts are one inbox.

PARTS = FOLDER / "inbox"
PATHOS_KEY = "pathos-backup"


def _slug(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")


def save_inbox(frame: pd.DataFrame, source: str, key: str | None = None) -> None:
    """Keeps `frame` as the inbox part for `key` (the mailbox address, file name, or PATHOS_KEY)."""
    PARTS.mkdir(parents=True, exist_ok=True)
    key = key or source
    keep = frame.drop(columns=[c for c in ("spans",) if c in frame], errors="ignore").copy()
    if "when" in keep:
        keep["when"] = pd.to_datetime(keep["when"], utc=True).dt.tz_convert(config.TIMEZONE)
    keep.to_parquet(PARTS / f"{_slug(key)}.parquet", index=False)
    (PARTS / f"{_slug(key)}.json").write_text(json.dumps({"key": key, "source": source, "fetched_at": now(),
                                                          "mails": int(len(frame))}, indent=1))


def forget_inbox(key: str) -> None:
    for suffix in (".parquet", ".json"):
        (PARTS / f"{_slug(key)}{suffix}").unlink(missing_ok=True)


def _migrate() -> None:
    """An inbox saved by an earlier version (one file for one source) becomes that source's part."""
    old, meta = FOLDER / "inbox.parquet", _read("inbox.json")
    if not old.exists() or meta is None:
        return
    source = meta.get("source", "")
    found = re.search(r"mailbox \(([^)]+)\)", source)
    key = found.group(1) if found else PATHOS_KEY if "pathos" in source.lower() else source
    PARTS.mkdir(parents=True, exist_ok=True)
    old.rename(PARTS / f"{_slug(key)}.parquet")
    (PARTS / f"{_slug(key)}.json").write_text(json.dumps(
        {"key": key, "source": "PathOS backup" if key == PATHOS_KEY else source, "fetched_at": meta.get("fetched_at", now()),
         "mails": meta.get("mails", 0)}, indent=1))
    (FOLDER / "inbox.json").unlink(missing_ok=True)


def inbox_parts() -> list[tuple[pd.DataFrame, dict]]:
    _migrate()
    out = []
    for meta_path in sorted(PARTS.glob("*.json")) if PARTS.exists() else []:
        table = meta_path.with_suffix(".parquet")
        if table.exists():
            frame = pd.read_parquet(table)
            if "when" in frame:
                frame["when"] = frame["when"].map(lambda t: None if pd.isna(t) else pd.Timestamp(t))
            out.append((frame, json.loads(meta_path.read_text())))
    return out


def inbox() -> tuple[pd.DataFrame, dict] | None:
    """Every part as one inbox. PathOS's backup holds the same mail as the live mailboxes (older, and
    only as one-line summaries), so it counts only while nothing fresher has been fetched."""
    parts = inbox_parts()
    live = [(f, m) for f, m in parts if m["key"] != PATHOS_KEY]
    parts = live or parts
    if not parts:
        return None
    frame = pd.concat([f for f, _ in parts], ignore_index=True)
    if "id" in frame:
        frame = frame.drop_duplicates("id")
    if {"sender_name", "subject", "received_at"} <= set(frame.columns):
        # The same notice sent twice, or to both mailboxes: one mail.
        day = pd.to_datetime(frame["received_at"], utc=True).dt.floor("D")
        frame = frame[~pd.DataFrame({"s": frame["sender_name"].astype(str).str.lower(),
                                     "t": frame["subject"].astype(str).str.lower().str.strip(), "d": day}).duplicated()]
    frame = frame.sort_values("received_at").reset_index(drop=True)
    meta = {"source": "; ".join(m["source"] for _, m in parts), "fetched_at": max(m["fetched_at"] for _, m in parts),
            "mails": int(len(frame)), "parts": [m for _, m in parts]}
    return frame, meta


# Mail accounts (no passwords) -----------------------------------------------------------------


def accounts() -> list[dict]:
    saved = _read("accounts.json")
    if saved is not None:
        return saved["accounts"]
    old = _read("account.json")              # the one-account file of earlier versions
    return [old] if old else []


def add_account(address: str, host: str) -> None:
    keep = [a for a in accounts() if a["address"].lower() != address.lower()]
    _write("accounts.json", {"accounts": keep + [{"address": address, "host": host}]})
    (FOLDER / "account.json").unlink(missing_ok=True)


def remove_account(address: str) -> None:
    _write("accounts.json", {"accounts": [a for a in accounts() if a["address"].lower() != address.lower()]})
    (FOLDER / "account.json").unlink(missing_ok=True)


def account(address: str | None = None) -> dict | None:
    found = accounts()
    if address:
        return next((a for a in found if a["address"].lower() == address.lower()), None)
    return found[0] if found else None
