"""The student's own mail, fetched read-only and read by module 2.

Three ways in, so the project works whatever the college allows:

* **IMAP** — the mailbox itself (Gmail: imap.gmail.com with an app password). The folder is opened
  read-only and messages fetched with BODY.PEEK, so nothing is marked read, moved or changed.
* **A mailbox file** — an .mbox (Google Takeout exports Gmail as one) or a folder of .eml files.
* **PathOS's export** — the mail PathOS already read on the phone (one-line summaries only).

The password is kept in the macOS Keychain (service "ontime-mail") or read from ONTIME_MAIL_PASSWORD;
it is never written to a file or printed.
"""
from __future__ import annotations

import email
import email.policy
import hashlib
import html
import imaplib
import mailbox
import os
import re
from datetime import datetime, timedelta
from email.header import decode_header, make_header
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, state
from . import data

KEYCHAIN_SERVICE = "ontime-mail"
GMAIL = "imap.gmail.com"
BODY_LIMIT = 1500           # characters of cleaned body kept; the models read the first ~128 tokens


class MailError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------
# Credentials


def host_for(address: str) -> str:
    domain = address.lower().split("@")[-1]
    return {"gmail.com": GMAIL, "googlemail.com": GMAIL, "outlook.com": "outlook.office365.com",
            "hotmail.com": "outlook.office365.com", "yahoo.com": "imap.mail.yahoo.com",
            "icloud.com": "imap.mail.me.com"}.get(domain, GMAIL)      # Google Workspace colleges use Gmail


def _password(address: str) -> str | None:
    if os.environ.get("ONTIME_MAIL_PASSWORD"):
        return os.environ["ONTIME_MAIL_PASSWORD"]
    try:
        import keyring

        return keyring.get_password(KEYCHAIN_SERVICE, address)
    except Exception:
        return None


def connect(address: str, password: str, host: str | None = None) -> str:
    """Checks the login works, then remembers the account (address in a file, password in the Keychain)."""
    host = host or host_for(address)
    with _login(address, password, host) as box:
        status, _ = box.select("INBOX", readonly=True)
        if status != "OK":
            raise MailError("Logged in, but the inbox couldn't be opened.")
    import keyring

    keyring.set_password(KEYCHAIN_SERVICE, address, password)
    state.add_account(address, host)
    return host


def forget(address: str) -> None:
    try:
        import keyring

        keyring.delete_password(KEYCHAIN_SERVICE, address)
    except Exception:
        pass
    state.remove_account(address)
    state.forget_inbox(address)


class _login:
    def __init__(self, address: str, password: str, host: str):
        self.address, self.password, self.host = address, password, host

    def __enter__(self) -> imaplib.IMAP4_SSL:
        try:
            self.box = imaplib.IMAP4_SSL(self.host, timeout=30)
            self.box.login(self.address, self.password)
        except imaplib.IMAP4.error as error:
            message = str(error)
            if "Application-specific password" in message or "AUTHENTICATIONFAILED" in message or "Invalid credentials" in message:
                raise MailError("The server refused the login. Gmail needs an app password (Google Account → Security → "
                                "App passwords), not your usual password; a college account may not allow them.") from None
            raise MailError(f"The server refused the login ({message[:120]}).") from None
        except OSError as error:
            raise MailError(f"Couldn't reach {self.host} ({error}).") from None
        return self.box

    def __exit__(self, *exc):
        try:
            self.box.logout()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------
# Fetching


def fetch_imap(address: str | None = None, days: int = 14, limit: int = 500, folder: str = "INBOX") -> pd.DataFrame:
    """The newest mail of the last `days` days from one mailbox (the first connected if none is named), read-only."""
    account = state.account(address) or {}
    address = address or account.get("address")
    if not address:
        raise MailError("No mailbox connected yet.")
    password = _password(address)
    if not password:
        raise MailError(f"No password saved for {address}; connect the mailbox again.")
    host = account.get("host") or host_for(address)
    since = (datetime.now() - timedelta(days=days)).strftime("%d-%b-%Y")
    messages = []
    with _login(address, password, host) as box:
        status, _ = box.select(f'"{folder}"', readonly=True)
        if status != "OK":
            raise MailError(f"Couldn't open {folder}.")
        status, found = box.search(None, "SINCE", since)
        ids = found[0].split()[-limit:] if status == "OK" and found and found[0] else []
        for i in range(0, len(ids), 40):
            status, parts = box.fetch(b",".join(ids[i:i + 40]), "(BODY.PEEK[])")
            if status != "OK":
                continue
            messages += [part[1] for part in parts if isinstance(part, tuple)]
    frame = frame_from_messages([email.message_from_bytes(m, policy=email.policy.default) for m in messages],
                                source=f"mailbox ({address})")
    if len(frame):
        frame["account"] = address
    return frame


def from_mailbox_file(path: Path, days: int | None = None, limit: int | None = None) -> pd.DataFrame:
    """An .mbox file (e.g. Google Takeout's Gmail export) or a folder of .eml files."""
    path = Path(path)
    if path.is_dir():
        messages = [email.message_from_bytes(p.read_bytes(), policy=email.policy.default) for p in sorted(path.glob("*.eml"))]
    else:
        box = mailbox.mbox(path, factory=lambda f: email.message_from_binary_file(f, policy=email.policy.default))
        messages = list(box)
    frame = frame_from_messages(messages, source=f"mailbox file ({path.name})")
    if days is not None and len(frame):
        frame = frame[frame["received_at"] >= pd.Timestamp.now(tz=config.TIMEZONE) - pd.Timedelta(days=days)]
    if limit is not None:
        frame = frame.tail(limit)
    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Parsing


def _header(message, name: str) -> str:
    value = message.get(name, "")
    try:
        return str(make_header(decode_header(str(value)))).strip()
    except Exception:
        return str(value).strip()


def _text_part(message) -> str:
    plain, markup = None, None
    for part in (message.walk() if message.is_multipart() else [message]):
        if part.get_content_maintype() == "multipart" or part.get_filename():
            continue
        kind = part.get_content_type()
        try:
            content = part.get_content()
        except Exception:
            payload = part.get_payload(decode=True) or b""
            content = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        if not isinstance(content, str):
            continue
        if kind == "text/plain" and plain is None:
            plain = content
        elif kind == "text/html" and markup is None:
            markup = content
    if plain and plain.strip():
        return plain
    return strip_html(markup or "")


def strip_html(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d|table)>", "\n", markup)
    return html.unescape(re.sub(r"<[^>]+>", " ", markup))


NOISE = re.compile(r"(?im)^.*(unsubscribe|view (this |it )?(e-?mail |mail |message )?(online|in (your |a )?browser)|"
                   r"manage (your )?(email )?preferences|you are receiving this|you received this|privacy policy|"
                   r"all rights reserved|do not reply to this|"
                   # a sender's postal address in the footer ("Google LLC, 1600 Amphitheatre Parkway, Mountain View, CA 94043")
                   r"\b(?:LLC|Inc\.?|Pvt\.? Ltd\.?|Private Limited)\b.*\d|\b[A-Z]{2} \d{5}(?:-\d{4})?\b|"
                   r"\d{3,6}\s+\w+(?:\s\w+)?\s+(?:Parkway|Street|St\.|Avenue|Ave\.|Road|Blvd)\b.*,).*$")


def clean_body(text: str) -> str:
    """The part of a mail a person reads: no quoted replies, signature, links or footer."""
    text = text.replace("\r", "")
    text = re.split(r"\nOn .{5,120}wrote:\n|\n-- \n|\n_{5,}\n|\nFrom: .+\nSent: ", text)[0]
    text = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith(">"))
    text = NOISE.sub("", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[​-‏⁠﻿͏­]", "", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n") if line.strip())
    return text[:BODY_LIMIT]


def frame_from_messages(messages: list, source: str) -> pd.DataFrame:
    rows, seen = [], set()
    for message in messages:
        if message is None:
            continue
        message_id = _header(message, "Message-ID") or hashlib.sha1(str(message.get("Date", "")).encode()
                                                                     + _header(message, "Subject").encode()).hexdigest()
        if message_id in seen:
            continue
        seen.add(message_id)
        name, address = (getaddresses([_header(message, "From")]) or [("", "")])[0]
        try:
            received = pd.Timestamp(parsedate_to_datetime(_header(message, "Date")))
            received = received.tz_localize(config.TIMEZONE) if received.tzinfo is None else received.tz_convert(config.TIMEZONE)
        except Exception:
            continue
        rows.append({"id": message_id, "received_at": received, "sender_name": name or address.split("@")[0],
                     "sender_address": address.lower(), "subject": _header(message, "Subject"),
                     "body": clean_body(_text_part(message))})
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["kind"], frame["act"], frame["app_kind"], frame["source"] = None, np.nan, None, source
    return data._finish(frame)


# ---------------------------------------------------------------------------------------------
# Reading it


def read(frame: pd.DataFrame, classifier=None, extractor=None) -> pd.DataFrame:
    """Each mail with its kind, the chance the student acts on it, and the date, time, place and
    course found in it."""
    from ..plan import weekly
    from .classify import Ensemble
    from .extract import Extractor

    if frame is None or not len(frame):
        return pd.DataFrame()
    classifier = classifier or Ensemble.load()
    extractor = extractor or Extractor.load()
    return weekly.mails_with_details(frame, classifier, extractor)


def label(account: str | None) -> str:
    """A mailbox's short name for the UI: College for an academic address, Personal for a mail
    service's, else its domain."""
    if not isinstance(account, str) or "@" not in account:
        return "Mail"
    domain = account.lower().split("@")[-1]
    if re.search(r"\.(ac|edu)(\.[a-z]{2})?$", domain):
        return "College"
    if domain in ("gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "yahoo.com", "icloud.com", "me.com"):
        return "Personal"
    return domain.split(".")[0].capitalize()


def refresh(path: Path | None = None, days: int = 14, limit: int = 500, classifier=None, extractor=None,
            address: str | None = None) -> tuple[pd.DataFrame, str, list[str]]:
    """Fetch and read mail, and keep it as that source's part of the inbox: a mailbox file if `path`
    is given, else every connected mailbox (or just `address`). One mailbox failing doesn't stop the
    others; its error is returned. Returns the whole inbox afterwards, its sources, and the errors."""
    errors = []
    if path is not None:
        frame = from_mailbox_file(path, days=days, limit=limit)
        if not len(frame):
            raise MailError(f"No mail in {Path(path).name}" + (f" from the last {days} days." if days else "."))
        frame["account"] = Path(path).name
        state.save_inbox(read(frame, classifier, extractor), frame["source"].iloc[0], key=f"file:{Path(path).name}")
    else:
        targets = [address] if address else [a["address"] for a in state.accounts()]
        if not targets:
            raise MailError("No mailbox connected yet.")
        for target in targets:
            try:
                frame = fetch_imap(target, days=days, limit=limit)
            except MailError as error:
                errors.append(f"{target}: {error}")
                continue
            if len(frame):
                state.save_inbox(read(frame, classifier, extractor), frame["source"].iloc[0], key=target)
            else:
                state.save_inbox(frame, f"mailbox ({target})", key=target)
        if len(errors) == len(targets):
            raise MailError("; ".join(errors))
    combined = state.inbox()
    if combined is None:
        raise MailError(f"No mail found from the last {days} days.")
    return combined[0], combined[1]["source"], errors


def from_pathos(export) -> pd.DataFrame:
    """The mail PathOS already read on the phone, as an inbox (subjects and one-line summaries)."""
    frame = data.from_export(export) if export is not None else pd.DataFrame()
    if len(frame):
        frame["source"] = "PathOS backup"
        accounts = export.mail.set_index("messageID")["account"] if "account" in export.mail else {}
        frame["account"] = frame["id"].map(accounts) if len(accounts) else None
    return frame
