"""The demo, in PathOS's own look: my week first, then each module on its own, then how well each works.

    ontime demo            → http://127.0.0.1:7860

Everything runs on this machine. Data flows between the tabs the way it does in use: a timetable
read in "Timetable" becomes the schedule "My week" plans; mail fetched in "Mail" is the mail it reads.
"""
from __future__ import annotations

import os

# LightGBM (Homebrew's libomp), PyTorch and scikit-learn each bring their own OpenMP runtime; in one
# long-lived process with worker threads, two thread pools from different copies crash it. One
# OpenMP thread means no pools: the models here run on the GPU or are small enough not to notice.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import functools  # noqa: E402
import json
import re
from datetime import date, datetime, timedelta
from html import escape

import pandas as pd

from . import config, sources, state
from .ui import components as ui
from .ui.palette import ROLES, rgba

DAY = {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday", 6: "Friday", 7: "Saturday"}


# ---------------------------------------------------------------------------------------------
# Models and data, loaded once


@functools.lru_cache(maxsize=1)
def _table_model():
    from .timetable import reader

    return reader.TableModel.load()


@functools.lru_cache(maxsize=1)
def _mail_models():
    from .mail.classify import Ensemble
    from .mail.extract import Extractor

    return Ensemble.load(), Extractor.load()


@functools.lru_cache(maxsize=1)
def _travel():
    from .travel import features

    export, source = sources.for_travel()
    return export, source, features.build(export)


def _home_college():
    from .plan import weekly

    real = sources.real()
    export = real if real is not None and len(real.places) else _travel()[0]
    return weekly.home_and_college(export), export


def _places() -> dict[str, tuple[float, float] | None]:
    from .plan import weekly

    (_, _), export = _home_college()
    out: dict = {"College": None}
    for name, point in weekly.saved_places(export).items():
        out[name.title()] = point
    for name, point in weekly.GAZETTEER.items():
        out.setdefault(name.title().replace("Mg ", "MG ").replace("Hsr", "HSR").replace("Iisc", "IISc"), point)
    return out


def _short_way(way: str, vehicle: str | None = None) -> str:
    lower = way.lower()
    if "metro" in lower:
        for word, label in (("auto", "auto"), ("bike", "bike taxi"), ("cab", "cab"), ("bus", "bus")):
            if word in lower:
                return f"Metro + {label}"
        return "Metro + walk"
    return {"auto": "Auto", "bikeTaxi": "Bike taxi", "cab": "Cab", "walk": "Walk", "bus": "Bus"}.get(vehicle or "", way.split(" the ")[0])


def _mode_icon(way: str, vehicle: str | None) -> str:
    return "metro" if "metro" in way.lower() else ui.MODE_ICON.get(vehicle or "", "route")


def _place_name(name) -> str:
    if not isinstance(name, str) or not name or name == "College":
        return "college"
    return name if len(name) <= 22 else name.split(",")[0][:22]


def _risk_role(p: float | None) -> str | None:
    if p is None or pd.isna(p):
        return None
    return "critical" if p >= 0.3 else "attention" if p > 0.1 else "you"


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _wrap(*parts: str) -> str:
    return '<div class="po">' + "".join(parts) + "</div>"


def _failure(title: str, detail: str) -> str:
    return _wrap(ui.rows([ui.row("alert", title, detail, role="attention")]))


# ---------------------------------------------------------------------------------------------
# My week


def _source_chips(sources_: dict) -> str:
    def role(text: str, own_words: tuple[str, ...]) -> str:
        return "you" if any(w in text.lower() for w in own_words) else "attention"

    return ui.chips([
        ui.chip("Schedule: " + sources_["schedule"], role(sources_["schedule"], ("read from", "pathos schedule")), "table"),
        ui.chip("Mail: " + _short_sources(sources_["mail"]), role(sources_["mail"], ("mailbox",)), "mail"),
        ui.chip("Travel: " + sources_["travel"], role(sources_["travel"], ("real",)), "route"),
    ])


def _short_sources(text: str) -> str:
    """"mailbox (a@b); mailbox (c@d), fetched …" → "College + Personal mailboxes, fetched …"."""
    from .mail.inbox import label

    found = re.findall(r"mailbox \(([^)]+)\)", text, re.I)
    if len(found) < 2:
        return text
    tail = text.split(", fetched")[-1] if ", fetched" in text else ""
    return " + ".join(dict.fromkeys(label(a) for a in found)) + " mailboxes" + (f", fetched{tail}" if tail else "")


def week(start_text: str, mail_choice: str) -> str:
    from .plan import weekly

    try:
        start = date.fromisoformat(start_text.strip()) if start_text and start_text.strip() else date.today()
    except ValueError:
        return _failure("That date didn't read", "Write it as YYYY-MM-DD")
    classifier, extractor = _mail_models()
    w = weekly.my_week(start, 7, mail="sample" if mail_choice == "Sample inbox" else "auto",
                       classifier=classifier, extractor=extractor, travel=_travel())
    parts = [_source_chips(w.sources)]
    rows = w.rows
    if rows.empty:
        parts.append(ui.empty("calendar", "Nothing this week", "No sessions, and no dated mail for these days"))
        return _wrap(*parts)

    trips = rows[rows["kind"] == "trip"]
    from_mail = rows[rows["kind"].isin(["event", "task"])]
    parts.append(ui.tile(ui.metrics([
        ui.metric(str(rows.loc[rows["kind"] == "session", "day"].nunique()), " days", None, "At college"),
        ui.metric(str(len(from_mail)), " from mail", "world", "To do or attend"),
        ui.metric(str(int((rows["kind"] == "cancelled").sum())), " cancelled", "attention", "Changed by mail"),
        ui.metric(f"₹{trips['fare_rs'].sum():.0f}" if len(trips) else "₹0", "", None, "Travel"),
        ui.metric(f"{trips['co2_kg'].sum():.1f}" if len(trips) else "0", " kg CO₂", "world", "Emissions"),
    ])))
    now = pd.Timestamp.now(tz=config.TIMEZONE)
    for day, part in rows.groupby("day", sort=True):
        trip = part[part["kind"] == "trip"]
        trailing = f"Leave {pd.Timestamp(trip.iloc[0]['leave_by']):%H:%M}" if len(trip) else None
        parts.append(ui.section(pd.Timestamp(day).strftime("%A %-d %b"), trailing))
        items = []
        for _, r in part.iterrows():
            kind = r["kind"]
            if kind == "trip":
                risk = r.get("late_risk_usual")
                minutes = f"{r['p50_min']:.0f}–{r['p90_min']:.0f} min"
                trail_sub = f"{risk:.0%} late risk" if risk is not None and not pd.isna(risk) else minutes
                way = _short_way(r["way"], r.get("vehicle"))
                to = _place_name(r.get("destination"))
                origin = r.get("origin")
                detail = f"{way} to {to}" if origin in (None, "home") else f"{way}, {_place_name(origin)} to {to}"
                detail += " · rain" if r.get("raining") else ""
                shown_risk = risk if risk is not None and not pd.isna(risk) else None
                items.append(ui.row(_mode_icon(r["way"], r.get("vehicle")), r["title"], detail, "you",
                                    f"₹{r['fare_rs']:.0f}", _risk_role(shown_risk), trail_sub))
            elif kind == "session":
                items.append(ui.row("book", r["title"], r["detail"]))
            elif kind == "cancelled":
                items.append(ui.row("xmark", f"{r['title']} cancelled", r["detail"], "attention"))
            elif kind == "event":
                items.append(ui.row("event", r["title"], r["detail"], "attention" if r.get("clash") else "world"))
            elif kind == "task":
                soon = pd.Timestamp(r["when"]) - now < pd.Timedelta(hours=36)
                items.append(ui.row("task", r["title"], r["detail"], "attention" if soon else "world"))
            else:
                items.append(ui.row("calendar", r["title"], r["detail"], "attention"))
        parts.append(ui.rows(items))
    parts.append(ui.more([
        "Sessions come from the timetable you read and saved in Timetable; until then, PathOS's schedule.",
        "Mail is read by the fine-tuned DistilBERT: events and tasks land on their days with the date, "
        "time and place it found.",
        "A mail that cancels a class takes it off the day, matched to your subjects by name or initials, "
        "and the trip moves to the next session.",
        "A task with no date is due by that course's next session; an event that overlaps a session says so.",
        "Leave-by times come from the journey model's P90, so 9 trips in 10 arrive on time. The way is "
        "the cheapest in money and time that keeps that.",
        "Amber chips mark stand-ins (a sample inbox, a simulated semester), never your data.",
    ], "How this week was put together"))
    return _wrap(*parts)


def week_sources_html() -> str:
    schedule = state.schedule()
    saved = state.inbox()
    return _wrap(_source_chips({
        "schedule": schedule[1] if schedule else sources.weekly_sessions()[1],
        "mail": f"{saved[1]['source']}" if saved else "PathOS backup (until you connect your mailboxes)",
        "travel": sources.for_travel()[1] if (config.INTERIM / "simulated").exists() else "not trained yet",
    }))


# ---------------------------------------------------------------------------------------------
# Timetable


def read_timetable(image, compare_pathos: bool):
    from .timetable import reader

    if image is None:
        return None, _failure("No photo yet", "Add a timetable photo, or pick an example below"), []
    result = reader.read(image.convert("RGB"), _table_model(), overlay=True)
    sessions = sorted(result["sessions"], key=lambda s: (s["weekday"], s["start"]))
    flags = {(f["subject"], f["start"]): f["why"] for f in result["flags"]}
    flagged = sum(1 for s in sessions if s.get("flagged"))
    parts = [ui.tile(ui.metrics([
        ui.metric(str(len(sessions)), " sessions", None, "Read"),
        ui.metric(str(len({s["weekday"] for s in sessions})), " days", None, "Across"),
        ui.metric(str(flagged), " to check", "attention" if flagged else None, "Flagged"),
    ]))]
    if compare_pathos:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "upload.png"
            image.convert("RGB").save(path)
            try:
                pathos = reader.pathos_read([path]).get("upload.png", {"sessions": []})
                parts.append(ui.note(f"PathOS's own reader found {len(pathos['sessions'])} sessions on the same photo."))
            except RuntimeError as error:
                parts.append(ui.note(f"PathOS's reader isn't available here: {error}", "attention"))
    if result.get("structure_from"):
        parts.append(ui.note("Grid read from the table's printed lines" if result["structure_from"] == "ruling lines"
                             else "Grid read by the fine-tuned structure model (the table isn't fully ruled)"))
    if result["problems"]:
        parts.append(ui.note("; ".join(result["problems"]), "attention"))
    for weekday in sorted({s["weekday"] for s in sessions}, key=lambda d: (d - 2) % 7):
        todays = [s for s in sessions if s["weekday"] == weekday]
        parts.append(ui.section(DAY[weekday], f"{len(todays)} session{'s' if len(todays) != 1 else ''}"))
        items = []
        for s in todays:
            span = f"{_clock(s['start'])}–{_clock(s['end'])}" + (f" · {s['room']}" if s.get("room") else "")
            if s.get("flagged"):
                why = flags.get((s["subject"], s["start"]), "check it")
                items.append(ui.row("alert", s["subject"], f"{span} · {why}", "attention"))
            else:
                items.append(ui.row("book", s["subject"], span))
        parts.append(ui.rows(items))
    if not sessions:
        parts.append(ui.empty("table", "No sessions read", "Try a straighter, brighter photo of the whole table"))
    parts.append(ui.more([
        "The photo is levelled and squared up, and a fine-tuned table detector finds the table.",
        "A fully ruled table's rows, columns and merged cells come from its printed lines (a missing line "
        "is a merged cell); otherwise the fine-tuned Table Transformer finds them.",
        "Apple's Vision reads the text; each cell is read again on its own.",
        "Rows are days or times, whichever way the table runs; a merged cell is one longer session.",
        "Amber rows are worth a look: hard to read, or close to a subject seen elsewhere.",
        "In the picture: rows orange, columns blue, merged cells green, flagged cells red.",
    ]))
    return result.get("overlay"), _wrap(*parts), sessions


def save_schedule(sessions: list[dict]):
    if not sessions:
        return _failure("Nothing to save yet", "Read a timetable first")
    state.save_schedule(sessions, f"read from a photo on {date.today():%-d %b}")
    return _wrap(ui.rows([ui.row("check", f"Saved {len(sessions)} sessions as your schedule",
                                 "My week plans with them from now on", "you")]))


# ---------------------------------------------------------------------------------------------
# Mail


def mailbox_html() -> str:
    from .mail.inbox import label

    accounts = state.accounts()
    if not accounts:
        return _wrap(ui.rows([ui.row("mail", "No mailbox connected", "Connect your college and personal mail below")]))
    fetched = {m["key"].lower(): m for _, m in state.inbox_parts()}
    items = []
    for a in accounts:
        meta = fetched.get(a["address"].lower())
        detail = (f"{label(a['address'])} · read-only · {meta['mails']} mails, fetched {meta['fetched_at'][5:16].replace('T', ' ')}"
                  if meta else f"{label(a['address'])} · read-only · not fetched yet")
        items.append(ui.row("lock", a["address"], detail, "you"))
    return _wrap(ui.section("Connected mailboxes", f"{len(accounts)}"), ui.rows(items))


def _account_choices() -> list[str]:
    return [a["address"] for a in state.accounts()]


def connect_mailbox(address: str, password: str):
    import gradio as gr

    from .mail import inbox

    if not address or not password:
        return (_failure("Address and app password, please", "Google Account → Security → App passwords"), "",
                gr.update(choices=_account_choices()))
    try:
        inbox.connect(address.strip(), password.replace(" ", ""))
    except Exception as error:
        return _failure("Couldn't connect " + address.strip(), str(error)[:200]), "", gr.update(choices=_account_choices())
    return mailbox_html(), "", gr.update(choices=_account_choices(), value=None)


def disconnect_mailbox(address: str | None, show: str = "Coming up"):
    import gradio as gr

    from .mail import inbox

    if address:
        inbox.forget(address)
    return mailbox_html(), gr.update(choices=_account_choices(), value=None), inbox_html(show)


SHOW = ["Coming up", "No date found", "Past", "Updates", "Ignored"]


def _buckets(frame: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], set]:
    """Each mail in one bucket. Coming up: an event or task with a date still ahead, or a mail that
    changes a class on the timetable — exactly what My week places. No date found: an event or task
    the extractor found no date in, so it can't be placed. Then past ones, updates, ignored."""
    from .plan import weekly

    frame = frame.copy()
    now = pd.Timestamp.now(tz=config.TIMEZONE)
    frame["_when"] = pd.to_datetime(frame["when"], utc=True, errors="coerce").dt.tz_convert(config.TIMEZONE)
    sessions, _ = sources.weekly_sessions()
    changes = weekly.cancellations(frame, sessions, now.date(), 14)
    changing = {c["mail"]["id"] for c in changes.values()}
    acts = frame["kind_pred"].isin(["event", "task"]) & ~frame["id"].isin(changing)
    change = frame["id"].isin(changing)
    ahead = frame["_when"] >= now - pd.Timedelta(hours=1)
    out = {"Coming up": frame[(acts & ahead) | change].sort_values("_when"),
           "No date found": frame[acts & frame["_when"].isna()].sort_values("received_at", ascending=False),
           "Past": frame[acts & (frame["_when"] < now - pd.Timedelta(hours=1))].sort_values("_when", ascending=False),
           "Updates": frame[(frame["kind_pred"] == "update") & ~change].sort_values("received_at", ascending=False),
           "Ignored": frame[frame["kind_pred"] == "ignore"].sort_values("received_at", ascending=False)}
    return out, changing


def _mailbox_tag(mail) -> str | None:
    from .mail.inbox import label

    account = mail.get("account") if hasattr(mail, "get") else None
    return label(account) if isinstance(account, str) and "@" in account else None


def _mail_row(m, bucket: str, changing: set) -> str:
    now = pd.Timestamp.now(tz=config.TIMEZONE)
    when = m["_when"]
    detail = " · ".join(x for x in [_mailbox_tag(m), m["sender_name"], m.get("place"), m.get("course")]
                        if isinstance(x, str) and x)
    subject = m["subject"] or "(no subject)"
    if m["id"] in changing:
        return ui.row("xmark", subject, detail, "attention", f"{when:%a %-d %b}" if pd.notna(when) else "Soon",
                      "attention", "Changes timetable")
    if bucket == "Coming up":
        soon = m["kind_pred"] == "task" and when - now < pd.Timedelta(hours=36)
        this_week = when - now < pd.Timedelta(days=7)
        where = "In My week" if this_week else "In My week that week"
        return ui.row("event" if m["kind_pred"] == "event" else "task", subject, detail, "attention" if soon else "world",
                      f"{when:%a %-d %b}" + (f" {when:%H:%M}" if m.get("has_time") else ""),
                      "attention" if soon else ("you" if this_week else None), f"Due soon · {where.lower()}" if soon else where)
    if bucket in ("No date found", "Past"):
        return ui.row("event" if m["kind_pred"] == "event" else "task", subject, detail, None,
                      "No date" if pd.isna(when) else f"{when:%a %-d %b}", None, m["kind_pred"].capitalize())
    return ui.row("mail" if bucket == "Updates" else "inbox", subject, detail)


def _render_inbox(frame: pd.DataFrame, source: str, show: str = "Coming up") -> str:
    if frame is None or not len(frame):
        return _wrap(ui.empty("inbox", "No mail read yet", "Fetch your mail, or read a mailbox file"))
    buckets, changing = _buckets(frame)
    n = {k: len(v) for k, v in buckets.items()}
    summary = ui.tile(
        ui.metrics([ui.metric(str(n["Coming up"] - len(changing)), " coming up", "world", "Placed in My week"),
                    ui.metric(str(len(changing)), " classes", "attention", "Changed on your timetable"),
                    ui.metric(str(n["No date found"]), " mails", None, "No date found, not placed"),
                    ui.metric(str(n["Updates"] + n["Ignored"]), " mails", None, "Updates and noise")])
        + ui.note("Fetching is all you do here. Events and tasks with a date go into My week by themselves, "
                  "with a time to leave if there's a place; a mail cancelling a class takes it off your timetable "
                  "there. The tasks themselves are still yours to do.")
        + ui.more([f"Read from: {source}.",
                   "Coming up: an event or task whose date is still ahead, or a mail that changes a class.",
                   "No date found: the model thinks it's an event or task but found no date in it, so nothing can be "
                   "placed; newsletters that mention events usually land here.",
                   "College or Personal on each row says which mailbox it came from; a mail in both shows once."]))
    rows = buckets.get(show, buckets["Coming up"])
    items = [_mail_row(m, show, changing) for _, m in rows.head(80).iterrows()]
    body = ui.rows(items) if items else ui.empty("check", f"Nothing under {show.lower()}", "")
    tail = ui.note(f"And {len(rows) - 80} more.") if len(rows) > 80 else ""
    return _wrap(summary, ui.section(show, f"{len(rows)} mail{'s' if len(rows) != 1 else ''}"), body, tail)


def inbox_html(show: str = "Coming up") -> str:
    saved = state.inbox()
    if saved is None:
        return _wrap(ui.empty("inbox", "No mail read yet", "Fetch your mail, or read a mailbox file"))
    frame, meta = saved
    return _render_inbox(frame, f"{_short_sources(meta['source'])} · fetched {meta['fetched_at'][5:16].replace('T', ' ')}", show)


def fetch_mail(days: float, show: str = "Coming up"):
    from .mail import inbox

    classifier, extractor = _mail_models()
    try:
        _, _, errors = inbox.refresh(days=int(days), classifier=classifier, extractor=extractor)
    except Exception as error:
        return _failure("Couldn't fetch mail", str(error)[:200]), mailbox_html()
    out = inbox_html(show)
    if errors:
        out = _wrap(ui.note("Not fetched — " + "; ".join(e[:140] for e in errors), "attention")) + out
    return out, mailbox_html()


def read_mail_file(file, days: float, show: str = "Coming up"):
    from pathlib import Path

    from .mail import inbox

    if file is None:
        return _failure("No file yet", "Choose an .mbox (Google Takeout) or .eml file")
    classifier, extractor = _mail_models()
    path = Path(file if isinstance(file, str) else file.name)
    try:
        inbox.refresh(path, days=int(days) if days else None, classifier=classifier, extractor=extractor)
    except Exception as error:
        return _failure("Couldn't read that file", str(error)[:200])
    return inbox_html(show)


def use_pathos_mail(show: str = "Coming up"):
    """The mail PathOS had already read on the phone, from its last backup: no login needed, but only
    up to the backup's date and only one-line summaries. Used only until a mailbox is fetched."""
    from .mail import inbox

    real = sources.real()
    if real is None or not len(real.mail):
        return _failure("No PathOS mail", "Import a PathOS backup first (ontime import)")
    classifier, extractor = _mail_models()
    frame = inbox.read(inbox.from_pathos(real), classifier, extractor)
    state.save_inbox(frame, "PathOS backup", key=state.PATHOS_KEY)
    shown = state.inbox()
    if shown and shown[1]["source"] != "PathOS backup":
        return _wrap(ui.note("Kept as a fallback: your fetched mailboxes are newer, so they're what's used.", "attention")) \
            + inbox_html(show)
    return _render_inbox(frame, f"PathOS backup · {len(frame)} mails to {pd.Timestamp(frame['received_at'].max()):%-d %b}", show)


SPAN_LABEL = {"DATE": "date", "TIME": "time", "PLACE": "place", "COURSE": "course"}


def try_one_mail(sender, address, subject, body, received):
    from .mail import data, rules
    from .mail.extract import fields_from_spans

    if not subject:
        return _failure("A subject, at least", "Paste a mail's subject and body")
    try:
        when = pd.Timestamp(received) if received else pd.Timestamp.now()
    except ValueError:
        when = pd.Timestamp.now()
    when = when.tz_localize(config.TIMEZONE) if when.tzinfo is None else when
    frame = data._finish(pd.DataFrame([{"id": "demo", "received_at": when, "sender_name": sender or "", "sender_address": address or "",
                                        "subject": subject, "body": body or "", "kind": None, "act": None, "app_kind": None}]))
    classifier, extractor = _mail_models()
    pred = classifier.predict(frame).iloc[0]
    text = frame["text"].iloc[0]
    spans = extractor.spans([text])[0]
    marked, cursor = [], 0
    for a, b, kind in spans:
        marked.append(escape(text[cursor:a]))
        marked.append(f'<span class="po-mark" style="background:{rgba(ROLES["world"], 0.16)};color:{ROLES["world"]}" '
                      f'title="{SPAN_LABEL.get(kind, kind)}">{escape(text[a:b])}</span>')
        cursor = b
    marked.append(escape(text[cursor:]))
    fields = fields_from_spans(text, spans, when.date())
    kinds = sorted(data.KINDS, key=lambda k: -pred[f"p_{k}"])
    bars = ui.bars([(k.capitalize(), float(pred[f"p_{k}"]), f"{pred[f'p_{k}']:.0%}", "world" if k == pred["kind_pred"] else None)
                    for k in kinds], scale=1.0)
    found = [f"{name} {value}" for name, value in (("date", fields["date"]), ("time", fields["time"]),
                                                   ("place", fields["place"]), ("course", fields["course"])) if value]
    return _wrap(
        ui.tile(f'<div class="po-tile-title">{ui.glyph("mail", "world")}<div class="po-text"><div class="po-headline">'
                f'{escape(pred["kind_pred"].capitalize())}</div><div class="po-sub">'
                f'{escape(", ".join(found) if found else "No date, time or place found")}</div></div></div>' + bars
                + ui.note(f"PathOS's keyword rules would say {rules.classify(frame).iloc[0]}.")),
        ui.tile(f'<div class="po-mail-text">{"".join(marked)}</div>'
                '<div class="po-legend"><span>Highlighted: the date, time, place and course the tagger found</span></div>'),
    )


# ---------------------------------------------------------------------------------------------
# Getting there


_DESTINATIONS: dict[str, dict] = {}
TYPE_MY_OWN = "I'll type the time"


def destinations() -> dict[str, dict]:
    """Where you might be going now: college, today's events from your mail that have a place, the
    places saved in PathOS, and anything you search. Classes aren't destinations of their own: they
    are all at college, and pick the time instead (todays_classes)."""
    from .plan import weekly

    (home, college), export = _home_college()
    now = pd.Timestamp.now(tz=config.TIMEZONE)
    out: dict[str, dict] = {"College": {"point": college[:2], "name": "College", "arrive": None, "college": True}}
    saved_inbox = state.inbox()
    mails = saved_inbox[0] if saved_inbox else pd.DataFrame()
    if len(mails):
        events = mails[mails["kind_pred"].eq("event")].copy()
        events["_when"] = pd.to_datetime(events["when"], utc=True, errors="coerce").dt.tz_convert(config.TIMEZONE)
        today = events[(events["_when"].dt.date == now.date()) & (events["_when"] > now - pd.Timedelta(hours=1))]
        for _, m in today.sort_values("_when").iterrows():
            place = m.get("place")
            point = weekly.locate(place, college[:2], weekly.saved_places(export)) if isinstance(place, str) else None
            if point is None:
                continue
            title = re.sub(r"^(?:re|fwd?|reminder|new notice)\s*[:-]\s*", "", str(m["subject"]), flags=re.I)[:42]
            timed = bool(m.get("has_time"))
            label = f"Today · {title} · " + (f"{m['_when']:%H:%M}" if timed else "time not in the mail")
            out[label] = {"point": point, "name": place, "arrive": m["_when"] if timed else None}
    for name, point in weekly.saved_places(export).items():
        out[f"Saved in PathOS · {name.title()}"] = {"point": point, "name": name.title(), "arrive": None}
    for label, item in _DESTINATIONS.items():          # keep what was searched for
        if label.startswith("Search ·"):
            out[label] = item
    _DESTINATIONS.clear()
    _DESTINATIONS.update(out)
    return out


def todays_classes() -> tuple[list[str], str | None, dict[str, pd.Timestamp]]:
    """Today's classes from your timetable, as "DAV · 11:15–12:10 · MEL-CR2"; a class your mail
    cancelled is marked. The default is the next one still to start."""
    from .plan import weekly

    now = pd.Timestamp.now(tz=config.TIMEZONE)
    sessions, _ = sources.weekly_sessions()
    saved_inbox = state.inbox()
    mails = saved_inbox[0] if saved_inbox else pd.DataFrame()
    cancelled = weekly.cancellations(mails, sessions, now.date(), 1) if len(mails) else {}
    labels, times, default = [], {}, None
    for group in weekly._parallel(weekly.sessions_on(sessions, now.date())):
        first = group[0]
        names = " / ".join(x["subject"] for x in group)
        span = f"{_clock(first['start'])}–{_clock(first['end'])}"
        room = f" · {first['room']}" if len(group) == 1 and first.get("room") else ""
        if all((now.date(), x["subject"]) in cancelled for x in group):
            labels.append(f"{names} · {span} · cancelled by mail")
            continue
        label = f"{names} · {span}{room}"
        labels.append(label)
        times[label] = weekly.at(now.date(), first["start"])
        if default is None and times[label] > now:
            default = label
    labels.append(TYPE_MY_OWN)
    return labels, default, times


def _parse_when(text: str | None) -> pd.Timestamp | None:
    """"11:15" (today), "2026-11-27 11:15", or "27 Nov 11:15"."""
    if not text or not str(text).strip():
        return None
    text = str(text).strip()
    now = pd.Timestamp.now(tz=config.TIMEZONE)
    if re.fullmatch(r"\d{1,2}[:.]\d{2}", text):
        hour, minute = map(int, re.split(r"[:.]", text))
        return now.normalize() + pd.Timedelta(hours=hour, minutes=minute)
    stamp = pd.Timestamp(text)
    return stamp.tz_localize(config.TIMEZONE) if stamp.tzinfo is None else stamp


def going_there_setup():
    """On opening the tab: where you might go, today's classes, and the next one's time."""
    import gradio as gr

    found = list(destinations())
    labels, default, times = todays_classes()
    arrive = f"{times[default]:%H:%M}" if default else ""
    return (gr.update(choices=found, value="College"),
            gr.update(choices=labels, value=default or TYPE_MY_OWN, visible=True), gr.update(value=arrive))


def pick_destination(label: str | None):
    import gradio as gr

    item = _DESTINATIONS.get(label or "", {})
    if item.get("college"):
        labels, default, times = todays_classes()
        return gr.update(visible=True), gr.update(value=f"{times[default]:%H:%M}" if default else "")
    if item.get("arrive") is not None:
        return gr.update(visible=False), gr.update(value=f"{item['arrive']:%H:%M}")
    return gr.update(visible=False), gr.update(value="")


def pick_class(label: str | None):
    import gradio as gr

    _, _, times = todays_classes()
    if label in times:
        return gr.update(value=f"{times[label]:%H:%M}")
    return gr.update(value="", placeholder="Type when you need to be there, e.g. 13:05")


def search_place(query: str):
    import gradio as gr

    from .travel import places

    found = places.search(query or "")
    if not found:
        return gr.update(), gr.update(), _failure("Nothing found", f"No place in Bengaluru matched “{query}”" if query else "Type a place to look for")
    labels = []
    for place in found[:6]:
        label = f"Search · {place['name']}" + (f" · {place['address'].split(',')[0]}" if place.get("address") else "")
        _DESTINATIONS[label] = {"point": (place["latitude"], place["longitude"]), "name": place["name"], "arrive": None}
        labels.append(label)
    others = [k for k in _DESTINATIONS if k not in labels]
    return (gr.update(choices=labels + others, value=labels[0]), gr.update(visible=False),
            _wrap(ui.note(f"{len(labels)} found with Apple Maps; pick one above, then type when you need to be there.")))


VEHICLE_NAMES = {"walk": "Walk", "auto": "Auto", "bikeTaxi": "Bike taxi", "cab": "Cab", "metro": "Metro", "bus": "Bus"}


def _station(name: str) -> str:
    """"Nadaprabhu Kempegowda Station, Majestic" → "Majestic"."""
    return name.split(",")[-1].strip() if "," in name else name


def _parts(route, fares, depart, scale: float) -> tuple[list[str], float, dict[str, float]]:
    """A way's legs as rows — how, between where, how long typically, what it costs and on what
    evidence — and the total fare split by mode."""
    rows, split = [], {}
    for leg in route.legs:
        minutes = f"{leg.minutes * scale:.0f} min"
        if leg.mode == "walk":
            to = _place_name(leg.destination) + (" station" if leg is route.legs[0] and len(route.legs) > 1 else "")
            rows.append(ui.row("walk", f"Walk to {to}", f"{leg.km:.1f} km", None, "Free", None, minutes))
            continue
        if leg.mode == "metro":
            lines = [x.strip().capitalize() for x in (leg.line or "").split("→") if x.strip()]
            line_text = f"{lines[0]} line" if lines else ""
            for station, line in zip(leg.via, lines[1:]):
                line_text += f", change to {line} at {_station(station)}"
            detail = " · ".join(x for x in [f"{leg.stations} stops", line_text, "wait for a train included"] if x)
            rows.append(ui.row("metro", f"Metro: {_station(leg.origin)} → {_station(leg.destination)}", detail, "world",
                               f"₹{leg.fare:.0f}", None, f"{minutes} · fare table"))
            split["Metro"] = split.get("Metro", 0.0) + leg.fare
            continue
        fare, basis = leg.fare, "rate card, a guess"
        if fares is not None and leg.mode in ("auto", "bikeTaxi", "cab"):
            try:
                fare, basis = fares.predict(leg.mode, leg.km, depart, 0.0), fares.basis(leg.mode)
            except Exception:
                pass
        known = not basis.startswith("rate card")
        name = VEHICLE_NAMES.get(leg.mode, leg.mode)
        rows.append(ui.row(ui.MODE_ICON.get(leg.mode, "route"), f"{name} to {_place_name(leg.destination)}",
                           f"{leg.km:.1f} km · {basis if known else 'no fare of yours yet'}", "you" if known else None,
                           f"₹{fare:.0f}" if known else "₹ —", None, minutes))
        split[name] = split.get(name, 0.0) + (fare if known else float("nan"))
    total = sum(split.values())
    return rows, total, split


def _split_line(split: dict[str, float], total: float) -> str:
    if any(v != v for v in split.values()):                    # a part with no fare of yours
        return " + ".join(f"{k} ₹{v:.0f}" if v == v else f"{k} ₹ —" for k, v in split.items())
    return " + ".join(f"{k} ₹{v:.0f} ({v / total:.0%})" for k, v in split.items()) + f" = ₹{total:.0f}"


def ways(label: str, origin_label: str, arrive: str, leaving: str):
    import gradio as gr

    from .travel import options, planner
    from .travel.fares import FareModel
    from .travel.journey import JourneyModel

    item = _DESTINATIONS.get(label or "")
    if item is None:
        return _failure("Pick where you're going", "College, an event today, a saved place, or search one"), None, gr.update()
    try:
        arrive_at = _parse_when(arrive)
        now = _parse_when(leaving)
    except ValueError:
        return _failure("Those times didn't read", "Write a time like 11:15 (today), or 2026-11-27 11:15"), None, gr.update()
    if arrive_at is None:
        return _failure("When do you need to be there?", "Pick a class, or type a time like 11:15"), None, gr.update()
    export, source, journeys = _travel()
    (home, college), _ = _home_college()
    origin = college if origin_label == "College" else home
    target = (*item["point"], item["name"])
    try:
        fares = FareModel.load()
    except FileNotFoundError:
        fares = None
    ctx = options.context_from(export, journeys, JourneyModel.load(), fares, options.weather_for(arrive_at.date(), arrive_at.date()))
    table = options.rank(ctx, origin, target, arrive_at, now)
    if table.empty:
        return _failure("No way found", "Nothing PathOS plans reaches there"), None, gr.update()
    best = table.iloc[0]
    depart = pd.Timestamp(best["leave_by"])
    route = next((o for o in planner.plan(origin, target, depart.to_pydatetime()) if o.name == best["way"]), None)
    risk_line = ""
    if now is not None and "late_risk_now" in best:
        risk_line = f" · {best['late_risk_now']:.0%} chance of being late if you leave at {now:%H:%M}"
    hero = ui.tile(
        f'<div class="po-metric-label">Leave {escape(origin[2].lower() if origin[2] != "Home" else "home")} by</div>'
        f'<div class="po-hero" style="color:{ROLES["you"]}">{depart:%H:%M}</div>'
        f'<div class="po-sub" style="margin-top:4px">{escape(_short_way(best["way"], best["vehicle"]))} · '
        f'{best["p50_min"]:.0f}–{best["p90_min"]:.0f} min · ₹{best["fare_rs"]:.0f} · {best["co2_kg"]:.2f} kg CO₂{escape(risk_line)}</div>'
        + ui.note("Leaving then, you arrive on time 9 times in 10."))
    chips = [ui.chip(f"{item['name']} by {arrive_at:%a %-d %b %H:%M}", None, "pin")]
    chips.append(ui.chip("Travel models: " + source, "you" if "real" in source else "attention", "route"))
    parts = [ui.chips(chips), hero, _weather_tile(ctx, origin, target, best, depart)]
    if route is not None:
        # Each leg's planned time scaled to the predicted trip, so the legs add up to the typical time above.
        scale = float(best["p50_min"]) / max(route.planned_minutes, 1.0)
        leg_rows, total, split = _parts(route, fares, depart, scale)
        parts += [ui.section("The way", f"typically {best['p50_min']:.0f} min · the city-average plan says "
                                        f"{route.planned_minutes:.0f}"), ui.rows(leg_rows)]
        if len(split) > 1:
            parts.append(ui.note(_split_line(split, total)))
    rows = []
    for _, r in table.iterrows():
        risk = r.get("late_risk_now")
        shown = risk is not None and not pd.isna(risk)
        basis = _fare_basis(fares, r["vehicle"], r["way"])
        known = bool(r.get("fare_known", True))
        rows.append(ui.row(_mode_icon(r["way"], r["vehicle"]), _short_way(r["way"], r["vehicle"]),
                           f"{r['p50_min']:.0f}–{r['p90_min']:.0f} min · leave by {pd.Timestamp(r['leave_by']):%H:%M}"
                           + (f" · {risk:.0%} late" if shown else f" · {r['co2_kg']:.2f} kg CO₂"),
                           "you" if r["recommended"] else None, f"₹{r['fare_rs']:.0f}" if known else "₹ —",
                           "you" if known and basis.startswith(("your", "metro table + your")) else ("attention" if not known else None),
                           basis if known else "no fare of yours yet"))
    parts += [ui.section("Every way", f"{len(table)} ways"), ui.rows(rows)]
    for _, r in table.iterrows():
        if r["recommended"] or "metro" not in str(r["way"]).lower():
            continue
        leave = pd.Timestamp(r["leave_by"])
        option = next((o for o in planner.plan(origin, target, leave.to_pydatetime()) if o.name == r["way"]), None)
        if option is None:
            continue
        leg_rows, total, split = _parts(option, fares, leave, float(r["p50_min"]) / max(option.planned_minutes, 1.0))
        parts += [ui.section(f"{_short_way(r['way'], r['vehicle'])}, part by part", _split_line(split, total)), ui.rows(leg_rows)]
    parts += [ui.more([
        "Why this way: " + str(best.get("why", "")).strip(),
        "Time: PathOS's route planner, corrected by a model of how trips really go (weather, hour, weekday, exams). "
        "The range is typical to slow: 9 trips in 10 take less than the second number.",
        "Leave-by: arrival time minus the slow end of the range.",
        "“If I leave at” gives the chance of being late if you set off then.",
        "Fares from ride receipts; the metro from its fare table. CO₂ from India GHG Program factors.",
        "Your phone has no logged journeys yet, so the models learned on a simulated semester; with PathOS's journey "
        "log they learn your own trips."])]
    state_route = None
    leg_update = gr.update(choices=[], value=None)
    if route is not None:
        road = [o for o in planner.plan(origin, target, depart.to_pydatetime()) if o.kind == "road"]
        state_route = {"legs": [{"mode": l.mode, "km": l.km, "minutes": l.minutes, "origin": l.origin, "destination": l.destination}
                                for l in route.legs], "depart": str(depart), "name": route.name,
                       "road_km": road[0].legs[0].km if road and road[0].legs else None,
                       "label": f"{origin[2]} to {item['name']}"}
        labels = [f"{i + 1}. {re.sub('<[^>]+>', '', _leg_title(l))}" for i, l in enumerate(route.legs)]
        leg_update = gr.update(choices=labels, value=labels[min(1, len(labels) - 1)])
    return _wrap(*parts), state_route, leg_update


def _fare_basis(fares, vehicle: str, way: str) -> str:
    if "metro" in str(way).lower():
        feeder = next((v for word, v in (("auto", "auto"), ("bike", "bikeTaxi"), ("cab", "cab")) if word in str(way).lower()), None)
        if feeder is None or fares is None or not hasattr(fares, "basis"):
            return "metro fare table"
        basis = fares.basis(feeder)
        return "metro table + " + ("rate card" if basis.startswith("rate card") else basis)
    if vehicle == "walk":
        return "free"
    if fares is None or not hasattr(fares, "basis"):
        return "rate card, a guess"
    return fares.basis(vehicle)


def save_usual_fare(route: dict | None, vehicle_label: str, fare: float | None):
    from .travel import fares as fares_mod
    from .travel import planner

    names = {"Auto": "auto", "Bike taxi": "bikeTaxi", "Cab": "cab"}
    vehicle = names.get(vehicle_label)
    if not vehicle or not fare:
        return _failure("Which vehicle, and how much?", "e.g. Bike taxi, 98")
    if not route or not route.get("road_km"):
        return _failure("Plan the trip first", "Then say what you usually pay for it")
    fares_mod.save_usual_fare(vehicle, float(fare), route["road_km"], route.get("label", ""))
    return _wrap(ui.rows([ui.row("check", f"Saved: {vehicle_label} about ₹{fare:.0f} for {route['road_km']:.1f} km",
                                 "Used for this vehicle until your own receipts say otherwise. Plan again to see it.", "you")]))


def _weather_tile(ctx, origin, target, best, depart) -> str:
    """The forecast for the trip, and the minutes it adds, as the model sees it."""
    from .travel import options

    try:
        w = options.weather_effect(ctx, origin, target, best["kind"], float(best["planned_min"]), depart)
    except Exception:
        return ""
    if not w["forecast"]:
        return _wrap(ui.note("No forecast reachable right now, so this trip is planned for dry roads.", "attention"))
    rain = max(w["rain_mm"], 0.0)
    if rain >= 7.5:
        sky, role = f"Heavy rain, {rain:.1f} mm in the hour", "critical"
    elif rain >= 2.5:
        sky, role = f"Rain, {rain:.1f} mm in the hour", "attention"
    elif rain >= 0.3:
        sky, role = f"Light rain, {rain:.1f} mm in the hour", "world"
    elif w["rain_prev_mm"] >= 0.3:
        sky, role = "Dry now, rain the hour before", "world"
    else:
        sky, role = "Dry", None
    temp = f" · {w['temperature']:.0f}°C" if w["temperature"] is not None else ""
    extra = w["extra_p50"]
    effect = (f"Adds about {extra:.0f} min (up to {w['extra_p90']:.0f} on a slow day); the leave-by time already counts it."
              if extra >= 1 else "No delay from the weather for this trip.")
    return ui.rows([ui.row("rain" if rain >= 0.3 or w["rain_prev_mm"] >= 0.3 else "spark", f"{sky}{temp}", effect, role,
                           f"+{extra:.0f} min" if extra >= 1 else "±0 min", role, f"at {depart:%H:%M}")])


def import_pathos_backup(file):
    """A PathOS backup (Settings → Backup → Share, AirDropped to this Mac): your trips, ride receipts
    and departures, for the travel models. Coordinates are rounded to ~500 m before anything is kept."""
    from pathlib import Path

    from .travel import features

    if file is None:
        return _failure("No file yet", "Choose a PathOS-backup-….json")
    try:
        export = sources.import_backup(Path(file if isinstance(file, str) else file.name))
    except Exception as error:
        return _failure("That file didn't import", str(error)[:200])
    _travel.cache_clear()
    _home_college.cache_clear() if hasattr(_home_college, "cache_clear") else None
    trips = features.journeys(export)
    rides = export.rides if len(export.rides) else pd.DataFrame()
    fares = int(rides["fare"].notna().sum()) if len(rides) and "fare" in rides else 0
    deps = len(export.departures) if len(export.departures) else 0
    enough = len(trips) >= sources.MIN_JOURNEYS
    return _wrap(ui.rows([
        ui.row("route", f"{len(trips)} of your trips", "from PathOS's day travel log and journey log", "you" if enough else "attention",
               "enough" if enough else f"need {sources.MIN_JOURNEYS}", "you" if enough else "attention", "to learn from"),
        ui.row("rupee", f"{fares} ride receipts with fares", "for the fare model", "you" if fares >= 30 else None),
        ui.row("home", f"{deps} departures from home", "for when you usually leave", "you" if deps else None),
    ]), ui.note("Now press “Retrain on my trips”." if enough else
                "Not enough trips yet to replace the simulated semester; the models keep using it until there are."))


def retrain_travel():
    from .travel import fares, features, journey, late, midtrip

    export, source = sources.for_travel()
    if "simulated" in source:
        return _failure("Still the simulated semester", f"Import a PathOS backup with at least {sources.MIN_JOURNEYS} trips first")
    journeys = features.build(export)
    rows = []
    try:
        j = journey.run(journeys, source)["scores"]
        rows.append(ui.row("route", f"Journey time: {j['lightgbm']['mae_min']:.1f} min off",
                           f"PathOS's rule {j['pathos_rule']['mae_min']:.1f} · the plan {j['planner']['mae_min']:.1f} · "
                           f"{j['p90']['coverage_pct']:.0f}% of your trips within the slow end", "you"))
    except Exception as error:
        rows.append(ui.row("alert", "Journey time didn't retrain", str(error)[:120], "attention"))
    if len(export.rides) >= 20:
        try:
            fr = fares.run(fares.build(export), source)
            f = fr["scores"]
            if fr["used_for_planning"] == "pathos_rule":
                rows.append(ui.row("rupee", f"Fares: PathOS's rule, ₹{f['pathos_rule']['mae_rs']:.0f} off",
                                   f"Kept: the learned correction (₹{f['rule_corrected']['mae_rs']:.0f}) needs more receipts "
                                   f"to beat it · the published tariff ₹{f['tariff_only']['mae_rs']:.0f}", "you"))
            else:
                rows.append(ui.row("rupee", f"Fares: ₹{f['rule_corrected']['mae_rs']:.0f} off",
                                   f"PathOS's rule ₹{f['pathos_rule']['mae_rs']:.0f} · the published tariff ₹{f['tariff_only']['mae_rs']:.0f}",
                                   "you"))
        except Exception as error:
            rows.append(ui.row("alert", "Fares didn't retrain", str(error)[:120], "attention"))
    for name, step in (("Chance of being late", lambda: late.run(export, journeys, source)),
                       ("Time left on the way", lambda: midtrip.run(export, source))):
        try:
            r = step()
            if "scores" in r:
                detail = f"Brier {r['scores']['two_step']['brier']:.3f} vs {r['scores']['base_rate']['brier']:.3f} for the base rate"
            elif "median_error_min" in r:
                detail = (f"typically {r['median_error_min']['midtrip_p50']:.1f} min off (the plan {r['median_error_min']['planner']:.1f}); "
                          f"{r['boundaries']} moments to test on, so still rough")
            else:
                detail = "retrained"
            rows.append(ui.row("check", f"{name}: retrained", detail, "you"))
        except Exception as error:
            rows.append(ui.row("clock", f"{name}: not yet", str(error)[:140], None))
    _travel.cache_clear()
    return _wrap(ui.section("Retrained on your trips"), ui.rows(rows))


def _leg_title(leg) -> str:
    names = {"walk": "Walk", "auto": "Auto", "bikeTaxi": "Bike taxi", "cab": "Cab", "metro": "Metro", "bus": "Bus"}
    return f"{names.get(leg.mode, leg.mode)} to {_place_name(leg.destination)}"


def midtrip(route: dict | None, leg_label: str | None, minutes_in: float):
    import joblib

    from .travel.midtrip import planned_leg_minutes

    if not route or not leg_label:
        return _failure("Plan a trip first", "Then pick the part of it you're on")
    index = int(leg_label.split(".")[0]) - 1
    depart = pd.Timestamp(route["depart"])
    legs = [{"mode": l["mode"], "km": l["km"], "planned": planned_leg_minutes(l["mode"], l["km"], depart)} for l in route["legs"]]
    model = joblib.load(config.MODELS / "travel" / "midtrip.joblib")
    minutes_in = float(minutes_in or 0)
    result = model.remaining(legs, index, minutes_in, depart, started=minutes_in > 0)
    planner_left = max(route["legs"][index]["minutes"] - minutes_in, 0) + sum(l["minutes"] for l in route["legs"][index + 1:])
    return _wrap(ui.tile(ui.metrics([
        ui.metric(f"{result['p50']:.0f}", " min", "you", "About this long left"),
        ui.metric(f"{result['p90']:.0f}", " min", None, "9 in 10: under"),
        ui.metric(f"{planner_left:.0f}", " min", None, "The timetable-style plan says"),
    ]) + ui.note("Tell it the part of the trip you're on and how long you've been on it; it says how long is left, "
                 "from how the rest of such trips really went, so you know whether to message that you'll be late.")))


def _load(name: str) -> dict:
    path = config.METRICS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _module_tile(icon_name: str, title: str, claim: str, body: str, bullets: list[str]) -> str:
    return ui.tile(f'<div class="po-tile-title">{ui.glyph(icon_name, "world")}<div class="po-text">'
                   f'<div class="po-headline">{escape(title)}</div><div class="po-sub">{escape(claim)}</div></div></div>'
                   + body + ui.more(bullets))


def results_html() -> str:
    tiles = []
    tt = _load("timetable")
    ablation = _load("timetable_ablation")
    readers = tt.get("readers", {})
    held = readers.get("synthetic_heldout", {})
    if held:
        def f1(entry):
            return entry.get("full", {}).get("f1", 0.0)

        body = ui.section("Held-out timetables · sessions F1") + ui.bars([
            ("PathOS's own reader", f1(held.get("pathos_reader", {})), f"{f1(held.get('pathos_reader', {})):.2f}", None),
            ("Table Transformer as it comes", f1(held.get("tatr_pretrained", {})), f"{f1(held.get('tatr_pretrained', {})):.2f}", None),
            ("Fine-tuned (this project)", f1(held.get("tatr_finetuned", {})), f"{f1(held.get('tatr_finetuned', {})):.2f}", "you"),
        ], scale=1.0)
        real = readers.get("real_schedule", {})
        chips = [ui.chip(f"{held['tatr_finetuned']['timetables_perfect']}/{held['tatr_finetuned']['timetables']} read perfectly", "you")]
        photo = readers.get("real_photos", {})
        if photo.get("tatr_finetuned"):
            chips.append(ui.chip(f"{photo['tatr_finetuned']['timetables']} real timetables: {f1(photo['tatr_finetuned']):.2f} "
                                 f"(PathOS {f1(photo['pathos_reader']):.2f})", "you"))
        if real.get("tatr_finetuned"):
            chips.append(ui.chip(f"Your schedule drawn 6 ways: F1 {f1(real['tatr_finetuned']):.2f}"))
        bullets = ["Held-out: 150 timetables in fonts and photo distortions never trained on."]
        if ablation:
            steps = [("Microsoft's detector, round 1", "v1_structure_pretrained_detector"),
                     ("+ fine-tuned table detector", "v1_structure_finetuned_detector"),
                     ("+ round 2 on harder pages", "v2_structure_finetuned_detector")]
            chain = [f"{label} {ablation[key]['synthetic_heldout']['full_f1']:.3f}" for label, key in steps if key in ablation]
            ruled = (_load("timetable_lines") or {}).get("synthetic_heldout", {}).get("with_ruled_lines")
            if ruled:
                chain.append(f"+ grids read off printed lines {ruled['full_f1']:.3f}")
            bullets.append("What each fix bought (F1): " + " → ".join(chain))
            last = ablation.get("v2_structure_finetuned_detector", {}).get("synthetic_heldout", {}).get("breakdown", {})
            first = ablation.get("v1_structure_pretrained_detector", {}).get("synthetic_heldout", {}).get("breakdown", {})
            if last and first:
                from .report import few_lines
                bullets.append(f"Monospace font: {first['font']['Courier New']['mean_f1']:.2f} → {last['font']['Courier New']['mean_f1']:.2f}; "
                               f"few or no printed lines: {few_lines(first['lines']):.2f} → {few_lines(last['lines']):.2f}; "
                               f"with a faculty table: {first['faculty_table']['True']['mean_f1']:.2f} → {last['faculty_table']['True']['mean_f1']:.2f}.")
        structure = tt.get("structure", {})
        if structure.get("finetuned"):
            s = structure["finetuned"]
            bullets.append(f"Structure found: rows {s['row_recall']:.0%}, columns {s['column_recall']:.0%}, "
                           f"merged cells {s['spanning_recall']:.0%} recall.")
        bullets.append("Real timetables: yours (answer key: the schedule PathOS saved from it, which favours PathOS's "
                       "reader) and another college's, a phone-quality image with a hand-typed answer key.")
        bullets.append("A fully ruled table's grid is read off its printed lines; the fine-tuned model finds the "
                       "table, checks the grid, and reads tables that aren't fully ruled.")
        tiles.append(_module_tile("table", "Reading the timetable", "Photo to weekly schedule",
                                  body + ui.chips(chips), bullets))

    mail = _load("mail")
    kinds = mail.get("kind", {})
    real = kinds.get("real", {})
    if real:
        llm_keys = [k for k in ("local_llm_zero_shot", "local_llm_few_shot") if k in real]
        if llm_keys:                # the LLM at whichever prompt served it better
            real = dict(real, local_llm=max((real[k] for k in llm_keys), key=lambda v: v["macro_f1"]))
        order = [("PathOS's keyword rules", "pathos_rules"), ("PathOS's on-device model", "pathos_on_device_model"),
                 ("Local LLM (Qwen 1.5B)", "local_llm"), ("TF-IDF + logistic regression", "tfidf_logreg"),
                 ("DistilBERT, fine-tuned (this project)", "distilbert")]
        body = ui.section(f"Your real mail ({real['distilbert']['n']}) · macro-F1") + ui.bars(
            [(label, real[key]["macro_f1"], f"{real[key]['macro_f1']:.2f}", "you" if key == "distilbert" else None)
             for label, key in order if key in real], scale=1.0)
        ext = mail.get("extraction", {}).get("fields", {})
        tagger, rule = ext.get("distilbert_tagger", {}), ext.get("rules", {})
        if tagger:
            body += ui.section("Details found · held-out mail") + ui.bars(
                [(f"{field.capitalize()}: rules {rule.get(field) or 0:.0%}", tagger[field] or 0, f"{tagger[field]:.0%}", "you")
                 for field in ("date", "time", "place", "course") if tagger.get(field) is not None], scale=1.0)
        val = kinds.get("validation", {}).get("distilbert")
        syn = kinds.get("synthetic_heldout", {}).get("distilbert")
        chips = [ui.chip(f"{real['distilbert']['accuracy']:.0%} of your mail right", "you")]
        if syn:
            chips.append(ui.chip(f"Held-out wording: {syn['macro_f1']:.2f}"))
        act = mail.get("act", {}).get("synthetic_heldout", {}).get("distilbert")
        if act:
            chips.append(ui.chip(f"Will you act on it: AUC {act['roc_auc']:.2f}"))
        status = mail.get("real", {}).get("labels", "")
        who = ("labelled by you" if status == "the student's own"
               else "labelled blind by an AI assistant from the written definitions" if status.startswith("labelled by an AI")
               else "draft labels, not yet checked by you")
        bullets = [f"Real test: {real['distilbert']['n']} of your mails, {who}, never trained on.",
                   "Trained on 3,000+ synthetic mails written to look like a Bengaluru student's inbox; senders in the real test were left out.",
                   ("Validation: 64 hand-written mails used to choose settings and find errors"
                    + (f" (macro-F1 {val['macro_f1']:.2f}; optimistic, since it guided fixes)" if val else "") + "."),
                   "The LLM (Qwen2.5-1.5B) rarely says ignore: a general model doesn't know what this student ignores.",
                   "Fixing misaligned training labels took detail extraction from 0.77 to 0.97 span F1."]
        al = mail.get("active_learning", {})
        if al.get("uncertainty") and al.get("random"):
            bullets.append(f"Active learning: 120 labels picked by uncertainty reach {al['uncertainty'].get('120', 0):.2f} "
                           f"macro-F1; 120 random labels, {al['random'].get('120', 0):.2f}.")
        tiles.append(_module_tile("mail", "Reading mail", "What needs you, when, where", body + ui.chips(chips), bullets))

    journey = _load("travel_journey").get("scores", {})
    if journey:
        order = [("The plan as PathOS draws it", "planner"), ("PathOS's learned correction", "pathos_rule"),
                 ("LightGBM (this project)", "lightgbm")]
        body = ui.section("Minutes off · lower is better") + ui.bars(
            [(label, journey[key]["mae_min"], f"{journey[key]['mae_min']:.1f} min", "you" if key == "lightgbm" else None)
             for label, key in order if key in journey])
        whole = _load("travel_journey")
        late_all = _load("travel_late")
        late = late_all.get("scores", {})
        fares = _load("travel_fares").get("scores", {})
        mid = _load("travel_midtrip")
        nyc = _load("travel_nyc").get("scores", {})
        real = "real" in whole.get("source", "")
        simulated_late = "simulated" in late_all.get("source", "")
        chips = [ui.chip(f"{whole.get('trips', 0)} of your trips" if real else "Simulated semester",
                         "you" if real else "attention", "route")]
        if journey.get("p90"):
            chips.append(ui.chip(f"P90 holds {journey['p90']['coverage_pct']:.0f}% of trips"))
        if late.get("two_step"):
            chips.append(ui.chip(f"Late or not: AUC {late['two_step']['roc_auc']:.2f}" + (" (simulated)" if simulated_late else "")))
        if nyc.get("lightgbm"):
            chips.append(ui.chip(f"300k NYC trips: {nyc['lightgbm']['mae_min']:.1f} min off"))
        if real:
            bullets = [f"Trained and tested on your own trips from PathOS: {whole['tested_trips']} later trips over "
                       f"{whole['weeks_tested']} weeks tested, never ones it trained on (walk-forward)."]
            vs = whole.get("compared_with_lightgbm", {}).get("planner")
            if vs:
                bullets.append(f"Against the plan: {vs['mean_diff_min']:+.1f} min a trip (p {vs['wilcoxon_p']:.2f}): "
                               + ("a clear gain." if vs["significant"] else "not yet a clear gain; the plan is already "
                                  "close on your short commutes."))
            sim = _load("travel_journey_simulated")
            if sim.get("compared_with_lightgbm", {}).get("planner"):
                c = sim["compared_with_lightgbm"]["planner"]
                bullets.append(f"On the simulated semester, with larger rain and peak delays: {c['mean_diff_min']:+.1f} min "
                               "a trip against the plan" + (", a clear gain." if c["significant"] else "."))
        else:
            bullets = ["Your phone has no logged journeys yet, so these models train on a simulated semester "
                       "built from real Bengaluru weather, holidays and PathOS's own route planner.",
                       "Tested week by week on later trips only (walk-forward), never on trips it trained on."]
        if journey.get("p90"):
            bullets.append(f"P90 coverage {journey['p90']['coverage_pct']:.0f}% against a 90% target"
                           + (": safe, with a margin of about {:.0f} min.".format(journey["p90"]["mean_margin_min"])
                              if journey["p90"]["coverage_pct"] >= 90 else "."))
        if late:
            bullets.append(("Chance of being late (simulated semester: too few of your college mornings yet), "
                            if simulated_late else "Chance of being late, ") + f"Brier score (lower is better): base rate {late['base_rate']['brier']:.3f}, "
                           f"two-step {late['two_step']['brier']:.3f}, direct {late['direct']['brier']:.3f}.")
        if fares:
            bullets.append(f"Fares, ₹ off: tariff only {fares['tariff_only']['mae_rs']:.1f}, PathOS's rule "
                           f"{fares['pathos_rule']['mae_rs']:.1f}, LightGBM {fares['lightgbm']['mae_rs']:.1f}.")
        if mid.get("mae_min"):
            bullets.append(f"Mid-trip time left ({mid.get('source', '')}): the plan is {mid['mae_min']['planner']:.1f} min off, "
                           f"the model {mid['mae_min']['midtrip_p50']:.1f}.")
        if nyc:
            bullets.append(f"Scale check on NYC taxi trips (Jan 2025): planned {nyc['planned']['mae_min']:.1f}, "
                           f"nearest-neighbour {nyc['neighbour']['mae_min']:.1f}, LightGBM {nyc['lightgbm']['mae_min']:.1f} min off.")
        tiles.append(_module_tile("route", "Getting there", "When to leave, and how", body + ui.chips(chips), bullets))
    if not tiles:
        return _wrap(ui.empty("chart", "No results yet", "Run ontime all, then come back"))
    return _wrap('<div class="po-grid">' + "".join(tiles) + "</div>")


# ---------------------------------------------------------------------------------------------
# The page


def theme():
    import gradio as gr

    from .ui.palette import DEEP, ELEVATED, ICE, MIST, VOID

    values = {
        "body_background_fill": VOID, "body_text_color": ICE, "body_text_color_subdued": MIST,
        "background_fill_primary": VOID, "background_fill_secondary": DEEP,
        "block_background_fill": rgba(ELEVATED, 0.72), "block_border_color": rgba(ICE, 0.06), "block_border_width": "1px",
        "block_label_background_fill": "transparent", "block_label_text_color": MIST, "block_title_text_color": MIST,
        "block_info_text_color": MIST, "block_radius": "22px", "block_shadow": "none", "container_radius": "22px",
        "panel_background_fill": rgba(ELEVATED, 0.72), "panel_border_color": rgba(ICE, 0.06),
        "border_color_primary": rgba(ICE, 0.06), "border_color_accent": ROLES["you"], "color_accent_soft": rgba(ROLES["you"], 0.14),
        "input_background_fill": rgba(VOID, 0.55), "input_border_color": rgba(ICE, 0.06), "input_radius": "12px",
        "input_placeholder_color": MIST, "input_border_color_focus": rgba(ROLES["you"], 0.6),
        "button_primary_background_fill": ROLES["you"], "button_primary_background_fill_hover": ROLES["you"],
        "button_primary_text_color": VOID, "button_primary_text_color_hover": VOID, "button_primary_border_color": ROLES["you"],
        "button_secondary_background_fill": rgba(ICE, 0.07), "button_secondary_background_fill_hover": rgba(ICE, 0.12),
        "button_secondary_text_color": ICE, "button_secondary_text_color_hover": ICE, "button_secondary_border_color": rgba(ICE, 0.06),
        "button_large_radius": "999px", "button_medium_radius": "999px", "button_small_radius": "999px",
        "checkbox_background_color": rgba(VOID, 0.55), "checkbox_background_color_selected": ROLES["you"],
        "checkbox_border_color": rgba(ICE, 0.2), "checkbox_label_background_fill": "transparent",
        "checkbox_label_text_color": ICE, "slider_color": ROLES["you"], "loader_color": ROLES["world"],
        "link_text_color": ROLES["world"], "accordion_text_color": ICE, "table_text_color": ICE,
        "error_background_fill": rgba(ROLES["critical"], 0.12), "error_text_color": ICE,
    }
    pairs = {}
    for key, value in values.items():        # dark-only, as PathOS is: both modes get the same values
        pairs[key] = value
        if f"{key}_dark" in _dark_keys():
            pairs[f"{key}_dark"] = value
    return gr.themes.Base(font=["-apple-system", "BlinkMacSystemFont", "system-ui", "sans-serif"],
                          radius_size=gr.themes.sizes.radius_lg).set(**pairs)


@functools.lru_cache(maxsize=1)
def _dark_keys() -> set[str]:
    import inspect

    import gradio as gr

    return {k for k in inspect.signature(gr.themes.Base().set).parameters if k.endswith("_dark")}


def _mark() -> str:
    path = config.PATHOS_REPO / "PathOS_Logo.svg"
    try:
        svg = path.read_text()
    except OSError:
        return ""
    svg = re.sub(r'width="\d+" height="\d+"', 'height="26" width="32"', svg, count=1).replace('fill="white"', 'fill="currentColor"')
    return f'<span style="color:{ROLES["world"]};display:inline-flex">{svg}</span>'


def build():
    import gradio as gr

    examples_dir = config.PROCESSED / "timetable"
    example_images = sorted((examples_dir / "real_schedule" / "images").glob("*.jpg"))[:2] + \
        sorted((examples_dir / "test" / "images").glob("*.jpg"))[:3]
    tomorrow = (datetime.now() + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
    monday = date.today() + timedelta(days=(7 - date.today().weekday()) % 7)
    with gr.Blocks(title="Will I be on time?") as page:
        gr.HTML('<div class="po po-header" style="display:flex;align-items:center;gap:14px">' + _mark()
                + '<div><div class="po-title">Will I be on time?</div><div class="po-header-sub">'
                  "Your timetable, your mail and your trips, read by models on this Mac</div></div></div>",
                elem_classes=["po-plain"])
        with gr.Tabs():
            with gr.Tab("My week"):
                with gr.Row(elem_classes=["po-controls"]):
                    start = gr.Textbox(label="Week starting", value=monday.isoformat(), scale=2)
                    mail_choice = gr.Dropdown(["My mail", "Sample inbox"], value="My mail", label="Mail", scale=2)
                    plan = gr.Button("Plan my week", variant="primary", scale=1)
                week_out = gr.HTML(week_sources_html(), elem_classes=["po-plain"])
                plan.click(week, [start, mail_choice], [week_out])

            with gr.Tab("Timetable"):
                sessions_state = gr.State([])
                with gr.Row():
                    with gr.Column():
                        photo = gr.Image(type="pil", label="Timetable photo", height=340)
                        compare = gr.Checkbox(label="Also run PathOS's own reader", value=False)
                        read_go = gr.Button("Read it", variant="primary")
                        if example_images:
                            gr.Examples([[str(p)] for p in example_images], inputs=[photo], label="Examples")
                    with gr.Column():
                        drawn = gr.Image(label="What the model found", height=340, interactive=False)
                        save_go = gr.Button("Use as my weekly schedule", variant="secondary")
                        saved_note = gr.HTML(elem_classes=["po-plain"])
                read_out = gr.HTML(elem_classes=["po-plain"])
                read_go.click(read_timetable, [photo, compare], [drawn, read_out, sessions_state])
                save_go.click(save_schedule, [sessions_state], [saved_note])

            with gr.Tab("Mail"):
                mailbox = gr.HTML(mailbox_html(), elem_classes=["po-plain"])
                with gr.Row(elem_classes=["po-controls"]):
                    address = gr.Textbox(label="Mail address (college or personal)", placeholder="you@bmsce.ac.in", scale=3)
                    password = gr.Textbox(label="App password", type="password", scale=3)
                    connect_go = gr.Button("Connect", variant="secondary", scale=1)
                with gr.Row(elem_classes=["po-controls"]):
                    days = gr.Slider(3, 60, value=21, step=1, label="Days of mail", scale=3)
                    fetch_go = gr.Button("Fetch my mail", variant="primary", scale=2)
                with gr.Accordion("More ways in: a mailbox file, PathOS's backup, disconnecting", open=False):
                    with gr.Row(elem_classes=["po-controls"]):
                        mail_file = gr.File(file_types=[".mbox", ".eml", ".txt"], label="Mailbox file (Google Takeout .mbox, or .eml)", scale=3)
                        file_go = gr.Button("Read this file", variant="secondary", scale=1)
                    with gr.Row(elem_classes=["po-controls"]):
                        gr.HTML(_wrap(ui.note("PathOS's backup: the mail PathOS already read on your phone — no login, "
                                              "but only up to the backup's date, as one-line summaries.")),
                                elem_classes=["po-plain"], scale=3)
                        pathos_go = gr.Button("Use the mail in PathOS's backup", variant="secondary", scale=1)
                    with gr.Row(elem_classes=["po-controls"]):
                        remove_choice = gr.Dropdown(_account_choices(), label="Disconnect a mailbox", scale=3)
                        remove_go = gr.Button("Disconnect", variant="secondary", scale=1)
                show = gr.Radio(SHOW, value="Coming up", show_label=False, elem_classes=["po-pills"])
                inbox_out = gr.HTML(inbox_html(), elem_classes=["po-plain"])
                connect_go.click(connect_mailbox, [address, password], [mailbox, password, remove_choice])
                fetch_go.click(fetch_mail, [days, show], [inbox_out, mailbox])
                pathos_go.click(use_pathos_mail, [show], [inbox_out])
                file_go.click(read_mail_file, [mail_file, days, show], [inbox_out])
                remove_go.click(disconnect_mailbox, [remove_choice, show], [mailbox, remove_choice, inbox_out])
                show.change(inbox_html, [show], [inbox_out])
                with gr.Accordion("Try one mail", open=False):
                    with gr.Row():
                        with gr.Column():
                            sender = gr.Textbox(label="From", value="Prof. Deepa R (Classroom)")
                            sender_address = gr.Textbox(label="Address", value="no-reply@classroom.google.com")
                            subject = gr.Textbox(label="Subject", value='New assignment: "Lab report 6"')
                            body = gr.Textbox(label="Body", lines=4,
                                              value="Prof. Deepa R posted a new assignment in Computer Vision.\nDue Friday, 4 Dec, 11:59 PM.")
                            received = gr.Textbox(label="Received", value=datetime.now().strftime("%Y-%m-%d %H:%M"))
                            one_go = gr.Button("Read it", variant="primary")
                        with gr.Column():
                            one_out = gr.HTML(elem_classes=["po-plain"])
                    gr.Examples([["ACM Student Chapter", "acm@bmsce.ac.in", "Invitation: Workshop on MLOps",
                                  "We invite you to the Workshop on MLOps on 3 December from 2:00 PM to 5 PM at Seminar Hall 1.", ""],
                                 ["Placement Cell", "placements@bmsce.ac.in", "Cisco hiring: register by 30 November",
                                  "Eligible students must register on the portal by 30 November, 5:00 PM.", ""],
                                 ["Zomato", "noreply@zomato.com", "Flat 40% off on your next order", "Offer valid till Sunday. T&C apply.", ""]],
                                inputs=[sender, sender_address, subject, body, received], label="Examples")
                    one_go.click(try_one_mail, [sender, sender_address, subject, body, received], [one_out])

            with gr.Tab("Getting there"):
                gr.HTML(_wrap(ui.note("When to leave, and which way. Going to college, pick the class you're going for "
                                      "today, or type your own time. Or pick an event from today's mail, a saved place, "
                                      "or search any place.")), elem_classes=["po-plain"])
                route_state = gr.State(None)
                with gr.Row(elem_classes=["po-controls"]):
                    destination = gr.Dropdown([], label="Where to", scale=3)
                    origin = gr.Dropdown(["Home", "College"], value="Home", label="From", scale=1)
                with gr.Row(elem_classes=["po-controls"]):
                    which_class = gr.Dropdown([], label="Which class today", scale=3)
                    arrive = gr.Textbox(label="Be there by", placeholder="11:15, or 2026-11-27 11:15", scale=2)
                    leaving = gr.Textbox(label="If I leave at (optional)", placeholder="10:30", scale=2)
                with gr.Row(elem_classes=["po-controls"]):
                    query = gr.Textbox(label="Or search any place in Bengaluru", placeholder="Nexus Mall, IIM Bangalore…", scale=4)
                    search_go = gr.Button("Search", variant="secondary", scale=1)
                ways_go = gr.Button("When should I leave?", variant="primary")
                search_note = gr.HTML(elem_classes=["po-plain"])
                ways_out = gr.HTML(elem_classes=["po-plain"])
                with gr.Accordion("Already on the way? How long is left", open=False):
                    with gr.Row(elem_classes=["po-controls"]):
                        leg = gr.Dropdown([], label="The part of the trip you're on", scale=3)
                        minutes_in = gr.Number(label="Minutes on it so far", value=5, scale=1)
                        mid_go = gr.Button("Time left", variant="secondary", scale=1)
                    mid_out = gr.HTML(elem_classes=["po-plain"])
                with gr.Accordion("What you usually pay (when there are no receipts for a vehicle)", open=False):
                    gr.HTML(_wrap(ui.note("Fares come from your ride receipts. For a vehicle you have none for, tell it what "
                                          "you usually pay for the trip planned above; that replaces the rate card's guess "
                                          "until receipts arrive.")), elem_classes=["po-plain"])
                    with gr.Row(elem_classes=["po-controls"]):
                        usual_vehicle = gr.Dropdown(["Bike taxi", "Auto", "Cab"], value="Bike taxi", label="Vehicle", scale=2)
                        usual_fare = gr.Number(label="I usually pay (₹)", value=None, scale=2)
                        usual_go = gr.Button("Save", variant="secondary", scale=1)
                    usual_out = gr.HTML(elem_classes=["po-plain"])
                usual_go.click(save_usual_fare, [route_state, usual_vehicle, usual_fare], [usual_out])
                with gr.Accordion("Use your own trips: a PathOS backup", open=False):
                    gr.HTML(_wrap(ui.note("On the iPhone: PathOS → Settings → Backup → Share, AirDrop it to this Mac. "
                                          "Its day travel log, ride receipts and departures teach the travel models your "
                                          "own trips; the weather at each trip's hour is joined in.")), elem_classes=["po-plain"])
                    with gr.Row(elem_classes=["po-controls"]):
                        backup_file = gr.File(file_types=[".json"], label="PathOS backup", scale=3)
                        import_go = gr.Button("Import", variant="secondary", scale=1)
                        retrain_go = gr.Button("Retrain on my trips", variant="secondary", scale=1)
                    import_out = gr.HTML(elem_classes=["po-plain"])
                import_go.click(import_pathos_backup, [backup_file], [import_out])
                retrain_go.click(retrain_travel, [], [import_out])
                destination.change(pick_destination, [destination], [which_class, arrive])
                which_class.change(pick_class, [which_class], [arrive])
                search_go.click(search_place, [query], [destination, which_class, search_note])
                query.submit(search_place, [query], [destination, which_class, search_note])
                ways_go.click(ways, [destination, origin, arrive, leaving], [ways_out, route_state, leg])
                mid_go.click(midtrip, [route_state, leg, minutes_in], [mid_out])

            with gr.Tab("How well it works"):
                results = gr.HTML(results_html(), elem_classes=["po-plain"])
                dark = config.FIGURES / "dark"
                figures = [p for p in (config.FIGURES / "timetable_readings.png", dark / "travel_predicted_vs_actual.png",
                                       dark / "travel_p90_coverage.png", dark / "travel_late_calibration.png",
                                       dark / "mail_active_learning.png") if p.exists()]
                if figures:
                    with gr.Accordion("Figures", open=False):
                        gr.Gallery([str(p) for p in figures], label="Figures", columns=3, height=320, object_fit="contain")
                refresh = gr.Button("Refresh", variant="secondary", elem_classes=["po-small"])
                refresh.click(results_html, [], [results])
        page.load(week_sources_html, [], [week_out])
        page.load(mailbox_html, [], [mailbox])
        page.load(inbox_html, [], [inbox_out])
        page.load(going_there_setup, [], [destination, which_class, arrive])
    return page


def launch(share: bool = False, port: int = 7860):
    build().launch(share=share, server_port=port, server_name="127.0.0.1", theme=theme(), css=ui.CSS,
                   footer_links=[], allowed_paths=[str(config.FIGURES), str(config.PROCESSED / "timetable")])
