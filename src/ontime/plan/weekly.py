"""My week: the three modules working on each other's output.

* **Timetable → week.** The weekly sessions come from the timetable photo the student read with
  module 1 and saved as their schedule (or, until they do, PathOS's own schedule).
* **Mail → timetable.** Module 2's course names are matched to the subjects in that schedule, so a
  mail can act on it: "Tomorrow's Compiler Design class is cancelled" takes that session off the
  day (and the trip moves to the next session); a task with no time is due by that course's next
  session; an event that overlaps a session says so.
* **Mail + timetable → travel.** Module 3 plans every place to be: college for the day's first
  session, and each event's place from mail (a campus venue is the college; a Bengaluru area its
  centre; a place saved in PathOS by its name). An event on campus during a college day needs no
  trip of its own.

Every row says where it came from, and the week says which data each part ran on.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from .. import config
from ..data import weather as weather_data
from ..travel import features as F
from ..travel import options
from ..travel.fares import FareModel
from ..travel.journey import JourneyModel

CAMPUS_WORDS = re.compile(r"(?i)\b(hall|room|block|lab|auditorium|campus|library|seminar|placement cell|theatre|floor|classroom)\b")
GAZETTEER = {
    "koramangala": (12.935, 77.624), "indiranagar": (12.978, 77.640), "whitefield": (12.970, 77.750),
    "mg road": (12.975, 77.607), "jayanagar": (12.925, 77.583), "electronic city": (12.845, 77.660),
    "hsr layout": (12.912, 77.638), "manyata": (13.047, 77.621), "bagmane": (12.982, 77.664),
    "iisc": (13.021, 77.567), "nimhans": (12.940, 77.596), "exhibition centre": (13.063, 77.474),
    "basavanagudi": (12.942, 77.574), "majestic": (12.977, 77.572),
}
SWIFT_TO_PY = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 1: 6}   # Swift weekday → Python weekday
CANCEL_WORDS = re.compile(r"(?i)\b(cancel+ed|cancel+ing|postponed|will not be held|won't be held|no class(es)?|suspended|called off)\b")
CLOSED_WORDS = re.compile(r"(?i)\b(holiday (is )?declared|college (will )?(remain|be) closed|no classes (will be held )?(on|tomorrow|today))\b")
EVENT_MINUTES = 60          # how long an event is assumed to last, for clashes


# ---------------------------------------------------------------------------------------------
# Places


def locate(place: str | None, college: tuple[float, float],
           saved: dict[str, tuple[float, float]] | None = None, search: bool = True) -> tuple[float, float] | None:
    """Where a named place is: a place saved in PathOS by its name, a campus venue at the college,
    or a Bengaluru area at its centre. None when it's none of those."""
    if not isinstance(place, str) or not place.strip():
        return None
    lower = place.lower()
    for name, point in (saved or {}).items():
        if name and name in lower:
            return point
    if CAMPUS_WORDS.search(place):
        return college
    for name, point in GAZETTEER.items():
        if name in lower:
            return point
    if search:                      # anywhere else in Bengaluru: Apple Maps, as PathOS looks places up
        from ..travel import places

        return places.locate(place)
    return None


def saved_places(export) -> dict[str, tuple[float, float]]:
    """PathOS's saved places by lower-case name (Home and the college are planned for separately)."""
    places = export.places
    if not len(places):
        return {}
    keep = places[~places["kindRaw"].isin(["home", "work"])]
    return {str(n).lower(): (float(a), float(b)) for n, a, b in zip(keep["name"], keep["latitude"], keep["longitude"])}


# ---------------------------------------------------------------------------------------------
# Mail ↔ timetable


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def _initials(text: str) -> str:
    stop = {"and", "of", "the", "for", "in", "to", "lab"}
    return "".join(w[0] for w in _norm(text).split() if w not in stop)


STOP = {"and", "of", "the", "for", "in", "to", "lab", "with", "on"}


def abbreviates(short: str, phrase: str) -> bool:
    """Whether `short` is an abbreviation of `phrase` built from the start of each word, in order:
    DEL ← DEep Learning, CNS ← Cryptography and Network Security, SML ← Statistical Machine Learning."""
    short = re.sub(r"[^a-z]", "", short.lower())
    words = _norm(phrase).split()
    needed = sum(w not in STOP for w in words)
    if not 2 <= len(short) <= 6 or not needed or needed > len(short):
        return False

    def fits(i: int, j: int) -> bool:          # short[i:] from words[j:]; a little word ("of") may give nothing
        if j == len(words):
            return i == len(short)
        word = words[j]
        if word in STOP and fits(i, j + 1):
            return True
        for k in range(1, min(len(word), len(short) - i) + 1):
            if word[:k] == short[i:i + k] and fits(i + k, j + 1):
                return True
        return False

    return fits(0, 0)


def match_course(course: str | None, text: str | None, subjects: list[str]) -> str | None:
    """The schedule subject a mail is about: from the course the extractor found (by name, by
    initials — "CN" is Computer Networks — or by close spelling), else a subject named in the text."""
    subjects = [s for s in dict.fromkeys(subjects) if isinstance(s, str) and s.strip()]
    if not subjects:
        return None
    if isinstance(course, str) and course.strip():
        c = _norm(course)
        for s in subjects:
            n = _norm(s)
            if c == n or (len(c) >= 4 and (c in n or n in c)):
                return s
        compact = c.replace(" ", "")
        for s in subjects:
            if 2 <= len(compact) <= 5 and compact == _initials(s):
                return s
        base = [s for s in subjects if not s.lower().endswith(" lab")] or subjects
        for s in base:                          # the schedule abbreviates what the mail spells out
            if abbreviates(s, course) or abbreviates(course, s):
                return s
        best = max(subjects, key=lambda s: difflib.SequenceMatcher(None, c, _norm(s)).ratio())
        if difflib.SequenceMatcher(None, c, _norm(best)).ratio() >= 0.8:
            return best
    if isinstance(text, str):
        lower = _norm(text)
        named = [s for s in subjects if len(_norm(s)) >= 4 and _norm(s) in lower]
        if named:
            return max(named, key=len)
        for s in subjects:      # initials written as a word: "the CN lab"
            ini = _initials(s)
            if len(ini) >= 2 and re.search(rf"\b{ini}\b", lower):
                return s
        for s in subjects:      # an abbreviated subject named in the text: "DEL" in "the DEL class"
            if 2 <= len(s) <= 6 and s.isupper() and re.search(rf"\b{re.escape(s.lower())}\b", lower):
                return s
    return None


def sessions_on(sessions: list[dict], day: date) -> list[dict]:
    return sorted((s for s in sessions if SWIFT_TO_PY.get(s["weekday"]) == day.weekday()), key=lambda s: s["start"])


def at(day: date, minutes: int) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(day, time()) + timedelta(minutes=int(minutes)), tz=config.TIMEZONE)


def next_session(sessions: list[dict], subject: str, after: pd.Timestamp, within_days: int = 14) -> pd.Timestamp | None:
    for offset in range(within_days):
        day = (after + pd.Timedelta(days=offset)).date()
        for s in sessions_on(sessions, day):
            if s["subject"] == subject and at(day, s["start"]) > after:
                return at(day, s["start"])
    return None


def cancellations(mails: pd.DataFrame, sessions: list[dict], start: date, days: int) -> dict[tuple[date, str], dict]:
    """Sessions a mail takes off a day: (day, subject) → the mail. A closure takes off every session."""
    out: dict = {}
    if mails is None or not len(mails):
        return out
    subjects = [s["subject"] for s in sessions]
    for _, mail in mails.iterrows():
        text = f"{mail.get('subject', '')}\n{mail.get('body', '')}"
        closed = bool(CLOSED_WORDS.search(text))
        if not (closed or CANCEL_WORDS.search(text)) or mail.get("kind_pred") == "ignore":
            continue
        when = mail.get("when")
        if when is None or pd.isna(when):
            # "Tomorrow's class is cancelled" with no date found: the day after it arrived.
            if not re.search(r"(?i)\btomorrow", text):
                continue
            when = pd.Timestamp(mail["received_at"]) + pd.Timedelta(days=1)
        day = pd.Timestamp(when).date()
        if not (start <= day < start + timedelta(days=days)):
            continue
        if closed:
            for s in sessions_on(sessions, day):
                out[(day, s["subject"])] = {"mail": mail, "why": "college closed"}
            continue
        subject = match_course(mail.get("course"), text, subjects)
        if subject and any(s["subject"] == subject for s in sessions_on(sessions, day)):
            out[(day, subject)] = {"mail": mail, "why": "cancelled"}
    return out


# ---------------------------------------------------------------------------------------------
# The week


def _text(value) -> str | None:
    """A field's text, or None for a missing value (None or NaN)."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _trip(ctx, home, destination, arrive, usual_lead, late_target) -> dict:
    table = options.rank(ctx, home, destination, arrive, now=None, late_target=late_target)
    if table.empty:
        return {"way": None}
    best = table.iloc[0]
    risk = None
    if usual_lead is not None:
        depart = arrive - pd.Timedelta(minutes=usual_lead)
        row = pd.DataFrame([{"at": depart, "kind": best["kind"], "planned_minutes": best["planned_min"],
                             "from_lat": home[0], "from_lon": home[1], "to_lat": destination[0], "to_lon": destination[1]}])
        pred = ctx.journey.predict(F.for_new_trips(row, ctx.history, ctx.exams, ctx.holidays, ctx.hourly)).iloc[0]
        risk = options.late_probability(pred["log_mu"], pred["log_sigma"], usual_lead)
    return {"way": best["way"], "vehicle": best["vehicle"], "leave_by": best["leave_by"], "p50_min": float(best["p50_min"]), "p90_min": float(best["p90_min"]),
            "fare_rs": float(best["fare_rs"]), "co2_kg": float(best["co2_kg"]), "raining": bool(best.get("raining", False)),
            "late_risk_usual": None if risk is None else round(risk, 2), "why": best.get("why", "")}


def _parallel(sessions: list[dict]) -> list[list[dict]]:
    """Sessions grouped by slot: several at the same time are electives, one row between them."""
    groups: dict = {}
    for s in sessions:
        groups.setdefault((s["start"], s["end"]), []).append(s)
    return [groups[k] for k in sorted(groups)]


def _row(day, when, kind, title, detail, source, **extra) -> dict:
    return {"day": day, "when": when, "kind": kind, "title": title, "detail": detail, "source": source, **extra}


def build(sessions: list[dict], mails: pd.DataFrame | None, ctx: options.Context, home: tuple, college: tuple,
          start: date, days: int = 7, departures: pd.DataFrame | None = None, late_target: float = options.LATE_TARGET,
          habit_sessions: list[dict] | None = None, saved_places: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """The week as rows, each one thing: a trip to make, a session, an event, a task, a cancellation.

    The usual departure habit (minutes before the first session) is measured against the schedule
    the departures were made for (`habit_sessions`), which may differ from the week being planned."""
    rows: list[dict] = []
    usual_lead = _usual_lead(departures, habit_sessions or sessions)
    mails = mails if mails is not None and len(mails) else pd.DataFrame()
    cancelled = cancellations(mails, sessions, start, days)
    subjects = [s["subject"] for s in sessions]
    end = start + timedelta(days=days)

    # Mail events and tasks, placed on their days first, so trips can account for them.
    events, tasks = [], []
    seen = set()
    for _, mail in mails.iterrows():
        if mail.get("kind_pred") not in ("event", "task"):
            continue
        text = f"{mail.get('subject', '')}\n{mail.get('body', '')}"
        if CANCEL_WORDS.search(text):
            continue                # a cancellation, handled above, not a thing to attend
        course = match_course(_text(mail.get("course")), text, subjects)
        when = mail.get("when")
        has_time = bool(mail.get("has_time"))
        linked = None
        if (when is None or pd.isna(when)) and mail["kind_pred"] == "task" and course:
            # "Submit before the next class": due at that course's next session.
            when, has_time, linked = next_session(sessions, course, pd.Timestamp(mail["received_at"])), True, "next session"
        if when is None or pd.isna(when):
            continue
        when = pd.Timestamp(when)
        if not (start <= when.date() < end):
            continue
        place = _text(mail.get("place"))
        key = (when, (place or "").lower(), mail["kind_pred"]) if place else (when, _norm(mail["subject"])[:30], mail["kind_pred"])
        if key in seen:
            continue
        seen.add(key)
        item = {"mail": mail, "when": when, "has_time": has_time, "course": course, "place": place, "linked": linked}
        (events if mail["kind_pred"] == "event" else tasks).append(item)

    for offset in range(days):
        day = start + timedelta(days=offset)
        todays = sessions_on(sessions, day)
        if day in (ctx.holidays or set()):
            if todays:
                rows.append(_row(day, at(day, 0), "note", "Holiday", "No sessions today", "calendar"))
            todays = []
        on = [s for s in todays if (day, s["subject"]) not in cancelled]
        for s in todays:
            if (day, s["subject"]) in cancelled:
                c = cancelled[(day, s["subject"])]
                rows.append(_row(day, at(day, s["start"]), "cancelled", s["subject"],
                                 f"{c['why'].capitalize()}, says {c['mail']['sender_name']}", "mail + timetable",
                                 mail_subject=c["mail"]["subject"]))
        for group in _parallel(on):
            first = group[0]
            span = f"{first['start'] // 60:02d}:{first['start'] % 60:02d}–{first['end'] // 60:02d}:{first['end'] % 60:02d}"
            if len(group) > 1:      # electives in one slot: the student takes one of them
                rows.append(_row(day, at(day, first["start"]), "session", " / ".join(s["subject"] for s in group),
                                 f"{span} · electives, one of these", "timetable"))
            else:
                rows.append(_row(day, at(day, first["start"]), "session", first["subject"],
                                 span + (f" · {first['room']}" if first.get("room") else ""), "timetable"))

        # Where the student has to be, in time order: college for its hours, and each timed event
        # with a known place. Each trip starts where the last stop left them (door to door).
        stops = []
        if on:
            stops.append({"arrive": at(day, on[0]["start"]), "end": at(day, max(s["end"] for s in on)), "point": college[:2],
                          "name": "College", "for": on[0]["subject"], "moved": todays[0] is not on[0], "lead": usual_lead})
        for e in (e for e in events if e["when"].date() == day):
            mail, when = e["mail"], e["when"]
            clash = [s["subject"] for s in on if e["has_time"] and at(day, s["start"]) < when + pd.Timedelta(minutes=EVENT_MINUTES)
                     and when < at(day, s["end"])]
            place = e["place"] if isinstance(e["place"], str) and e["place"] else None     # NaN when read back from a table
            point = locate(place, college[:2], saved_places) if e["has_time"] else None
            note = None
            if clash:
                note = f"clashes with {clash[0]}"
            elif e["has_time"] and place and point is None:
                note = "place not on the map"
            detail = " · ".join(x for x in [f"{when:%H:%M}" if e["has_time"] else "time not given", place, note] if x)
            rows.append(_row(day, when, "event", mail["subject"][:90], detail, "mail", sender=mail["sender_name"],
                             clash=bool(clash), confidence=mail.get("confidence")))
            if point is not None and not clash:
                stops.append({"arrive": when, "end": when + pd.Timedelta(minutes=EVENT_MINUTES), "point": point,
                              "name": place or "the event", "for": None, "moved": False, "lead": None})
        here, here_name, free_at = home[:2], "home", None
        for stop in sorted(stops, key=lambda x: x["arrive"]):
            if free_at is not None and free_at > stop["arrive"]:
                continue                    # overlaps the stop before: no way to be at both
            if stop["point"] != here:
                origin = (*here, here_name)
                trip = _trip(ctx, origin, (*stop["point"], stop["name"]), stop["arrive"],
                             stop["lead"] if here_name == "home" else None, late_target)
                if trip.get("way"):
                    target = f"for {stop['for']} at {stop['arrive']:%H:%M}" if stop["for"] else f"to {stop['name']} for {stop['arrive']:%H:%M}"
                    start_from = "" if here_name == "home" else f" from {here_name}"
                    rows.append(_row(day, trip["leave_by"], "trip", f"Leave by {trip['leave_by']:%H:%M}",
                                     f"{trip['way']}{start_from} {target}" + (" (first one cancelled)" if stop["moved"] else ""),
                                     "travel", **trip, arrive=stop["arrive"], origin=here_name, destination=stop["name"]))
            here, here_name, free_at = stop["point"], stop["name"], stop["end"]
        for t in (t for t in tasks if t["when"].date() == day):
            mail, when = t["mail"], t["when"]
            if t["linked"]:
                detail = f"Due by {t['course']} at {when:%H:%M}"
            else:
                detail = (f"Due {when:%H:%M}" if t["has_time"] else "Due today") + (f" · {t['course']}" if t["course"] else "")
            rows.append(_row(day, when if t["has_time"] else at(day, 23 * 60 + 59), "task", mail["subject"][:90], detail, "mail",
                             sender=mail["sender_name"], confidence=mail.get("confidence")))
    frame = pd.DataFrame(rows)
    if not len(frame):
        return frame
    order = {"note": 0, "trip": 1, "cancelled": 2, "session": 3, "event": 4, "task": 5}
    frame["_o"] = frame["kind"].map(order)
    frame["_t"] = pd.to_datetime(frame["when"], utc=True)
    return frame.sort_values(["day", "_t", "_o"]).drop(columns=["_o", "_t"]).reset_index(drop=True)


def _usual_lead(departures: pd.DataFrame | None, sessions: list[dict]) -> float | None:
    """How many minutes before the first session the student usually leaves home."""
    if departures is None or not len(departures):
        return None
    deps = departures[departures["placeKindRaw"] == "home"].copy()
    deps["date"] = pd.to_datetime(deps["date"])
    first = {}
    for s in sessions:
        first[s["weekday"]] = min(first.get(s["weekday"], 10**6), s["start"])
    leads = []
    for d in deps["date"]:
        swift = (d.isoweekday() % 7) + 1
        if swift in first:
            lead = first[swift] - (d.hour * 60 + d.minute)
            if 10 <= lead <= 180:
                leads.append(lead)
    return float(np.median(leads)) if leads else None


def mails_with_details(mails: pd.DataFrame, classifier, extractor) -> pd.DataFrame:
    """Mail with its predicted kind and extracted date, time, place and course."""
    if mails is None or not len(mails):
        return pd.DataFrame()
    pred = classifier.predict(mails)
    out = mails.copy()
    out["kind_pred"] = pred["kind_pred"].to_numpy()
    out["p_act"] = pred["p_act"].to_numpy()
    out["confidence"] = pred[[c for c in pred.columns if c.startswith("p_") and c != "p_act"]].max(axis=1).to_numpy()
    found = extractor.spans(out["text"].tolist())
    whens, places, courses, has_time = [], [], [], []
    from ..mail.extract import fields_from_spans

    for text, spans, received in zip(out["text"], found, out["received_at"]):
        fields = fields_from_spans(text, spans, pd.Timestamp(received).date())
        when = None
        if fields["date"]:
            t = time.fromisoformat(fields["time"]) if fields["time"] else time(9, 0)
            when = pd.Timestamp(datetime.combine(fields["date"], t), tz=config.TIMEZONE)
        whens.append(when)
        has_time.append(bool(fields["time"]))
        places.append(fields["place"])
        courses.append(fields["course"])
    out["when"], out["place"], out["course"], out["has_time"] = whens, places, courses, has_time
    return out


def forecast_context(export, journeys: pd.DataFrame, start: date, days: int) -> options.Context:
    try:
        hourly = weather_data.hourly(start - timedelta(days=1), start + timedelta(days=days))
    except Exception:
        hourly = pd.DataFrame()
    fares = None
    try:
        fares = FareModel.load()
    except FileNotFoundError:
        pass
    return options.Context(JourneyModel.load(), journeys, fares, F.exam_days(export), F.holiday_days(export), hourly)


# ---------------------------------------------------------------------------------------------
# Everything together, with the sources named


@dataclass
class Week:
    start: date
    days: int
    rows: pd.DataFrame
    sessions: list[dict]
    mails: pd.DataFrame
    sources: dict = field(default_factory=dict)


def home_and_college(export) -> tuple[tuple, tuple]:
    places = export.places
    home = places[places["kindRaw"] == "home"].iloc[0]
    college = places[places["kindRaw"] == "work"].iloc[0]
    return ((float(home["latitude"]), float(home["longitude"]), "Home"),
            (float(college["latitude"]), float(college["longitude"]), "College"))


def my_week(start: date | None = None, days: int = 7, mail: str = "auto", classifier=None, extractor=None,
            travel=None) -> Week:
    """The week from the student's own data, each part from the best source there is:

    * sessions — the schedule saved from a timetable photo, else PathOS's schedule;
    * mail — the inbox fetched from their mailbox, else the mail in PathOS's export; the sample
      inbox only when asked for (`mail="sample"`), and then labelled as made up;
    * travel — models trained on their logged journeys, else on the simulated semester.

    `travel` is (export, source, journeys), when the caller has them loaded already.
    """
    from .. import sources, state
    from ..mail import data as mail_data
    from ..mail import inbox as inbox_mod
    from ..travel import features

    start = start or date.today()
    if travel:
        export, travel_source, journeys = travel
    else:
        export, travel_source = sources.for_travel()
        journeys = features.build(export)
    real = sources.real()
    places_export = real if real is not None and len(real.places) else export
    home, college = home_and_college(places_export)
    sessions, session_source = sources.weekly_sessions()

    if mail == "sample":
        sample = mail_data.from_synthetic(150, seed=99, start=start - timedelta(days=6), end=start + timedelta(days=1))
        frame = inbox_mod.read(sample[sample["received_at"].dt.date <= start], classifier, extractor)
        mail_source = "Sample inbox (made up, to show the flow)"
    else:
        saved = state.inbox()
        if saved is not None:
            frame, meta = saved
            mail_source = f"{meta['source'][0].upper()}{meta['source'][1:]}, fetched {meta['fetched_at'][:16].replace('T', ' ')}"
        elif real is not None and len(real.mail):
            frame = inbox_mod.read(inbox_mod.from_pathos(real), classifier, extractor)
            last = pd.to_datetime(real.mail["receivedAt"]).max()
            mail_source = f"PathOS backup ({len(real.mail)} mails, up to {last:%d %b})"
        else:
            frame, mail_source = pd.DataFrame(), "No mail yet"

    ctx = forecast_context(export, journeys, start, days)
    habit = [{"weekday": int(r.weekday), "start": int(r.startMinutes)} for r in export.sessions.itertuples()]
    own = real if travel_source.startswith("real") else None
    departures = own.departures if own is not None else None
    rows = build(sessions, frame, ctx, home, college, start, days, departures, habit_sessions=habit,
                 saved_places=saved_places(places_export))
    return Week(start, days, rows, sessions, frame,
                {"schedule": session_source, "mail": mail_source, "travel": travel_source})


def describe(week: Week | pd.DataFrame) -> str:
    rows = week.rows if isinstance(week, Week) else week
    lines = []
    if isinstance(week, Week):
        lines += [f"Schedule: {week.sources['schedule']}", f"Mail: {week.sources['mail']}",
                  f"Travel: {week.sources['travel']}", ""]
    if rows.empty:
        return "\n".join(lines + ["Nothing this week."])
    for day, part in rows.groupby("day", sort=True):
        lines.append(pd.Timestamp(day).strftime("%A %d %b"))
        for _, row in part.iterrows():
            extra = ""
            if row["kind"] == "trip":
                extra = f" · ₹{row['fare_rs']:.0f} · {row['co2_kg']:.2f} kg CO2 · {row['p50_min']:.0f}–{row['p90_min']:.0f} min"
                if row.get("late_risk_usual") is not None and not pd.isna(row.get("late_risk_usual")):
                    extra += f" · {row['late_risk_usual']:.0%} late at your usual time"
            lines.append(f"  {row['kind']:9s} {row['title']} — {row['detail']}")
            if extra:
                lines[-1] += extra
    return "\n".join(lines)
