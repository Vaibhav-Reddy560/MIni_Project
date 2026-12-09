"""How the three modules act on each other in the week: courses, cancellations, electives."""
from datetime import date

import pandas as pd

from ontime import config
from ontime.plan import weekly

SUBJECTS = ["RMD", "DAV", "DAV lab", "CNS", "SML", "DEL", "DEL lab", "IOT", "ITSMF", "KDD", "MPW", "EVS"]


def test_courses_in_mail_match_abbreviated_subjects():
    assert weekly.match_course("Deep Learning", "", SUBJECTS) == "DEL"
    assert weekly.match_course("Cryptography and Network Security", "", SUBJECTS) == "CNS"
    assert weekly.match_course("Internet of Things", "", SUBJECTS) == "IOT"
    assert weekly.match_course("Machine Learning", "", SUBJECTS) is None          # not SML: a word is missing
    assert weekly.match_course(None, "The DEL class tomorrow is cancelled", SUBJECTS) == "DEL"
    assert weekly.match_course("Computer Networks", "", ["Computer Networks", "Compiler Design"]) == "Computer Networks"
    assert weekly.match_course("CN", "", ["Computer Networks", "Compiler Design"]) == "Computer Networks"


def _mail(subject, body, kind, when, course=None):
    return {"subject": subject, "body": body, "kind_pred": kind, "when": when, "course": course,
            "received_at": pd.Timestamp("2026-11-29 18:00", tz=config.TIMEZONE), "sender_name": "Prof. Supriya P"}


def test_a_cancellation_mail_takes_that_session_off_its_day():
    sessions = [{"weekday": 2, "start": 675, "end": 730, "subject": "RMD"},
                {"weekday": 2, "start": 895, "end": 950, "subject": "DEL"}]
    monday = date(2026, 11, 30)
    mails = pd.DataFrame([_mail("Tomorrow's Deep Learning class is cancelled", "A make-up class will follow.", "update",
                                None, "Deep Learning")])
    out = weekly.cancellations(mails, sessions, monday, 7)
    assert list(out) == [(monday, "DEL")]
    closed = pd.DataFrame([_mail("Holiday declared", "College will remain closed on Monday.", "update",
                                 pd.Timestamp("2026-11-30 09:00", tz=config.TIMEZONE))])
    assert len(weekly.cancellations(closed, sessions, monday, 7)) == 2


def test_parallel_sessions_are_electives_in_one_row():
    groups = weekly._parallel([{"start": 785, "end": 840, "subject": s} for s in ("IOT", "ITSMF", "KDD")]
                              + [{"start": 675, "end": 730, "subject": "RMD"}])
    assert [len(g) for g in groups] == [1, 3]


def test_a_typed_time_means_today():
    from ontime import demo

    today = pd.Timestamp.now(tz=config.TIMEZONE).normalize()
    assert demo._parse_when("13:05") == today + pd.Timedelta(hours=13, minutes=5)
    assert demo._parse_when("2026-11-27 11:15") == pd.Timestamp("2026-11-27 11:15", tz=config.TIMEZONE)
    assert demo._parse_when("") is None
