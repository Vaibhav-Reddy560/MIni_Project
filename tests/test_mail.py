from datetime import date

from ontime.mail import dates, extract, rules, synth


def test_rules_decision_table():
    assert rules.kind(True, "Assignment submission due Friday") == "task"
    assert rules.kind(True, "Invitation to the seminar") == "event"
    assert rules.kind(False, "Workshop next month") == "update"
    assert rules.kind(False, "Flat 40% off") == "ignore"
    assert rules.kind(True, "manifest of residue") == "ignore"        # whole words only


def test_dates_explicit_beats_weekday_and_relatives_resolve():
    received = date(2026, 11, 25)                                     # a Wednesday
    assert dates.parse_date("Friday, 4 Dec", received) == date(2026, 12, 4)
    assert dates.parse_date("this Friday", received) == date(2026, 11, 27)
    assert dates.parse_date("tomorrow", received) == date(2026, 11, 26)
    assert dates.parse_date("04/12/2026", received) == date(2026, 12, 4)
    assert dates.parse_date("2 Jan", received) == date(2027, 1, 2)     # no year: the next one


def test_times():
    assert dates.parse_time("11:59 PM") == "23:59"
    assert dates.parse_time("9.30 AM") == "09:30"
    assert dates.parse_time("14:30") == "14:30"
    assert dates.parse_time("2 pm") == "14:00"


def test_synthetic_spans_point_at_their_text():
    frame = synth.generate(300, seed=3)
    for text, spans in zip(frame["text"], frame["spans"]):
        for a, b, kind in spans:
            assert 0 <= a < b <= len(text) and text[a:b].strip() == text[a:b]


def test_span_f1():
    gold = [[(0, 5, "DATE"), (10, 14, "TIME")]]
    assert extract.span_f1(gold, gold)["ALL"]["f1"] == 1.0
    assert extract.span_f1(gold, [[(0, 5, "DATE")]])["ALL"]["recall"] == 0.5


def test_cut_mail_keeps_only_spans_that_still_point_at_their_words():
    from ontime.mail import data

    frame = data.from_synthetic(400, seed=5)
    for text, spans in zip(frame["text"], frame["spans"]):
        for a, b, kind in spans:
            # Every label starts and ends on a word boundary: no "gala, start" for Koramangala.
            assert a == 0 or not text[a - 1].isalnum()
            assert b == len(text) or not text[b].isalnum()


def test_snap_widens_a_tag_to_whole_words():
    text = "Join us at CSE Seminar Hall tomorrow"
    a = text.index("nar Hall")
    assert extract.snap(text, [(a, a + 8, "PLACE")]) == [(text.index("Seminar"), text.index(" tomorrow"), "PLACE")]
