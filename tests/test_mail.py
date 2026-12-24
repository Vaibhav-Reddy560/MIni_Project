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


def _labels_file(tmp_path, rows):
    import pandas as pd
    path = tmp_path / "mail_kinds.csv"
    pd.DataFrame(rows, columns=["messageID", "kind", "labeller", "note"]).to_csv(path, index=False)
    return path


def test_the_students_label_wins_over_a_draft(tmp_path):
    from ontime.mail import data
    path = _labels_file(tmp_path, [["a", "ignore", "draft", ""], ["a", "event", "student", ""], ["b", "task", "draft", ""]])
    got = data.labels(path).set_index("messageID")
    assert got.loc["a", "kind"] == "event" and got.loc["a", "labeller"] == "student"
    assert got.loc["b", "labeller"] == "draft"


def test_real_sets_use_drafts_until_the_student_has_labelled_enough():
    import pandas as pd
    from ontime.mail import data, pipeline
    n = pipeline.MIN_CONFIRMED
    real = pd.DataFrame({"kind": ["event"] * (n + 5), "kind_by": [data.STUDENT] * (n - 1) + ["draft"] * 6,
                         "act": [1.0, 0.0] + [float("nan")] * (n + 3)})
    chosen, decided, summary = pipeline.real_sets(real)
    assert len(chosen) == n + 5 and summary["labels"].startswith("drafts")
    assert summary["added"] == 1 and summary["dismissed"] == 1 and len(decided) == 2
    real.loc[real.index[-1], "kind_by"] = data.STUDENT
    chosen, _, summary = pipeline.real_sets(real)
    assert len(chosen) == n and summary["labels"] == "the student's own"


def test_labels_rank_student_over_assistant_over_draft(tmp_path):
    from ontime.mail import data
    path = _labels_file(tmp_path, [["a", "event", "student", ""], ["a", "task", "assistant", ""],
                                   ["b", "ignore", "draft", ""], ["b", "update", "assistant", ""]])
    got = data.labels(path).set_index("messageID")
    assert got.loc["a", "labeller"] == "student" and got.loc["a", "kind"] == "event"
    assert got.loc["b", "labeller"] == "assistant" and got.loc["b", "kind"] == "update"


def test_real_sets_use_the_assistants_labels_until_the_student_has_enough():
    import pandas as pd
    from ontime.mail import data, pipeline
    n = pipeline.MIN_CONFIRMED
    real = pd.DataFrame({"kind": ["event"] * (2 * n + 3),
                         "kind_by": [data.ASSISTANT] * n + [data.STUDENT] * (n - 1) + ["draft"] * 4,
                         "act": [float("nan")] * (2 * n + 3)})
    chosen, _, summary = pipeline.real_sets(real)
    assert len(chosen) == n and summary["labels"] == pipeline.LABELS_ASSISTANT
    assert summary["by_assistant"] == n and summary["confirmed_by_student"] == n - 1 and summary["drafts"] == 4
    real.loc[real.index[-1], "kind_by"] = data.STUDENT
    chosen, _, summary = pipeline.real_sets(real)
    assert len(chosen) == n and summary["labels"] == pipeline.LABELS_STUDENT


def test_label_queue_puts_drafts_first_and_leaves_out_what_is_done():
    import pandas as pd
    from ontime.mail import data, label
    real = pd.DataFrame({"id": list("abcdef"), "kind": ["task", "event", None, None, None, None],
                         "kind_by": ["draft", data.STUDENT, None, None, None, None],
                         "received_at": pd.date_range("2026-10-01", periods=6, freq="D")})
    todo = label.queue(real, n=3)
    assert todo["id"].iloc[0] == "a" and "b" not in set(todo["id"]) and len(todo) == 3


def test_saving_a_label_replaces_the_students_earlier_answer(tmp_path):
    import pandas as pd
    from ontime.mail import data, label
    path = _labels_file(tmp_path, [["a", "ignore", "draft", ""]])
    label._save(path, "a", "task")
    label._save(path, "a", "event")
    frame = pd.read_csv(path, dtype=str)
    assert len(frame) == 2 and data.labels(path).set_index("messageID").loc["a", "kind"] == "event"
    label._save(path, "a", None)
    assert data.labels(path).set_index("messageID").loc["a", "labeller"] == "draft"


def test_a_calendar_day_beats_a_bare_weekday():
    from ontime.mail.extract import fields_from_spans
    text = "CIE-2 on Monday. It will be held on Monday, 4 January at 10:00 AM."
    a = text.index("Monday"); b = a + len("Monday")
    c = text.index("Monday, 4 January"); d = c + len("Monday, 4 January")
    fields = fields_from_spans(text, [(a, b, "DATE"), (c, d, "DATE")], date(2026, 12, 28))
    assert fields["date"] == date(2027, 1, 4)
    assert fields_from_spans("Quiz on Friday", [(8, 14, "DATE")], date(2026, 12, 28))["date"] == date(2027, 1, 1)
