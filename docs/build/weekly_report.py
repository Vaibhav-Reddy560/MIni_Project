"""Fills weeks 7–14 of the mentor's weekly-report template (weeks 1–6 were filled for Review 1).

    python docs/build/weekly_report.py IN.docx OUT.docx

IN is the report with weeks 1–6 filled; running it again on its own output replaces weeks 7–14."""
from __future__ import annotations

import copy
import sys

import docx
from docx.oxml.ns import qn

from common import mail_senders, p_text, mail_label_note, numbers, test_count


def weeks(n: dict) -> dict[int, list[tuple[str, str]]]:
    c = n["tr_cmp"]
    note = mail_label_note(n, inside=True)
    sim = (f" On the simulated semester, where rain and peak-hour delays are larger, LightGBM was "
           f"{-n['sim_cmp']['planner']['mean_diff_min']:.1f} min a trip better than the planner "
           f"({p_text(n['sim_cmp']['planner']['wilcoxon_p'])})." if "sim_cmp" in n else "")
    return {
        7: [("Three modules in parallel, one per member: data", ""),
            ("Timetable (G. Shivam): ", "a generator that draws timetables in many fonts, layouts and rulings, with "
             "photo distortions (tilt, blur, shadow), each with its answer key; 2,500 pages for the first round."),
            ("E-mail (Karthik Reddy B P): ", f"a synthetic inbox for a Bengaluru student (classes, exams, fees, orders, "
             f"rides, promotions): {n['mail_train']:,} mails for training, {n['mail_test']:,} for testing, from templates "
             "kept out of training; college and personal mail read-only over IMAP, password in the macOS Keychain."),
            ("Travel (M. Vaibhav): ", "trips, departures and ride receipts read from the PathOS backup (read-only); "
             "weather from Open-Meteo; features for hour, weekday, peak, rain, distance, mode and route history.")],
        8: [("Three modules in parallel: models", ""),
            ("Timetable: ", "Microsoft's Table Transformer (DETR): its table detector finds the table and its structure "
             "model, fine-tuned for 6 epochs (PyTorch on the Mac's Apple GPU), finds rows, columns and merged cells; "
             "Apple Vision OCR reads each cell and a parser turns the grid "
             "into sessions (day, start, end, subject, room), including merged cells and electives."),
            ("E-mail: ", "DistilBERT fine-tuned with two heads (kind of mail: event, task, update or ignore; and "
             "whether the student will act on it); a second DistilBERT tags date, time, place and course."),
            ("Travel: ", "LightGBM predicts the ratio of actual to planned time, tested walk-forward by week (train on "
             "earlier weeks, test on the next; features chosen inside the training weeks only).")],
        9: [("Three modules in parallel: baselines and first results", ""),
            ("Timetable: ", f"first result: sessions F1 {n['tt_round1_ms']:.3f} on 150 unseen timetable styles, with the "
             "fine-tuned structure model and Microsoft's own table detector."),
            ("E-mail: ", "baselines: PathOS's keyword rules and on-device model, TF-IDF with logistic regression, and "
             "a local LLM (Qwen2.5-1.5B), zero-shot and few-shot; active learning picks the mails to label next."),
            ("Travel: ", "ridge regression and a random forest as baselines; a conformal P90 bound (scaled by mode and "
             "rain) for a safe leave-by time, fares per vehicle, the chance of arriving late and the time left "
             "mid-trip.")],
        10: [("Integration – weekly planner and demo", ""),
             ("Weekly planner: ", "timetable sessions, minus classes cancelled by mail, plus events and tasks from "
              "mail, each with a leave-by time, route and fare."),
             ("Tools: ", "one command-line tool (ontime) runs every step; a Gradio demo on the Mac shows each module "
              "and the week."),
             ("Repeatability: ", "a DVC pipeline rebuilds data, models and results; MLflow records every experiment; "
              "pytest unit tests.")],
        11: [("Testing on real data and fixes", ""),
             ("Timetable: ", "failure analysis found monospace fonts, tables with few or no printed lines and pages with a "
              "second (faculty) table weakest. Fine-tuning the table detector, a second round on 3,000 harder pages, and "
              f"reading fully ruled grids off the printed lines took held-out F1 from {n['tt_round1_ms']:.3f} to {n['tt_heldout_f1']:.3f}. A clean-up "
              "step that had changed one room's number (CR-508 to CR-506) no longer swaps one digit for another."),
             ("E-mail: ", f"misaligned training spans fixed (detail extraction 0.77 → {n['mail_span_f1']:.2f} span F1); no real mail "
              "trained on, and real mail never used to choose settings."),
             ("Travel: ", "feature choice moved inside the walk-forward so test weeks are never seen; results from "
              "too few days (late arrival, time left mid-trip) are no longer reported on real data.")],
        12: [("Experimental results and discussion", ""),
             ("Timetable: ", f"sessions F1 {n['tt_heldout_f1']:.3f} on {n['tt_heldout_n']} unseen styles, against "
              f"{n['tt_heldout_pathos_f1']:.3f} for PathOS's reader; both real timetables read fully "
              f"({n['tt_photos_sessions']} of {n['tt_photos_sessions']} sessions)."),
             ("E-mail: ", f"{n['mail_real_acc']:.0%} of {n['mail_real_n']} real mails classified correctly "
              f"(macro-F1 {n['mail_real_f1']:.2f}; PathOS's rules {n['mail_real_rules_f1']:.2f}{note}"
              + (f"; {mail_senders(n)[0]['accuracy']:.0%} on senders the training inbox imitates, "
                 f"{mail_senders(n)[1]['accuracy']:.0%} on the rest" if mail_senders(n) else "")
              + f"); held-out macro-F1 "
              f"{n['mail_syn_f1']:.2f}; details {n['mail_span_f1']:.2f} span F1. Active learning: 100 labels chosen by "
              f"uncertainty reach {n['mail_al_unc_100']:.2f}, 100 random ones {n['mail_al_rand_100']:.2f}."),
             ("Travel: ", f"on {n['tr_tested']} of the student's real trips, {n['tr_lightgbm']:.1f} min mean error against "
              f"{n['tr_planner']:.1f} for the planner and {n['tr_pathos_rule']:.1f} for PathOS's rule; the gain over the "
              f"planner is not yet significant (p {c['planner']['wilcoxon_p']:.2f}).{sim} The P90 bound covers "
              f"{n['tr_p90']:.0f}% of real trips (target 90%). New York taxi check: {n['nyc']['lightgbm']:.1f} min "
              f"against {n['nyc']['planned']:.1f} on {n['nyc_trips']:,} trips."),
             ("Discussion: ", "with 168 trips, fewer features did better; more weeks of trips are needed before the "
              "model clearly beats the planner on this student's short commutes.")],
        13: [("Final working model", ""),
             ("End to end: ", "the student's own week built from a timetable photo, live mail and PathOS's trips, "
              "with a leave-by time for every class and event."),
             ("Checks: ", f"dvc repro rebuilds everything; {test_count()} unit tests pass; code, results and documents on GitHub."),
             ("Labelling: ", "real test mails labelled blind from the written definitions of the four kinds; a "
                             "labelling tool lets the student replace them with their own answers.")],
        14: [("Report writing and plagiarism check", ""),
             ("Report: ", "final project report and Review 2 presentation prepared from the saved results."),
             ("Plagiarism check: ", "the report to be run through the college's checker before submission.")],
    }


def chunks(items: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """Points split into table rows of at most LINES lines each (about CHARS characters a line in the
    description column), so no row is taller than some viewers will draw it."""
    lines = lambda item: -(-len(item[0] + item[1]) // CHARS)
    rows, current, used = [], [], 0
    for item in _split_long(items, lines):
        if current and used + lines(item) > LINES:
            rows.append(current)
            current, used = [], 0
        current.append(item)
        used += lines(item)
    return rows + [current]


CHARS, LINES = 36, 7


def _split_long(items, lines):
    """A point too long for one row goes on in the next, split between sentences."""
    out = []
    for lead, text in items:
        if lines((lead, text)) <= LINES:
            out.append((lead, text))
            continue
        piece = ""
        for sentence in text.replace("; ", ";\0").replace(". ", ".\0").split("\0"):
            trial = f"{piece} {sentence}".strip()
            if piece and lines((lead, trial)) > LINES:
                out.append((lead, piece))
                lead, piece = "", sentence
            else:
                piece = trial
        out.append((lead, piece))
    return out


def _write(cell, model_tcpr, model_p, items) -> None:
    tc = cell._tc
    if tc.tcPr is not None:
        tc.remove(tc.tcPr)
    tc.insert(0, copy.deepcopy(model_tcpr))
    for p in list(tc.findall(qn("w:p"))):
        tc.remove(p)
    for lead, text in items:
        p = copy.deepcopy(model_p)
        runs = p.findall(qn("w:r"))
        for r in runs[1:]:
            p.remove(r)
        first = runs[0]
        first.find(qn("w:t")).text = lead
        first.find(qn("w:t")).set(qn("xml:space"), "preserve")
        first.find(qn("w:rPr")).find(qn("w:b")).attrib.pop(qn("w:val"), None)       # lead-in (or heading) bold
        if text:
            second = copy.deepcopy(first)
            second.find(qn("w:t")).text = text
            second.find(qn("w:rPr")).find(qn("w:b")).set(qn("w:val"), "0")
            p.append(second)
        tc.append(p)


def fill(src: str, dst: str) -> None:
    from docx.table import _Row

    doc = docx.Document(src)
    table = doc.tables[1]
    # Undo an earlier run: rows that continue weeks 7–14 (merged week number) are removed first.
    def raw(tr):
        return "".join(t.text or "" for t in tr.tc_lst[0].iter(qn("w:t"))).strip().rstrip(".")

    def continues(tr):
        tcPr = tr.tc_lst[0].tcPr
        return tcPr is not None and tcPr.vMerge_val == "continue"

    for tr in list(table._tbl.tr_lst):
        if continues(tr):
            above = tr.getprevious()
            while above is not None and continues(above):
                above = above.getprevious()
            if above is not None and raw(above).isdigit() and int(raw(above)) >= 7:
                tr.getparent().remove(tr)
    rows = {}
    for row in table.rows:
        first = row.cells[0].text.strip().rstrip(".")
        if first.isdigit() and 7 <= int(first) <= 14:
            rows[int(first)] = row
    model_cell = next(r for r in table.rows if r.cells[0].text.strip().rstrip(".") == "6").cells[2]
    model_tcpr, model_p = model_cell._tc.tcPr, model_cell.paragraphs[1]._p
    content = weeks(numbers())
    for week, row in rows.items():
        parts = chunks(content[week])
        for tc in row._tr.tc_lst:
            tc.vMerge = None
        made = [row]
        for _ in parts[1:]:
            tr = copy.deepcopy(row._tr)
            made[-1]._tr.addnext(tr)
            made.append(_Row(tr, table))
        for i, (r, items) in enumerate(zip(made, parts)):
            _write(r.cells[2], model_tcpr, model_p, items)
            if len(made) > 1:
                for j, tc in enumerate(r._tr.tc_lst):
                    if j == 2:
                        continue
                    tc.vMerge = "restart" if i == 0 else "continue"
                    if i > 0:
                        for p in tc.findall(qn("w:p"))[1:]:
                            tc.remove(p)
                        for t in tc.iter(qn("w:t")):
                            t.text = ""
            # Every filled row is as tall as its text: the template's tall empty rows left gaps.
            height = r._tr.trPr.find(qn("w:trHeight")) if r._tr.trPr is not None else None
            if height is not None:
                height.set(qn("w:val"), "300")
    doc.save(dst)


if __name__ == "__main__":
    fill(sys.argv[1], sys.argv[2])
