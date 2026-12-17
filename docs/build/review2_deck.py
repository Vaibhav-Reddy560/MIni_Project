"""The Review 2 deck, built on the Review 1 deck (same template, same look).

    python docs/build/review2_deck.py REVIEW1.pptx OUT.pptx [DEMO_SCREENSHOT.png]

Keeps the introduction, objectives, designs, tools and references; drops the literature tables and the
Review 1 progress slide; adds implementation, results, objectives met and conclusion slides."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from common import FIGURES, load, mail_label_note, numbers, test_count

RED, BLUE, INK, GREY, CARD = RGBColor(0xC0, 0, 0), RGBColor(0, 0x48, 0x7E), RGBColor(0x1F, 0x1F, 0x1F), \
    RGBColor(0x59, 0x59, 0x59), RGBColor(0xF2, 0xF2, 0xF2)
FONT = "Times New Roman"


def _font(run, size, bold=False, colour=INK, italic=False):
    run.font.name, run.font.size, run.font.bold, run.font.italic = FONT, Pt(size), bold, italic
    run.font.color.rgb = colour


def new_slide(prs, like, title):
    """A slide with the same layout, title bar, footer and number as `like`."""
    slide = prs.slides.add_slide(like.slide_layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    for shape in like.shapes:
        if shape.is_placeholder:
            slide.shapes._spTree.append(copy.deepcopy(shape._element))
    for shape in slide.shapes:
        if shape.is_placeholder and shape.placeholder_format.type is not None and "Footer" not in shape.name \
                and "Slide Number" not in shape.name:
            run = shape.text_frame.paragraphs[0].runs[0]
            run.text = title
            for extra in shape.text_frame.paragraphs[0].runs[1:]:
                extra._r.getparent().remove(extra._r)
    return slide


def bullets(slide, x, y, w, h, items, size=15, gap=6):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, (lead, text) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", "256032"); pPr.set("indent", "-256032")
        for tag in ("a:buClr", "a:buFont", "a:buChar"):
            pass
        buClr = pPr.makeelement(qn("a:buClr"), {}); clr = buClr.makeelement(qn("a:srgbClr"), {"val": "00487E"}); buClr.append(clr)
        buFont = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
        buChar = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        for el in (buClr, buFont, buChar):
            pPr.append(el)
        p.space_after = Pt(gap)
        if lead:
            r = p.add_run(); r.text = lead; _font(r, size, True, BLUE)
        r = p.add_run(); r.text = text; _font(r, size)
    return box


def text(slide, x, y, w, h, lines, size=13, colour=GREY, align=PP_ALIGN.LEFT, bold=False, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = line; _font(r, size, bold, colour, italic)
    return box


def card(slide, x, y, w, h, big, label, sub=""):
    from pptx.enum.shapes import MSO_SHAPE
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.12
    shape.fill.solid(); shape.fill.fore_color.rgb = CARD
    shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, (t, size, bold, colour) in enumerate([(big, 32, True, RED), (label, 14, True, INK), (sub, 11.5, False, GREY)]):
        if not t:
            continue
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = t; _font(r, size, bold, colour)
    return shape


def table(slide, x, y, w, rows, widths, size=12.5, ours=None, row_h=0.36):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    for j, width in enumerate(widths):
        tbl.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else (CARD if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(value)
            _font(r, size, i == 0 or (ours is not None and i == ours), RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK)
    return shape


def picture(slide, path, x, y, w=None, h=None, caption=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if caption:
        text(slide, x, y + Emu(pic.height).inches + 0.02, Emu(pic.width).inches, 0.35, caption, 11, GREY, PP_ALIGN.CENTER, italic=True)
    return pic


def set_text(shape, lines):
    """Replace a text box's text, keeping the first run's formatting for every line."""
    tf = shape.text_frame
    model = copy.deepcopy(tf.paragraphs[0]._p)
    for p in list(tf.paragraphs):
        p._p.getparent().remove(p._p)
    body = tf._txBody
    for line in lines:
        p = copy.deepcopy(model)
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        runs[0].find(qn("a:t")).text = line
        body.append(p)


def build(src: str, dst: str, screenshot: str | None = None) -> None:
    n = numbers()
    tt = load("timetable")["readers"]
    m = load("mail")
    prs = Presentation(src)
    s = list(prs.slides)
    title, agenda, intro, lit1, lit2, objectives, reqs, hld, lld, tools, progress, refs, questions, thanks = s
    like = hld

    # Title slide: Review 2; the date is left for the team.
    for shape in title.shapes:
        if shape.has_text_frame and "Review - 1" in shape.text_frame.text:
            set_text(shape, ["Review - 2", "Date: "])

    # Tools: the title and the test count.
    for shape in tools.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip() == "Modern Tools Identification":
            shape.text_frame.paragraphs[0].runs[0].text = "Tools and Technologies Used"
    for shape in tools.shapes:
        if shape.has_text_frame and "automated tests" in shape.text_frame.text:
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    r.text = r.text.replace("34 automated tests", f"{test_count()} automated tests")

    # Implementation
    imp_tt = new_slide(prs, like, "Implementation – Timetable Recognition")
    bullets(imp_tt, 0.45, 0.95, 5.6, 5.8, [
        ("Training data: ", "2,500 drawn timetables, then 3,000 harder ones (fonts, layouts, rulings, tilt, blur, "
                            "shadow), each with its answer key; 150 unseen styles kept for testing."),
        ("Detection and structure: ", "Microsoft's Table Transformer (DETR), both models fine-tuned (6 + 4 epochs, "
                                      "laptop GPU)."),
        ("Grid: ", "a fully ruled table is read off its printed lines (OpenCV); any other by the structure model."),
        ("Reading: ", "Apple Vision OCR per cell; unsure cells re-read and flagged for a check."),
        ("Parser: ", "days, times, merged cells and electives become sessions: day, start, end, subject, room."),
    ], size=16, gap=12)
    picture(imp_tt, FIGURES / "timetable_readings.png", 6.35, 0.95, h=5.45,
            caption="Grid found on two real timetables: ours (top) and another college's")

    imp_mail = new_slide(prs, like, "Implementation – E-mail Understanding")
    bullets(imp_mail, 0.45, 0.95, 6.3, 5.8, [
        ("Training data: ", f"a synthetic inbox for a Bengaluru student: {n['mail_train']:,} mails to train on, "
                            f"{n['mail_test']:,} for testing from templates kept out of training; real mail only tests."),
        ("Classifier: ", "DistilBERT with two heads: the kind of mail (event, task, update, ignore) and whether the "
                         "student will act on it."),
        ("Detail tagger: ", "a second DistilBERT tags date, time, place and course; dates like \"next Friday\" "
                            "resolved, courses matched to the timetable."),
        ("Baselines: ", "PathOS's keyword rules and on-device model, TF-IDF + logistic regression, and a local "
                        "LLM (Qwen2.5-1.5B), zero- and few-shot."),
        ("Active learning: ", "the classifier picks the mails it is least sure of for the student to label next."),
        ("Mailboxes: ", "college and personal, read-only over IMAP; password in the macOS Keychain."),
    ], size=15, gap=9)
    picture(imp_mail, FIGURES / "mail_active_learning.png", 7.0, 1.2, w=5.9,
            caption="Labels chosen by uncertainty beat random labels")

    imp_tr = new_slide(prs, like, "Implementation – Travel-Time Prediction")
    bullets(imp_tr, 0.45, 0.95, 6.0, 5.8, [
        ("Data: ", f"{n['tr_trips']} real trips and {n['fare_receipts']} ride receipts from PathOS (read-only), "
                   "Open-Meteo weather; a simulated semester to test rain and peak-hour delays."),
        ("Target: ", "log(actual ÷ planned): the model corrects the planner's estimate rather than replacing it."),
        ("Model: ", "LightGBM, features chosen on earlier weeks only; ridge and random forest as baselines."),
        ("Testing: ", "walk-forward by week: train on the past, test on the next week."),
        ("Safe leave-by time: ", "a conformal P90 bound, scaled by mode and rain, recent weeks weighted more."),
        ("Also: ", "fare per vehicle, the chance of arriving late, time left mid-trip."),
    ], size=15.5, gap=11)
    picture(imp_tr, FIGURES / "travel_shap_summary.png", 6.75, 0.95, h=5.5,
            caption="What moves the prediction (SHAP)")

    plan = new_slide(prs, like, "Integration – Weekly Planner and Demo")
    bullets(plan, 0.45, 0.95, 6.1 if screenshot else 12.4, 5.8, [
        ("The week: ", "timetable sessions, minus classes cancelled by mail, plus events and tasks found in mail."),
        ("For each: ", "a leave-by time from the P90 bound, the route (walk, auto, metro) and the fare."),
        ("Demo (Gradio, on the laptop): ", "My week, Timetable, Mail, Getting there, and How well it works."),
        ("One command: ", "ontime runs every step; dvc repro rebuilds data, models and results; MLflow logs "
                          f"every experiment; {test_count()} automated tests."),
        ("Privacy: ", "every model runs on the laptop; mail is read-only; PathOS is never changed."),
    ], size=16, gap=12)
    if screenshot:
        picture(plan, screenshot, 6.75, 0.95, w=6.15, caption="The demo's results page, from the saved results")

    # Results
    res_tt = new_slide(prs, like, "Results – Timetable Recognition")
    f1 = lambda reader, key: f"{tt[key][reader]['full']['f1']:.3f}"
    table(res_tt, 0.45, 1.0, 8.2, [
        ["Sessions F1", "150 unseen styles", "Our schedule, 6 college styles", "2 real photos"],
        ["PathOS's reader (today)", f1("pathos_reader", "synthetic_heldout"), f1("pathos_reader", "real_schedule"), f1("pathos_reader", "real_photos")],
        ["Table Transformer, pretrained", f1("tatr_pretrained", "synthetic_heldout"), f1("tatr_pretrained", "real_schedule"), f1("tatr_pretrained", "real_photos")],
        ["Table Transformer, fine-tuned (ours)", f1("tatr_finetuned", "synthetic_heldout"), f1("tatr_finetuned", "real_schedule"), f1("tatr_finetuned", "real_photos")],
    ], [3.05, 1.6, 2.05, 1.5], size=13, ours=3, row_h=0.5)
    st = n["tt_structure"]["finetuned"]
    bullets(res_tt, 0.45, 3.25, 8.2, 3.5, [
        ("A session counts ", "only if its day, start, end and subject are all right."),
        ("Failure analysis: ", "monospace fonts, tables ruled only horizontally and pages with a faculty table were "
                               f"weakest; a second round and the ruled-line grid took F1 {n['tt_round1']:.3f} → "
                               f"{n['tt_heldout_f1']:.3f}."),
        ("Structure found: ", f"rows {st['row_recall']:.0%}, columns {st['column_recall']:.0%}, merged cells "
                              f"{st['spanning_recall']:.0%} recall (pretrained: {n['tt_structure']['pretrained']['spanning_recall']:.0%})."),
        ("Flags: ", "cells the model is unsure of are flagged; 56% of flagged sessions were really misread, against 12% overall."),
    ], size=13.5)
    card(res_tt, 9.0, 1.0, 3.9, 2.6, f"{n['tt_photos_sessions']} / {n['tt_photos_sessions']}",
         "sessions read on two real timetables", "28 on ours, 22 on another college's")
    card(res_tt, 9.0, 3.85, 3.9, 2.6, f"{n['tt_heldout_perfect']} / {n['tt_heldout_n']}",
         "unseen timetables read perfectly", f"PathOS's reader: {n['tt_heldout_pathos_perfect']} / {n['tt_heldout_n']}")

    res_mail = new_slide(prs, like, "Results – E-mail Understanding")
    real, syn = m["kind"]["real"], m["kind"]["synthetic_heldout"]
    sample = m["kind"].get("synthetic_heldout_sample", {})
    llm_key = max((k for k in ("local_llm_zero_shot", "local_llm_few_shot") if k in real), key=lambda k: real[k]["macro_f1"], default=None)
    rows = [["Model", f"Real mail accuracy ({n['mail_real_n']})", "Real macro-F1", f"Held-out macro-F1 ({n['mail_test']:,})"]]
    for label, key in [("PathOS keyword rules (today)", "pathos_rules"), ("PathOS on-device model (today)", "pathos_on_device_model"),
                       ("Local LLM, Qwen2.5-1.5B", llm_key), ("TF-IDF + logistic regression", "tfidf_logreg"),
                       ("DistilBERT, fine-tuned (ours)", "distilbert")]:
        if key is None or key not in real:
            continue
        held = syn.get(key) or sample.get(key)
        rows.append([label, f"{real[key]['accuracy']:.1%}", f"{real[key]['macro_f1']:.3f}", f"{held['macro_f1']:.3f}" if held else "—"])
    table(res_mail, 0.45, 1.0, 8.6, rows, [3.2, 1.95, 1.5, 1.95], size=13, ours=len(rows) - 1, row_h=0.46)
    fields = n["mail_fields"]
    rules = m["extraction"]["fields"]["rules"]
    bullets(res_mail, 0.45, 1.15 + 0.46 * len(rows), 8.6, 3.0, [
        ("Details: ", f"span F1 {n['mail_span_f1']:.2f}; place right {fields['place']:.0%} and course {fields['course']:.0%} "
                      f"(PathOS's rules: {rules['place']:.0%} and {rules['course']:.0%})."),
        ("Real labels: ", f"{n['mail_real_n']} of the student's mails, never trained on{mail_label_note(n)}."),
        ("Where it slips: ", f"newsletters read as updates ({n['mail_real_as'][('ignore', 'update')]} of "
                             f"{n['mail_real_count']['ignore']}); job posts read as events ({n['mail_real_as'][('task', 'event')]} "
                             f"of {n['mail_real_count']['task']}); every event found ({n['mail_real_right']['event']} of "
                             f"{n['mail_real_count']['event']})."),
        ("Will the student act on it: ", f"AUC {n['mail_act_auc']:.2f} on held-out mail; on real mail only "
                                         f"{n['mail_added']} of {n['mail_decided']} decided mails were added, too few to judge."),
        ("General models ", "(PathOS's on-device model, the LLM) rarely say \"ignore\": they don't know what this "
                            "student ignores."),
    ], size=13.5)
    card(res_mail, 9.35, 1.0, 3.55, 2.6, f"{n['mail_real_acc']:.0%}", "of real mail classified correctly",
         f"PathOS's keyword rules: {n['mail_real_rules_acc']:.0%}")
    card(res_mail, 9.35, 3.85, 3.55, 2.6, f"{n['mail_al_unc_100']:.2f}", "macro-F1 from 100 labels chosen by uncertainty",
         f"100 random labels: {n['mail_al_rand_100']:.2f}")

    res_tr = new_slide(prs, like, "Results – Travel-Time Prediction")
    c = n["tr_cmp"]
    js = load("travel_journey_simulated")
    def vs(key):
        if key not in c:
            return "—"
        sig = "significant" if c[key]["significant"] else "not significant"
        return f"{c[key]['mean_diff_min']:+.2f} min, p {c[key]['wilcoxon_p']:.2f} ({sig})"
    rows = [["Method", f"Real trips: MAE (min)", "Within ±5 min", "LightGBM's difference", "Simulated semester: MAE"]]
    for label, key in [("Planner (map estimate)", "planner"), ("PathOS's learned rule (today)", "pathos_rule"),
                       ("Ridge regression", "ridge"), ("Random forest", "random_forest"), ("LightGBM (ours)", "lightgbm")]:
        sim = f"{js['scores'][key]['mae_min']:.2f}" if js and key in js["scores"] else "—"
        rows.append([label, f"{n['tr_' + key]:.2f}", f"{load('travel_journey')['scores'][key]['within_5min_pct']:.0f}%",
                     "—" if key == "lightgbm" else vs(key), sim])
    table(res_tr, 0.45, 1.0, 12.45, rows, [3.0, 2.05, 1.6, 3.55, 2.25], size=13, ours=5, row_h=0.42)
    sc = n.get("sim_cmp", {})
    bullets(res_tr, 0.45, 3.75, 7.0, 3.1, [
        ("Real trips: ", f"{n['tr_trips']} trips, {n['tr_tested']} tested over {n['tr_weeks']} weeks. LightGBM is closest "
                         f"on average, but the gain over the planner is within noise: the planner is already good on "
                         "short commutes."),
        ("Simulated semester: ", (f"with larger rain and peak delays, LightGBM is {-sc['planner']['mean_diff_min']:.1f} min a trip "
                                  f"better than the planner and {-sc['pathos_rule']['mean_diff_min']:.1f} min better than "
                                  "PathOS's rule (both p < 0.05).") if sc else "not run."),
        ("Ties with random forest; ", f"with this few trips, the planned time alone did as well ({n['tr_ablation']['planned time only']:.2f} min)."),
    ], size=13.5)
    picture(res_tr, FIGURES / "travel_predicted_vs_actual.png", 7.7, 3.75, w=5.2, caption="Predicted vs actual, real test trips")

    res_more = new_slide(prs, like, "Results – Leave-By Bound, Fares and More")
    late = load("travel_late")["scores"]
    table(res_more, 0.45, 1.0, 7.6, [
        ["Check", "Data", "Result"],
        ["P90 leave-by bound", f"{n['tr_tested']} real trips", f"covers {n['tr_p90']:.0f}% (target 90%); quantile model alone {n['tr_p90_raw']:.0f}%"],
        ["Fares", f"{load('travel_fares')['tested']} real receipts", f"₹{n['fare']['ridge']:.1f} error (PathOS's rule ₹{n['fare']['pathos_rule']:.1f}, tariff ₹{n['fare']['tariff_only']:.1f})"],
        ["Arriving late", f"simulated, {n['late_days']} mornings", f"Brier {n['late']['two_step']:.3f} vs {n['late']['base_rate']:.3f} base rate; AUC {late['two_step']['roc_auc']:.2f}"],
        ["Time left mid-trip", f"simulated, {n['mid_n']} stops", f"{n['mid']['midtrip_p50']:.1f} min error vs {n['mid']['planner']:.1f} for the planner"],
        ["At scale: NYC taxi, Jan 2025", f"{n['nyc_trips']:,} trips", f"{n['nyc']['lightgbm']:.2f} min vs {n['nyc']['planned']:.2f} planner, {n['nyc']['neighbour']:.2f} neighbours"],
    ], [2.2, 1.9, 3.5], size=12.5, row_h=0.62)
    bullets(res_more, 0.45, 5.0, 7.6, 1.9, [
        ("Real late-arrival and mid-trip tests ", "need more college days: PathOS has logged arrivals at college only "
                                                  "since 30 Oct (18 usable mornings)."),
        ("NYC P90 covered 85%: ", "the test week ran slower than the calibration weeks; the bound holds only when "
                                  "weeks behave alike."),
    ], size=12.5)
    picture(res_more, FIGURES / "travel_p90_coverage.png", 8.35, 1.0, w=4.55, caption="P90 coverage by week, real trips")

    met = new_slide(prs, like, "Objectives Achieved")
    table(met, 0.45, 1.0, 12.45, [
        ["Objective", "Result", "PathOS today"],
        ["1. Timetable photo → weekly schedule", f"sessions F1 {n['tt_heldout_f1']:.3f} on unseen styles; both real timetables read fully",
         f"F1 {n['tt_heldout_pathos_f1']:.3f}"],
        ["2. Mail → events, tasks and updates, with details", f"{n['mail_real_acc']:.0%} of real mail right; details span F1 {n['mail_span_f1']:.2f}",
         f"{n['mail_real_rules_acc']:.0%} (keyword rules)"],
        ["3. Travel time with a safe leave-by bound", f"{n['tr_lightgbm']:.2f} min error; P90 covers {n['tr_p90']:.0f}% of real trips",
         f"{n['tr_pathos_rule']:.2f} min (learned rule)"],
        ["Integration", "weekly planner and demo working on live data; everything rebuilt by one command", "—"],
    ], [4.1, 5.95, 2.4], size=13.5, row_h=0.72)
    text(met, 0.45, 4.85, 12.45, 1.2, ["Every model was tested on data it never trained on, against the method PathOS uses "
                                        "today, with the real data kept for testing only."], 14, GREY)

    concl = new_slide(prs, like, "Conclusion and Future Work")
    text(concl, 0.45, 1.0, 6.1, 0.45, "Conclusion", 20, BLUE, bold=True)
    text(concl, 6.85, 1.0, 6.0, 0.45, "Future work", 20, BLUE, bold=True)
    bullets(concl, 0.45, 1.6, 6.1, 5.2, [
        ("", "All three modules beat the method PathOS uses today on data they never trained on."),
        ("", "Timetable and mail gains are large and clear; the travel gain is clear on the simulated semester and "
             "within noise on 60 real trips, where the planner is already close."),
        ("", "Everything runs on a laptop; mail is read-only and nothing leaves the machine."),
    ], size=17, gap=14)
    bullets(concl, 6.85, 1.6, 6.0, 5.2, [
        ("More real data: ", "a full semester of trips for real late-arrival and mid-trip tests; more labelled mail "
                             "and add/dismiss decisions."),
        ("In the app: ", "run the models on the iPhone (Core ML) so PathOS uses them directly."),
        ("Learning from the student: ", "feed confirmed labels back through active learning."),
        ("Wider testing: ", "timetables from more colleges."),
    ], size=17, gap=14)

    # Agenda
    for shape in agenda.shapes:
        if shape.has_text_frame and "Introduction" in shape.text_frame.text:
            set_text(shape, ["Introduction and Problem Statement", "Objectives and Scope", "High Level and Low Level Design",
                             "Implementation: timetable, e-mail, travel, weekly planner", "Tools Used",
                             "Results and Comparison with PathOS", "Objectives Achieved", "Conclusion and Future Work",
                             "References"])

    # Order: drop the literature tables, Review 1 requirements and progress slides.
    order = [title, agenda, intro, objectives, hld, lld, imp_tt, imp_mail, imp_tr, plan, tools,
             res_tt, res_mail, res_tr, res_more, met, concl, refs, questions, thanks]
    ids = prs.slides._sldIdLst
    by_part = {id(prs.part.related_part(sld.rId)): sld for sld in list(ids)}
    keep = {id(sl.part) for sl in order}
    for part_id, sld in by_part.items():
        ids.remove(sld)
        if part_id not in keep:
            prs.part.drop_rel(sld.rId)
    for sl in order:
        ids.append(by_part[id(sl.part)])
    prs.save(dst)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
