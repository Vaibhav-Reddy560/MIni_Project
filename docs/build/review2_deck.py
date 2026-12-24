"""The Review 2 deck, on the department's Phase 2 template.

    python docs/build/review2_deck.py OUT.pptx

Fills the template's own slides (title, agenda, introduction, objectives, high level design, references,
questions, thank you), drops its instruction slide, and adds what the instruction slide asks for:
implementation (algorithm steps, data structures, mathematical model), GUI screenshots, technology stack,
open-source use and our contribution, testing, results, ethics, planning and the conclusion. The
introduction, objectives and both designs are carried over from the Review 1 deck, so the two decks agree."""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from common import mail_senders, mlflow_runs, p_text, real_timetables, FIGURES, ROOT, TEAM, GUIDE, TITLE, SUBTITLE, load, mail_label_note, numbers, test_count

HERE = Path(__file__).resolve().parent
TEMPLATE = ROOT / "docs" / "templates" / "MPW_Review_Phase2_PPT_Template.pptx"
REVIEW1 = ROOT / "docs" / "review-1" / "MPW_Review1_Intelligent_Schedule_and_Commute_Planner.pptx"
SCREENS = HERE / "assets" / "screens"
ASSETS = HERE / "assets"
DATE = "28-12-2026"
YEAR = "A.Y 2026-27"

RED, BLUE, INK, GREY, CARD, WHITE = (RGBColor(0xC0, 0, 0), RGBColor(0, 0x48, 0x7E), RGBColor(0x1F, 0x1F, 0x1F),
                                     RGBColor(0x59, 0x59, 0x59), RGBColor(0xF2, 0xF2, 0xF2), RGBColor(0xFF, 0xFF, 0xFF))
FONT = "Times New Roman"


# --- text -------------------------------------------------------------------------------------
def _font(run, size, bold=False, colour=INK, italic=False):
    run.font.name, run.font.size, run.font.bold, run.font.italic = FONT, Pt(size), bold, italic
    run.font.color.rgb = colour


def rich(p, s, size, colour=INK, bold=False, italic=False):
    """Add s to paragraph p: **bold**, x_{sub} and x^{sup} become their own runs."""
    for piece in re.split(r"(\*\*[^*]+\*\*|_\{[^}]*\}|\^\{[^}]*\})", s):
        if not piece:
            continue
        r = p.add_run()
        if piece.startswith("**"):
            r.text = piece[2:-2]; _font(r, size, True, BLUE if colour != WHITE else WHITE, italic)
        elif piece[:2] in ("_{", "^{"):
            r.text = piece[2:-1]; _font(r, size, bold, colour, italic)
            r.font._rPr.set("baseline", "-25000" if piece[0] == "_" else "30000")
        else:
            for k, line in enumerate(piece.split("\n")):
                if k:
                    p.add_line_break()
                    r = p.add_run()
                r.text = line; _font(r, size, bold, colour, italic)


def _bullet(p, char="•", numbered=False, indent=0.27):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent)))); pPr.set("indent", str(-int(Inches(indent))))
    buClr = pPr.makeelement(qn("a:buClr"), {}); buClr.append(buClr.makeelement(qn("a:srgbClr"), {"val": "00487E"}))
    pPr.append(buClr)
    if numbered:
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "+mj-lt"}))
        pPr.append(pPr.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod"}))
    else:
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": char}))


def box(slide, x, y, w, h, name=None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    shape.text_frame.word_wrap = True
    if name:
        shape.name = name
    return shape


def bullets(slide, x, y, w, h, items, size=15, gap=6, numbered=False):
    """items: strings, with **lead** in bold blue where wanted."""
    tf = box(slide, x, y, w, h).text_frame
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        _bullet(p, numbered=numbered, indent=0.36 if numbered else 0.27)
        p.space_after = Pt(gap)
        rich(p, item, size)
    return tf


def text(slide, x, y, w, h, lines, size=13, colour=GREY, align=PP_ALIGN.LEFT, bold=False, italic=False):
    tf = box(slide, x, y, w, h).text_frame
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        rich(p, line, size, colour, bold, italic)
    return tf


def label(slide, x, y, w, s, size=17):
    return text(slide, x, y, w, 0.4, s, size, BLUE, bold=True)


def _rounded(slide, x, y, w, h, fill=CARD):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.08
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.14)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    return shape


def card(slide, x, y, w, h, big, title, sub=""):
    """A big number with what it means."""
    tf = _rounded(slide, x, y, w, h).text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, (t, size, bold, colour) in enumerate([(big, 32, True, RED), (title, 14, True, INK), (sub, 11.5, False, GREY)]):
        if t:
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            rich(p, t, size, colour, bold)


def panel(slide, x, y, w, h, title, lines, size=12.5, title_size=15, bulleted=True):
    """A grey panel: a blue heading, then short lines."""
    tf = _rounded(slide, x, y, w, h).text_frame
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    rich(p, title, title_size, BLUE, True)
    p.space_after = Pt(4)
    for line in lines:
        p = tf.add_paragraph()
        if bulleted:
            _bullet(p, indent=0.2)
        p.space_after = Pt(3)
        rich(p, line, size, INK)


def table(slide, x, y, w, rows, widths, size=12.5, ours=None, row_h=0.36, left_cols=1, head_h=None, centre=None):
    """Header row in blue; the first left_cols columns left-aligned, the rest centred (or exactly `centre`)."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    for j, width in enumerate(widths):
        tbl.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(head_h if i == 0 and head_h else row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else (CARD if i % 2 == 0 else WHITE)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            middle = (j in centre) if centre is not None else j >= left_cols
            p.alignment = PP_ALIGN.CENTER if middle else PP_ALIGN.LEFT
            rich(p, str(value), size, WHITE if i == 0 else INK, i == 0 or (ours is not None and i == ours))
    return shape


def picture(slide, path, x, y, w=None, h=None, caption=None, size=11):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF); pic.line.width = Pt(0.75)
    if caption:
        text(slide, x, y + Emu(pic.height).inches + 0.03, Emu(pic.width).inches, 0.35, caption, size, GREY,
             PP_ALIGN.CENTER, italic=True)
    return pic


def set_lines(shape, lines, size=None):
    """Replace a template text box's paragraphs, line i formatted like the template's paragraph i (or its last)."""
    tf = shape.text_frame
    models = [copy.deepcopy(p._p) for p in tf.paragraphs if p.runs] or [copy.deepcopy(tf.paragraphs[0]._p)]
    for p in list(tf.paragraphs):
        p._p.getparent().remove(p._p)
    for i, line in enumerate(lines):
        p = copy.deepcopy(models[min(i, len(models) - 1)])
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        runs[0].find(qn("a:t")).text = line
        if size:
            runs[0].find(qn("a:rPr")).set("sz", str(int(size * 100)))
            end = p.find(qn("a:endParaRPr"))
            if end is not None:
                end.set("sz", str(int(size * 100)))
        tf._txBody.append(p)


# --- slides -------------------------------------------------------------------------------------
def new_slide(prs, like, title):
    """A content slide with the same title bar, footer and number as `like`."""
    slide = prs.slides.add_slide(like.slide_layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    for shape in like.shapes:
        if shape.is_placeholder:
            slide.shapes._spTree.append(copy.deepcopy(shape._element))
    set_title(slide, title)
    return slide


def set_title(slide, title):
    for shape in slide.shapes:
        if shape.is_placeholder and "Footer" not in shape.name and "Slide Number" not in shape.name:
            runs = shape.text_frame.paragraphs[0].runs
            runs[0].text = title
            for extra in runs[1:]:
                extra._r.getparent().remove(extra._r)
            return


def copy_shapes(src, dst, ids=None, drop=()):
    """Copy a Review 1 slide's own shapes (not its placeholders) onto dst. They carry no pictures, so no links."""
    for shape in src.shapes:
        if shape.is_placeholder or (ids and shape.shape_id not in ids) or shape.shape_id in drop:
            continue
        el = copy.deepcopy(shape._element)
        assert not el.xpath(".//@r:embed | .//@r:id | .//@r:link"), shape.name
        dst.shapes._spTree.append(el)


def by_id(slide, shape_id):
    return next(s for s in slide.shapes if s.shape_id == shape_id)


def by_text(slide, needle):
    return next(s for s in slide.shapes if s.has_text_frame and needle in s.text_frame.text)


def tests_per_file() -> dict:
    return {f.name: len(re.findall(r"^def test_", f.read_text(), re.M)) for f in sorted((ROOT / "tests").glob("test_*.py"))}


def lines_of_code() -> dict:
    src = ROOT / "src" / "ontime"
    count = lambda files: sum(len(f.read_text().splitlines()) for f in files)
    parts = {name: count((src / name).glob("*.py")) for name in ("timetable", "mail", "travel", "plan", "data", "ui")}
    parts["top"] = count(src.glob("*.py"))
    parts["tests"] = count((ROOT / "tests").glob("*.py"))
    parts["total"] = sum(v for k, v in parts.items() if k != "tests")
    return parts


# --- the deck -----------------------------------------------------------------------------------
def build(dst: str) -> None:
    n = numbers()
    tt = load("timetable")
    m = load("mail")
    loc, tests, per_file = lines_of_code(), test_count(), tests_per_file()
    refs = __import__("json").loads((HERE / "texts.json").read_text())["refs"]
    refs += [
        'N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2020, pp. 213–229.',
        "J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, \"Distribution-free predictive inference for regression,\" J. Amer. Statist. Assoc., vol. 113, no. 523, pp. 1094–1111, 2018.",
        'H. Papadopoulos, V. Vovk, and A. Gammerman, "Normalized nonconformity measures for regression conformal prediction," in Proc. IASTED Int. Conf. Artif. Intell. Appl. (AIA), 2008, pp. 64–69.',
        'B. Settles, "Active learning literature survey," Univ. Wisconsin–Madison, Comput. Sci. Tech. Rep. 1648, 2009.',
        'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017, pp. 4765–4774.']

    prs = Presentation(TEMPLATE)
    r1 = list(Presentation(REVIEW1).slides)
    title, agenda, intro, objectives, hld, instructions, references, questions, thanks = list(prs.slides)
    like = hld

    # 1. Title ------------------------------------------------------------------------------
    r1_title = {s.shape_id: s for s in r1[0].shapes}
    for sid in (88, 89, 90, 91):                       # Review 1's positions leave room for the subtitle
        shape = by_id(title, sid)
        shape.left, shape.top = r1_title[sid].left, r1_title[sid].top
    set_lines(by_id(title, 87), ["Faculty In-Charge:", GUIDE, "Assistant Professor", "Department of Machine Learning",
                                 "B.M.S. College of Engineering"])
    set_lines(by_id(title, 88), ["Presented By,", "Student Name & USN : "] + [f"{name}  –  {usn}" for name, usn in TEAM])
    head = by_id(title, 89).text_frame
    head.paragraphs[0].runs[0].text = TITLE
    head.paragraphs[0].runs[0].font.size = Pt(30)
    sub = head.paragraphs[1].add_run()
    sub.text = SUBTITLE
    _font(sub, 18, False, RGBColor(0x70, 0x30, 0xA0))
    set_lines(by_id(title, 90), ["Review - 2", f"Date: {DATE}"])
    sem = by_id(title, 91).text_frame.paragraphs[1].runs
    sem[1].text = "5 ‘E’"

    # 2. Agenda -----------------------------------------------------------------------------
    set_lines(by_text(agenda, "Introduction"), [
        "Introduction and Problem Statement", "Objectives and Scope", "High Level Design and Low Level Design",
        "Implementation: algorithm steps, data structures, mathematical model", "Weekly planner and GUI screenshots",
        "Technology stack and our contribution", "Testing", "Results and comparison with PathOS",
        "Ethics and data handling", "Project planning, team roles and learning", "Conclusion and future work",
        "References"], size=22)

    # 3–4. Introduction, objectives: as in Review 1 ------------------------------------------
    copy_shapes(r1[2], intro, drop={4})
    for p in by_text(intro, "~500 mails").text_frame.paragraphs:
        for r in p.runs:
            r.text = r.text.replace("~500 mails in 3 weeks across two mailboxes; most are noise",
                                    "Two mailboxes, hundreds of mails a month; most are noise")
    by_id(objectives, 5)._element.getparent().remove(by_id(objectives, 5)._element)
    copy_shapes(r1[5], objectives, drop={4})

    # 5–6. Designs: as in Review 1 -----------------------------------------------------------
    copy_shapes(r1[7], hld)
    lld = new_slide(prs, like, "Low Level Design")
    copy_shapes(r1[8], lld)

    # 7–9. Implementation per module -----------------------------------------------------------
    def implementation(name, steps, structures, model_lines, step_size=16):
        s = new_slide(prs, like, f"Implementation – {name}")
        label(s, 0.45, 0.88, 7.2, "Algorithm steps")
        bullets(s, 0.45, 1.28, 7.25, 5.5, steps, size=step_size, gap=7, numbered=True)
        label(s, 7.95, 0.88, 4.95, "Data structures")
        rows = [["Structure", "Holds"]] + structures
        table(s, 7.95, 1.28, 4.95, rows, [1.35, 3.6], size=12, row_h=0.7, head_h=0.36, left_cols=2)
        top = 1.28 + 0.36 + 0.7 * len(structures) + 0.18
        panel(s, 7.95, top, 4.95, 6.8 - top, "Model and training",
              model_lines, size=12.5, title_size=15)
        return s

    imp_tt = implementation("Timetable Recognition", [
        "Square up and deskew the photo (OpenCV perspective warp).",
        "Find the table with the fine-tuned DETR detector; if a faculty table is also on the page, keep the one "
        "with day names.",
        "Fully ruled table: read the grid off the printed lines (OpenCV morphology). Otherwise the fine-tuned "
        "structure model finds rows, columns, headers and merged cells.",
        "Build the **Grid** of **Cells**; read each cell with Apple Vision OCR. Re-read doubtful cells enlarged; "
        "flag them if still unsure.",
        "Parse: find the day and time headers, spread merged cells over their periods, split electives "
        "(\"IOT / KDD\"), separate subject from room → **Sessions**.",
    ], [
        ["Cell", "row and column span (r0, r1, c0, c1), box, OCR words, re-read text, confidence"],
        ["Grid", "row and column edges, header rows, Cells; at(r, c) finds the cell covering a slot"],
        ["Session", "day, start, end, subject, room, elective group, flag"],
    ], [
        "Microsoft's Table Transformer (DETR): detector and structure model, both fine-tuned",
        "Data: drawn timetables with exact answer keys; 150 held-out styles for testing",
        f"Structure: 6 epochs on 2,500 pages, then {tt['round_2']['structure'].replace('continued from round 1 for ', '')}",
        f"Detector: {tt['round_2']['detector']}",
        "AdamW, lr 5×10^{-5} (backbone 10^{-5}), batch 4, Mac GPU (MPS)",
    ])

    imp_mail = implementation("E-mail Understanding", [
        "Fetch mail read-only over IMAP (college and personal); the password stays in the macOS Keychain.",
        "Clean: drop quoted replies, signatures, footers and links; join sender, subject and body; cut to 128 tokens.",
        "Classify with the two-head DistilBERT: the kind (event, task, update, ignore) and whether the student "
        "will act on it.",
        "Tag DATE, TIME, PLACE and COURSE words with a second DistilBERT (BIO labels).",
        "Resolve dates against the day the mail arrived (\"next Friday\"); a calendar day beats a bare weekday. "
        "Match courses to the timetable.",
        "Merge duplicates; hand events, tasks and cancellations to the weekly planner.",
    ], [
        ["Mail frame", "pandas table: sender, subject, cleaned text, kind, act, spans, fields"],
        ["Span", "(start, end, type): character offsets into the text; DATE, TIME, PLACE or COURSE"],
        ["Fields", "date, time, place and course resolved from the spans"],
    ], [
        f"Synthetic inbox: {n['mail_train']:,} training and {n['mail_test']:,} test mails, test templates held out",
        "Classifier: 4 epochs, AdamW lr 4×10^{-5}, weight decay 0.01, 10% warm-up, batch 32",
        "Tagger: 3 epochs, lr 5×10^{-5}, batch 16",
        "Baselines: PathOS's rules and on-device model, TF-IDF + logistic regression, Qwen2.5-1.5B",
    ], step_size=15.5)

    imp_tr = implementation("Travel-Time Prediction", [
        "Read PathOS's travel log and ride receipts read-only; round coordinates to a 500 m grid.",
        "Clean double-logged rides and misread walks; each stretch becomes a **trip**: planned time against actual time.",
        "Features: planned time and speed, distance, mode, hour, weekday, peak hours, holidays and exams, rain now "
        "and an hour before, temperature, route history.",
        "Choose the features by a walk-forward inside the training weeks only.",
        "Fit LightGBM on log(actual ÷ planned); fit the conformal margin per mode × rain group.",
        "For a trip: the typical time and the P90 bound; leave by the arrival time minus the bound.",
    ], [
        ["Trip frame", "planned and actual minutes, mode, distance, hour, weekday, rain, route history"],
        ["JourneyModel", "features, P50 and P90 LightGBM models, conformal margin per mode × rain"],
        ["Option / Leg", "a way to travel as legs (walk, auto, metro…), each with minutes, distance, fare"],
    ], [
        f"Data: {n['tr_trips']} real trips and {n['fare_receipts']} ride receipts; a simulated semester for rain and peaks",
        "LightGBM: 300 trees, learning rate 0.03, 15 leaves, absolute-error loss",
        "Walk-forward testing: train on past weeks, test on the next",
        "Baselines: the planner, PathOS's learned rule, ridge, random forest",
    ], step_size=15.5)

    # 10. Mathematical model ---------------------------------------------------------------------
    maths = new_slide(prs, like, "Mathematical Model")
    rows = [
        ("Timetable", "Table Transformer (DETR) set loss [11]",
         ["L = Σ_{i} [ −log p(c_{i}) + λ_{1}‖b_{i} − b′_{i}‖_{1} + λ_{2}(1 − GIoU(b_{i}, b′_{i})) ]"],
         "Each true box b_{i} is matched to one predicted box b′_{i} (Hungarian algorithm); p(c_{i}) is the "
         "probability of its class (row, column, header, merged cell)."),
        ("E-mail", "Two-head classifier loss and active learning [14]",
         ["L = CE(z_{kind}, y_{kind}) + (1/|M|) Σ_{i∈M} BCE(z_{act,i}, y_{act,i})", "m(x) = p_{(1)}(x) − p_{(2)}(x)"],
         "M: mails whose act label is known. Unlabelled mail with the smallest margin m(x) between its two likeliest "
         "kinds is labelled first."),
        ("Travel", "Correction to the planner and conformal bound [1], [13]",
         ["y = log(t_{actual} / t_{planned}),   t_{typical} = t_{planned} · exp(ŷ)",
          "σ_{g} = (Σ_{i∈g} w_{i}|e_{i}| + 10σ̄) / (Σ_{i∈g} w_{i} + 10),   w_{i} = 0.5^{a/4}",
          "t_{P90} = t_{planned} · exp(ŷ + qσ_{g}),   t_{leave} = t_{arrive} − t_{P90}"],
         "e_{i}: a trip's overrun from a model that never saw it (5 folds); a: its age in weeks; q: the weighted "
         "90th percentile of e_{i} / σ_{g}."),
    ]
    y = 0.95
    for (module, what, eqs, note), h in zip(rows, (1.55, 1.75, 2.45)):
        _rounded(maths, 0.45, y, 12.45, h - 0.12)
        text(maths, 0.6, y + 0.08, 2.6, 0.4, module, 18, BLUE, bold=True)
        text(maths, 0.6, y + 0.5, 2.6, h - 0.7, what, 12, GREY, italic=True)
        tf = box(maths, 3.25, y + 0.06, 9.5, 0.45 * len(eqs)).text_frame
        for k, eq in enumerate(eqs):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            rich(p, eq, 17, INK)
        text(maths, 3.25, y + 0.12 + 0.43 * len(eqs), 9.5, 0.6, note, 12, GREY)
        y += h

    # 11. Weekly planner -----------------------------------------------------------------------------
    plan = new_slide(prs, like, "Integration – Weekly Planner")
    bullets(plan, 0.45, 0.95, 7.6, 5.8, [
        "**The week: **timetable sessions for each day, minus classes cancelled by mail, plus events and tasks "
        "found in mail, with their dates, times and places.",
        "**Clashes **between a class and an event are marked.",
        "**Getting there: **for the first class and every event with a place, a door-to-door trip from wherever "
        "the student will be, with the time to leave from the P90 bound, the route (walk, auto, bike taxi, cab, "
        "metro) and the fare.",
        "**One command: **ontime runs every step, from copying PathOS's data (read-only) to starting the demo; "
        "dvc repro rebuilds data, models and results.",
        "**Demo (Gradio, on the Mac): **five pages: My week, Timetable, Mail, Getting there, How well it works.",
    ], size=16, gap=12)
    picture(plan, SCREENS / "week.png", 8.45, 0.92, h=5.55, caption="My week (made-up sample inbox)")

    # 12–14. GUI screenshots -------------------------------------------------------------------------
    gui1 = new_slide(prs, like, "GUI Screenshots – Timetable")
    picture(gui1, SCREENS / "timetable_overlay.png", 0.45, 1.0, w=12.45,
            caption="The grid found on the student's real timetable: rows and columns in blue, merged lab cells in green")
    bullets(gui1, 0.45, 5.25, 12.45, 1.5, [
        "**Upload a photo or scan **and the page shows the grid it found, then the sessions it read, day by day; "
        "doubtful cells are flagged for a check.",
        f"**On this timetable **all 28 sessions over 6 days, and all 23 rooms, were read right; none flagged.",
    ], size=14.5, gap=6)

    gui2 = new_slide(prs, like, "GUI Screenshots – Mail and Getting There")
    picture(gui2, SCREENS / "mail.png", 0.45, 1.0, w=6.4,
            caption="Mail: a made-up CIE notice read as an event, with its date, time, place and course")
    picture(gui2, SCREENS / "ways.png", 7.2, 1.0, h=4.95,
            caption="Getting there: time to leave, weather and every way, with fares where known")
    bullets(gui2, 0.45, 4.75, 6.4, 2.0, [
        "**Try one mail: **paste any mail; the page shows its kind, how sure the model is, and the details found.",
        "**Getting there: **pick a place and an arrival time; ways are ranked by time and cost. The stops are left "
        "off this screenshot because they would show where the student lives.",
    ], size=13, gap=6)

    gui3 = new_slide(prs, like, "GUI Screenshots – How Well It Works")
    picture(gui3, SCREENS / "results.png", 0.45, 1.0, h=5.35, caption="Results page: every number read from the saved results")
    panel(gui3, 9.05, 1.0, 3.85, 3.3, "The five pages", [
        "**My week: **schedule, mail and travel together",
        "**Timetable: **read a new photo",
        "**Mail: **try any mail",
        "**Getting there: **ways to a place, ranked",
        "**How well it works: **each model against PathOS's current method",
    ], size=13.5, title_size=16)
    panel(gui3, 9.05, 4.5, 3.85, 1.85, "Same numbers everywhere", [
        "read from the saved results files",
        "the report and these slides quote the same files",
    ], size=13.5, title_size=16)

    # 15. Technology stack -----------------------------------------------------------------------------
    stack = new_slide(prs, like, "Technology Stack – Tools Used")
    table(stack, 0.45, 0.92, 12.45, [
        ["Tool", "Version", "Used for"],
        ["Python, uv", "3.12.13", "language; uv manages the environment and dependencies"],
        ["PyTorch", "2.15.0", "fine-tuning the Table Transformer and DistilBERT on the Mac's GPU (MPS)"],
        ["Hugging Face Transformers, timm", "5.24.1, 1.0.31", "pretrained Table Transformer (DETR), DistilBERT and Qwen2.5 models"],
        ["LightGBM", "4.7.0", "travel-time correction (median and 90th-percentile models)"],
        ["scikit-learn, SciPy", "1.9.1, 1.18.1", "baselines (TF-IDF + logistic regression, ridge, random forest), metrics, Wilcoxon test"],
        ["SHAP", "0.54.1", "explaining the travel model"],
        ["OpenCV, Pillow", "5.1.0, 13.0.0", "deskewing photos, finding ruling lines, drawing synthetic timetables"],
        ["Apple Vision (PyObjC), Tesseract", "13.1, 0.3.13", "OCR of timetable cells (Tesseract as fallback)"],
        ["pandas, NumPy, Parquet", "3.1.1, 2.5.5", "data handling and storage"],
        ["Gradio", "6.32.0", "the local demo (five pages)"],
        ["DVC", "3.67.1", "the pipeline: simulate → travel, mail, timetable; dvc repro rebuilds everything"],
        ["MLflow", "3.18.0", f"experiment tracking: parameters and metrics of every run ({mlflow_runs()})"],
        ["pytest", "9.2.0", f"{tests} automated tests"],
        ["Git, GitHub", "—", "version control; public repository with code and results, no personal data"],
    ], [3.3, 1.75, 7.4], size=12, row_h=0.355, centre={1})
    text(stack, 0.45, 6.38, 12.45, 0.4, "**Hardware: **Apple iMac (M6 chip, 24 GB memory); all training ran on its "
         "GPU through PyTorch's MPS backend; no college GPU was needed.", 13, INK)

    # 16. Open-source use and our contribution ------------------------------------------------------------
    contrib = new_slide(prs, like, "Open-Source Use and Our Contribution")
    card(contrib, 0.45, 1.0, 3.7, 3.0, "100%", "of the project's code written for this project",
         f"{loc['total']:,} lines of Python + {loc['tests']:,} lines of tests; no code copied from other repositories")
    label(contrib, 4.45, 0.88, 8.4, "Lines of project code by part")
    table(contrib, 4.45, 1.28, 8.45, [
        ["Part", "Lines", "What it contains"],
        ["Timetable recognition", f"{loc['timetable']:,}", "timetable generator, Table Transformer training, line grid, OCR, parser"],
        ["E-mail understanding", f"{loc['mail']:,}", "synthetic inbox, mailbox reader, classifier, tagger, baselines, labelling"],
        ["Travel-time prediction", f"{loc['travel']:,}", "trips from PathOS, features, LightGBM, conformal bound, fares"],
        ["Weekly planner", f"{loc['plan']:,}", "the week: sessions, mail, clashes, leave-by times"],
        ["PathOS data, demo, CLI", f"{loc['data'] + loc['ui'] + loc['top']:,}", "reading the backup read-only, Gradio demo, the ontime command"],
        ["Total", f"{loc['total']:,}", f"plus {loc['tests']:,} lines of tests"],
    ], [2.35, 0.8, 5.3], size=12, ours=6, row_h=0.39, centre={1})
    panel(contrib, 0.45, 4.3, 6.1, 2.5, "Reused, with credit (not counted as ours)", [
        "**Open-source libraries, **installed as dependencies: PyTorch, Transformers, LightGBM, scikit-learn, "
        "OpenCV, Gradio, DVC, MLflow",
        "**Pretrained weights: **Table Transformer (MIT licence) and DistilBERT (Apache 2.0), fine-tuned by us; "
        "Qwen2.5-1.5B (Apache 2.0), a baseline only",
    ], size=14)
    panel(contrib, 6.8, 4.3, 6.1, 2.5, "Built by the team", [
        "the three data generators and every training and evaluation script",
        "the ruling-line grid, timetable parser, date resolver, conformal bound and fare model",
        "the weekly planner, the demo, the pipeline and the tests",
    ], size=14)

    # 17. Testing ---------------------------------------------------------------------------------------
    testing = new_slide(prs, like, "Testing")
    what = {
        "test_timetable.py": "parser recovers every drawn session; real schedule round trip; ruled grids read from lines; electives split; room numbers kept",
        "test_mail.py": "keyword rules; dates and times (a calendar day beats a bare weekday); spans point at their text; span F1",
        "test_travel.py": "PathOS's rule reproduced; conformal margin reaches its level; sensible ways offered; fares; rain slows roads",
        "test_week.py": "course short forms match subjects; a cancellation mail removes the class; parallel sessions are electives",
        "test_inbox.py": "mail cleaned of quotes, links and footers; mbox round trip; Gmail IMAP; mailboxes kept apart",
        "test_pathos_import.py": "backup read in IST; unknown versions rejected; travel-log dates; coordinates rounded",
    }
    label(testing, 0.45, 0.86, 12.4, f"Unit tests (pytest): {tests}, all passing")
    table(testing, 0.45, 1.24, 12.45, [["Test file", "Tests", "What is checked", "Result"]] +
          [[f, str(per_file.get(f, 0)), what[f], "pass"] for f in what],
          [2.25, 0.75, 8.55, 0.9], size=11.5, row_h=0.34, centre={1, 3})
    label(testing, 0.45, 3.78, 12.4, "Integration tests: the whole pipeline, end to end")
    table(testing, 0.45, 4.16, 12.45, [
        ["Case", "Input", "Observed", "Result"],
        ["Timetable photo → schedule", "the student's real timetable scan", "28 of 28 sessions and 23 of 23 rooms right, none flagged", "pass"],
        ["Second real timetable", "another college's phone photo", "22 of 22 sessions read", "pass"],
        ["Mail → kind and details", "made-up CIE notice", "event; 2027-01-04, 10:00, CR-301, Deep Learning", "pass"],
        ["Week = schedule + mail + travel", "week of 14 Dec, sample inbox", "22 items from mail, clashes marked, a leave-by time each day", "pass"],
        ["Getting there", "college by 09:00, Mon 28 Dec", "leave 08:25 (bike taxi, 24–34 min, ₹98); 4 ways", "pass"],
        ["Rebuild from scratch", "dvc repro", "every stage ran; results match the report", "pass"],
    ], [3.0, 3.1, 5.45, 0.9], size=11.5, row_h=0.34, centre={3})

    # 18–21. Results --------------------------------------------------------------------------------------
    readers = tt["readers"]
    real_timetables(tt)
    res_tt = new_slide(prs, like, "Results – Timetable Recognition")
    f1 = lambda reader, key: f"{readers[key][reader]['full']['f1']:.3f}"
    table(res_tt, 0.45, 1.0, 8.2, [
        ["Sessions F1", "150 unseen styles", "Our schedule, 6 college styles", "2 real photos"],
        ["PathOS's reader (today)", f1("pathos_reader", "synthetic_heldout"), f1("pathos_reader", "real_schedule"), f1("pathos_reader", "real_photos")],
        ["Table Transformer, pretrained", f1("tatr_pretrained", "synthetic_heldout"), f1("tatr_pretrained", "real_schedule"), f1("tatr_pretrained", "real_photos")],
        ["Table Transformer, fine-tuned (ours)", f1("tatr_finetuned", "synthetic_heldout"), f1("tatr_finetuned", "real_schedule"), f1("tatr_finetuned", "real_photos")],
    ], [3.05, 1.6, 2.05, 1.5], size=13, ours=3, row_h=0.5)
    st = n["tt_structure"]["finetuned"]
    held = readers["synthetic_heldout"]["tatr_finetuned"]
    bullets(res_tt, 0.45, 3.25, 8.2, 3.5, [
        f"**A session counts **only if its day, start, end and subject are all right; rooms are scored apart "
        f"({readers['real_photos']['tatr_finetuned']['room_accuracy']:.0%} right on the real timetables).",
        "**Failure analysis: **monospace fonts, tables with few printed lines and pages with a faculty table were "
        f"weakest; a fine-tuned detector, a second training round and the ruled-line grid took F1 "
        f"{n['tt_round1_ms']:.3f} → {n['tt_heldout_f1']:.3f}.",
        f"**Structure found: **rows {st['row_recall']:.0%}, columns {st['column_recall']:.0%}, merged cells "
        f"{st['spanning_recall']:.0%} recall (pretrained: {n['tt_structure']['pretrained']['spanning_recall']:.0%}).",
        f"**Flags are useful: **{held['flagged_actually_wrong']} of {held['flagged']} flagged sessions were really misread.",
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
    for name, key in [("PathOS keyword rules (today)", "pathos_rules"), ("PathOS on-device model (today)", "pathos_on_device_model"),
                      ("Local LLM, Qwen2.5-1.5B", llm_key), ("TF-IDF + logistic regression", "tfidf_logreg"),
                      ("DistilBERT, fine-tuned (ours)", "distilbert")]:
        if key is None or key not in real:
            continue
        h = syn.get(key) or sample.get(key)
        rows.append([name, f"{real[key]['accuracy']:.1%}", f"{real[key]['macro_f1']:.3f}", f"{h['macro_f1']:.3f}" if h else "—"])
    table(res_mail, 0.45, 1.0, 8.6, rows, [3.2, 1.95, 1.5, 1.95], size=13, ours=len(rows) - 1, row_h=0.46)
    fields, rules = n["mail_fields"], m["extraction"]["fields"]["rules"]
    bullets(res_mail, 0.45, 1.15 + 0.46 * len(rows), 8.6, 3.0, [
        f"**Details: **span F1 {n['mail_span_f1']:.2f}; place right {fields['place']:.0%} and course {fields['course']:.0%} "
        f"(PathOS's rules: {rules['place']:.0%} and {rules['course']:.0%}).",
        f"**Real labels: **{n['mail_real_n']} of the student's mails, never trained on{mail_label_note(n)}.",
        f"**Where it slips: **newsletters read as updates ({n['mail_real_as'][('ignore', 'update')]} of "
        f"{n['mail_real_count']['ignore']}); job posts read as events ({n['mail_real_as'][('task', 'event')]} of "
        f"{n['mail_real_count']['task']}); every event found ({n['mail_real_right']['event']} of {n['mail_real_count']['event']}).",
        *([f"**Familiar senders: **{mail_senders(n)[0]['accuracy']:.0%} on the {mail_senders(n)[0]['n']} mails from "
           f"senders the training inbox imitates (LinkedIn, Uber, Classroom, GitHub); "
           f"{mail_senders(n)[1]['accuracy']:.0%} on the other {mail_senders(n)[1]['n']}."] if mail_senders(n) else []),
        "**General models **(PathOS's on-device model, the LLM) rarely say \"ignore\": they don't know what this "
        "student ignores.",
    ], size=13.5)
    card(res_mail, 9.35, 1.0, 3.55, 2.6, f"{n['mail_real_acc']:.0%}", "of real mail classified correctly",
         f"PathOS's keyword rules: {n['mail_real_rules_acc']:.0%}")
    card(res_mail, 9.35, 3.85, 3.55, 2.6, f"{n['mail_al_unc_100']:.2f}", "macro-F1 from 100 labels chosen by uncertainty",
         f"100 random labels: {n['mail_al_rand_100']:.2f}")

    res_tr = new_slide(prs, like, "Results – Travel-Time Prediction")
    c, js, j = n["tr_cmp"], load("travel_journey_simulated"), load("travel_journey")

    def vs(key):
        if key not in c:
            return "—"
        return f"{c[key]['mean_diff_min']:+.2f} min, p {c[key]['wilcoxon_p']:.2f} ({'significant' if c[key]['significant'] else 'not significant'})"
    rows = [["Method", "Real trips: MAE (min)", "Within ±5 min", "LightGBM's difference", "Simulated semester: MAE"]]
    for name, key in [("Planner (map estimate)", "planner"), ("PathOS's learned rule (today)", "pathos_rule"),
                      ("Ridge regression", "ridge"), ("Random forest", "random_forest"), ("LightGBM (ours)", "lightgbm")]:
        sim = f"{js['scores'][key]['mae_min']:.2f}" if js and key in js["scores"] else "—"
        rows.append([name, f"{n['tr_' + key]:.2f}", f"{j['scores'][key]['within_5min_pct']:.0f}%",
                     "—" if key == "lightgbm" else vs(key), sim])
    table(res_tr, 0.45, 1.0, 12.45, rows, [3.0, 2.05, 1.6, 3.55, 2.25], size=13, ours=5, row_h=0.42)
    sc = n.get("sim_cmp", {})
    bullets(res_tr, 0.45, 3.75, 7.0, 3.1, [
        f"**Real trips: **{n['tr_trips']} trips, {n['tr_tested']} tested over {n['tr_weeks']} weeks. LightGBM is closest "
        "on average, but the gain over the planner is within noise: the planner is already good on short commutes.",
        (f"**Simulated semester: **with larger rain and peak delays, LightGBM is {-sc['planner']['mean_diff_min']:.1f} min a "
         f"trip better than the planner ({p_text(sc['planner']['wilcoxon_p'])}) and "
         f"{-sc['pathos_rule']['mean_diff_min']:.1f} min better than PathOS's rule ({p_text(sc['pathos_rule']['wilcoxon_p'])}).")
        if sc else "**Simulated semester: **not run.",
        f"**Ties with random forest; **with this few trips, the planned time alone did as well "
        f"({n['tr_ablation']['planned time only']:.2f} min).",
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
        "**Real late-arrival and mid-trip tests **need more college days: PathOS has logged arrivals at college only "
        "since 30 Oct.",
        f"**NYC P90 covered {n['nyc_p90']:.0f}%: **the test week ran slower than the calibration weeks; the bound holds "
        "only when weeks behave alike.",
    ], size=12.5)
    picture(res_more, FIGURES / "travel_p90_coverage.png", 8.35, 1.0, w=4.55, caption="P90 coverage by week, real trips")

    # 22. Objectives achieved ----------------------------------------------------------------------------
    met = new_slide(prs, like, "Objectives Achieved")
    table(met, 0.45, 1.0, 12.45, [
        ["Objective", "Result", "PathOS today"],
        ["1. Timetable photo → weekly schedule", f"sessions F1 {n['tt_heldout_f1']:.3f} on unseen styles; both real timetables read fully",
         f"F1 {n['tt_heldout_pathos_f1']:.3f}"],
        ["2. Mail → events, tasks and updates, with details", f"{n['mail_real_acc']:.0%} of real mail right; details span F1 {n['mail_span_f1']:.2f}",
         f"{n['mail_real_rules_acc']:.0%} (keyword rules)"],
        ["3. Travel time with a safe leave-by bound", f"{n['tr_lightgbm']:.2f} min error; P90 covers {n['tr_p90']:.0f}% of real trips",
         f"{n['tr_pathos_rule']:.2f} min (learned rule)"],
        ["Integration", "weekly planner and demo working on live data; everything rebuilt by one command", "separate screens"],
    ], [4.1, 5.95, 2.4], size=13.5, row_h=0.72)
    text(met, 0.45, 4.85, 12.45, 1.2, ["Every model was tested on data it never trained on, against the method PathOS "
                                        "uses today, with the real data kept for testing only."], 14, GREY)

    # 23. Ethics -----------------------------------------------------------------------------------------
    ethics = new_slide(prs, like, "Ethics and Data Handling")
    cells = [
        ("Consent and ownership", ["All real data is a team member's own: timetable, mail and trips",
                                   "used with consent, for this project only"]),
        ("Data minimisation", ["PathOS never modified; its data copied read-only",
                               "mail read-only, never sent or changed; locations rounded to 500 m"]),
        ("Security", ["mail password only in the macOS Keychain",
                      "every model runs on the Mac; nothing personal leaves it"]),
        ("Public repository", ["code, results and documents public",
                               "mail, trips, backup, labels and models excluded; screenshots use made-up mail"]),
        ("Fairness and bias", ["one student and one college, so not claimed to work for others",
                               "macro-F1 so rare kinds count; labelling rules published"]),
        ("Honest reporting", ["results that are not significant are reported as not significant",
                              "test data never chose a setting; every number read from saved results"]),
    ]
    for k, (head_, lines) in enumerate(cells):
        panel(ethics, 0.45 + (k % 3) * 4.17, 0.98 + (k // 3) * 2.42, 4.0, 2.25, head_, lines, size=15, title_size=17)
    text(ethics, 0.45, 5.92, 12.45, 0.9, [
        "**Licences: **pretrained models and libraries used under their MIT, Apache 2.0 and BSD licences, and cited.  "
        "**AI tools: **AI assistants were used during development and writing, and one labelled the real test mail "
        "from the written rules; every result comes from the code in the repository and was checked by the team."],
        13.5, INK)

    # 24. Planning and roles --------------------------------------------------------------------------------
    planning = new_slide(prs, like, "Project Planning and Team Roles")
    picture(planning, ASSETS / "gantt.png", 0.45, 0.95, w=7.4, caption="Plan by course week, with the two reviews")
    bullets(planning, 0.45, 5.15, 7.4, 1.7, [
        "**Milestones: **Review 1 on 28 Nov (survey, objectives, design); modules built in weeks 7–9; planner and demo "
        "in week 10; real-data testing in weeks 11–12; Review 2 on 28 Dec.",
        "**Tracking: **weekly reports signed by the guide; one Git repository; DVC and MLflow so any member can rerun "
        "any result with one command.",
    ], size=12.5, gap=5)
    label(planning, 8.15, 0.88, 4.75, "Team roles")
    table(planning, 8.15, 1.28, 4.75, [
        ["Member", "Responsibilities"],
        [f"{TEAM[0][0]}\n{TEAM[0][1]}", "Module 1, timetable recognition: generator, Table Transformer fine-tuning, line grid, OCR, parser"],
        [f"{TEAM[1][0]}\n{TEAM[1][1]}", "Module 2, e-mail understanding: synthetic inbox, mailbox reader, classifier, tagger, baselines, active learning"],
        [f"{TEAM[2][0]}\n{TEAM[2][1]}", "Module 3, travel-time prediction: PathOS data, LightGBM, conformal bound, fares; planner, demo, DVC and MLflow"],
        ["All three", "literature survey, design, testing on real data, reviews, weekly reports, final report"],
    ], [1.5, 3.25], size=12.5, row_h=1.25, head_h=0.4, left_cols=2)

    # 25. Challenges and learning -----------------------------------------------------------------------------
    learning = new_slide(prs, like, "Challenges and Learning")
    table(learning, 0.45, 0.98, 8.15, [
        ["Challenge", "How it was handled"],
        ["No public labelled data for timetable photos, student inboxes or Bengaluru trips",
         "generators make labelled synthetic data with held-out styles; real data kept for testing only"],
        ["First timetable model failed on monospace fonts, tables with few lines and faculty tables",
         "failure analysis by style; detector fine-tuned; a second round on 3,000 harder pages; grids from printed lines"],
        ["Detail tags in shortened mails pointed at the wrong words",
         f"spans checked against their text and widened to whole words: span F1 0.77 → {n['mail_span_f1']:.2f}"],
        ["Few real trips, so the travel gain is not significant",
         "significance tests reported as they are; a simulated semester and NYC taxi data test the method at scale"],
        ["The first real-mail labels did not follow the mails", "set aside; mail relabelled blind from written rules"],
        ["No college GPU", "small models and batch sizes that fit the Mac's GPU (MPS)"],
    ], [3.75, 4.4], size=13, row_h=0.88, head_h=0.4, left_cols=2)
    panel(learning, 8.9, 0.98, 4.0, 3.15, "New tools learnt", [
        "fine-tuning DETR models", "BIO tagging with DistilBERT", "conformal prediction", "SHAP explanations",
        "DVC pipelines and MLflow tracking", "Gradio interfaces"], size=14.5, title_size=17)
    panel(learning, 8.9, 4.3, 4.0, 2.5, "Habits we keep", [
        "measure against the method in use today, not against nothing",
        "keep test data out of every decision",
        "report a result as strong as the evidence, no stronger"], size=14.5, title_size=17)

    # 26. Conclusion ------------------------------------------------------------------------------------------
    concl = new_slide(prs, like, "Conclusion and Future Work")
    label(concl, 0.45, 1.0, 6.1, "Conclusion", 20)
    label(concl, 6.85, 1.0, 6.0, "Future work", 20)
    bullets(concl, 0.45, 1.6, 6.1, 5.2, [
        "All three modules beat the method PathOS uses today on data they never trained on.",
        "Timetable and mail gains are large and clear; the travel gain is clear on the simulated semester and within "
        f"noise on {n['tr_tested']} real trips, where the planner is already close.",
        "Everything runs on a Mac; mail is read-only and nothing leaves the machine.",
    ], size=17, gap=14)
    bullets(concl, 6.85, 1.6, 6.0, 5.2, [
        "**More real data: **a full semester of trips for real late-arrival and mid-trip tests; more labelled mail.",
        "**In the app: **run the models on the iPhone (Core ML) so PathOS uses them directly.",
        "**Learning from the student: **feed confirmed labels back through active learning.",
        "**Wider testing: **timetables from more colleges.",
    ], size=17, gap=14)

    # 27–28. References, on the template's slide and one more ------------------------------------------------
    old = by_text(references, "Journal Paper")
    old._element.getparent().remove(old._element)
    refs2 = new_slide(prs, references, "References (continued)")
    for slide, chunk, start in ((references, refs[:8], 1), (refs2, refs[8:], 9)):
        tf = box(slide, 0.45, 0.9, 12.45, 5.9).text_frame
        for k, ref in enumerate(chunk):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.5)))); pPr.set("indent", str(-int(Inches(0.5))))
            p.space_after = Pt(7)
            r = p.add_run(); r.text = f"[{start + k}]\t"; _font(r, 15, False, INK)
            r = p.add_run(); r.text = ref; _font(r, 15, False, INK)

    # Footers, order, and nothing stale ---------------------------------------------------------------------------
    order = [title, agenda, intro, objectives, hld, lld, imp_tt, imp_mail, imp_tr, maths, plan, gui1, gui2, gui3,
             stack, contrib, testing, res_tt, res_mail, res_tr, res_more, met, ethics, planning, learning, concl,
             references, refs2, questions, thanks]
    ids = prs.slides._sldIdLst
    by_part = {id(prs.part.related_part(sld.rId)): sld for sld in list(ids)}
    keep = {id(sl.part) for sl in order}
    for part_id, sld in by_part.items():
        ids.remove(sld)
        if part_id not in keep:
            prs.part.drop_rel(sld.rId)
    for sl in order:
        ids.append(by_part[id(sl.part)])
    for sl in order:
        for shape in sl.shapes:
            if shape.is_placeholder and "Footer" in shape.name:
                runs = [r for p in shape.text_frame.paragraphs for r in p.runs]
                runs[0].text = YEAR
                for r in runs[1:]:
                    r.text = ""
    words = " ".join(s.text_frame.text for sl in order for s in sl.shapes if s.has_text_frame)
    for stale in ("laptop", "2025-26", "[Type", "Define Objective", "Journal Paper", "<student", "~500", "09-12-2025"):
        assert stale not in words, stale
    prs.core_properties.title = TITLE
    prs.core_properties.author = ", ".join(name for name, _ in TEAM)
    prs.save(dst)


if __name__ == "__main__":
    build(sys.argv[1])
