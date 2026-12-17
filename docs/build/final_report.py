"""The final project report (Review 2), from the saved results.

    python docs/build/final_report.py TEXTS.json HLD.png LLD.png LOGO OUT.docx

TEXTS.json holds the literature summaries, requirements and references written for Review 1
(extracted from the Review 1 weekly report and deck); the figures come from reports/figures."""
from __future__ import annotations

import json
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from common import FIGURES, GUIDE, SUBTITLE, TEAM, TITLE, load, mail_errors, mail_label_note, numbers, test_count

FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig = 0
        self.tab = 0
        self.chapter = 0
        self.figures: list[str] = []
        self.tables: list[str] = []
        self._styles()

    def _styles(self):
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
        sec.top_margin = sec.bottom_margin = Inches(1)
        sec.left_margin, sec.right_margin = Inches(1.25), Inches(1)
        for name, size, bold in (("Normal", 12, False), ("Heading 1", 16, True), ("Heading 2", 14, True),
                                 ("Heading 3", 12, True), ("Caption", 11, False), ("Title", 20, True)):
            st = d.styles[name]
            st.font.name, st.font.size, st.font.bold = FONT, Pt(size), bold
            st.font.color.rgb = BLACK
            rpr = st.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts"); rpr.insert(0, fonts)
            for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                fonts.set(qn(attr), FONT)
            for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                fonts.attrib.pop(qn(attr), None)
        normal = d.styles["Normal"].paragraph_format
        normal.line_spacing = 1.5
        normal.space_after = Pt(6)
        normal.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for name, before, after in (("Heading 1", 0, 18), ("Heading 2", 12, 6), ("Heading 3", 10, 4)):
            pf = d.styles[name].paragraph_format
            pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True
            pf.line_spacing = 1.15
        d.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = d.styles["Caption"]
        cap.font.italic = True
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        # Page numbers, bottom centre.
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
        r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "1"; r.append(t); fld.append(r)
        p._p.append(fld)
        sec.different_first_page_header_footer = True

    # --- building blocks -----------------------------------------------------------------
    def para(self, text="", bold=False, italic=False, size=None, align=None, space_after=None, keep=False):
        p = self.doc.add_paragraph()
        if getattr(self, "_break_next", False):
            p.paragraph_format.page_break_before = True
            self._break_next = False
        if text:
            self._runs(p, text, bold, italic, size)
        if align is not None:
            p.alignment = align
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        if keep:
            p.paragraph_format.keep_with_next = True
        return p

    def _runs(self, p, text, bold=False, italic=False, size=None):
        """**bold** spans inside text."""
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run(part)
            r.bold = bold or (i % 2 == 1)
            r.italic = italic
            if size:
                r.font.size = Pt(size)

    def bullets(self, items, numbered=False):
        for i, item in enumerate(items, 1):
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(3)
            self._runs(p, (f"{i}.\t" if numbered else "•\t") + item)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))

    def page_break(self):
        """The next paragraph starts a new page (no empty paragraph, so never a blank page)."""
        self._break_next = True

    def h1(self, title, numbered=True):
        """A chapter starts on a new page (page break before its heading, so no blank pages)."""
        if numbered:
            self.chapter += 1
            self.sub, self.fig, self.tab = 0, 0, 0
            p = self.doc.add_paragraph(f"CHAPTER {self.chapter}", style="Heading 1")
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.page_break_before = True
            self.doc.add_paragraph(title.upper(), style="Heading 1")
        else:
            self.doc.add_paragraph(title.upper(), style="Heading 1").paragraph_format.page_break_before = True

    def h2(self, title):
        self.sub += 1
        self.subsub = 0
        self.doc.add_paragraph(f"{self.chapter}.{self.sub}  {title}", style="Heading 2")

    def h3(self, title):
        self.subsub += 1
        self.doc.add_paragraph(f"{self.chapter}.{self.sub}.{self.subsub}  {title}", style="Heading 3")

    def figure(self, path, caption, width=6.0):
        self.fig += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width))
        label = f"Figure {self.chapter}.{self.fig}: {caption}"
        self.doc.add_paragraph(label, style="Caption")
        self.figures.append(label)
        return f"Figure {self.chapter}.{self.fig}"

    def table(self, rows, widths, caption, ours=None, size=10.5, text=False):
        """A captioned table. text=True left-aligns every column (for wordy tables, not figures)."""
        if sum(widths) > 6.0:                       # the text block is 6.0 in wide
            widths = [w * 6.0 / sum(widths) for w in widths]
        self.tab += 1
        label = f"Table {self.chapter}.{self.tab}: {caption}"
        cap = self.doc.add_paragraph(label, style="Caption")
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_after = Pt(4)
        self.tables.append(label)
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for j, w in enumerate(widths):              # the grid too, or some viewers split the width evenly
            t.columns[j].width = Inches(w)
        for i, row in enumerate(rows):
            tr = t.rows[i]._tr
            trPr = tr.get_or_add_trPr()
            cant = OxmlElement("w:cantSplit"); trPr.append(cant)
            if i == 0:
                hdr = OxmlElement("w:tblHeader"); trPr.append(hdr)
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(2)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or text else WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(str(value))
                r.font.size = Pt(size)
                r.bold = i == 0 or (ours is not None and i == ours)
                if i == 0:
                    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "D9E2F3")
                    cell._tc.get_or_add_tcPr().append(shd)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return f"Table {self.chapter}.{self.tab}"


def f3(x):
    return f"{x:.3f}"


def build(texts_path, hld, lld, logo, out):
    texts = json.load(open(texts_path))
    n = numbers()
    tt = load("timetable")
    ab = load("timetable_ablation")
    m = load("mail")
    j, js = load("travel_journey"), load("travel_journey_simulated")
    fares, late, mid, nyc = load("travel_fares"), load("travel_late"), load("travel_midtrip"), load("travel_nyc")
    R = Report()
    doc = R.doc
    C = WD_ALIGN_PARAGRAPH.CENTER

    # --- Cover ----------------------------------------------------------------------------
    R.para("VISVESVARAYA TECHNOLOGICAL UNIVERSITY", True, size=14, align=C, space_after=0)
    R.para("Belagavi, Karnataka", size=12, align=C, space_after=10)
    p = R.para(align=C); p.add_run().add_picture(logo, width=Inches(1.1))
    R.para("A Mini Project Report on", italic=True, size=13, align=C, space_after=4)
    R.para(f"“{TITLE}”", True, size=18, align=C, space_after=2)
    R.para(SUBTITLE, italic=True, size=13, align=C, space_after=12)
    R.para("Submitted in partial fulfilment of the requirements for the course", size=12, align=C, space_after=0)
    R.para("Mini Project Work (24AM5PWMPW)", True, size=12, align=C, space_after=0)
    R.para("Bachelor of Engineering in Artificial Intelligence and Machine Learning", size=12, align=C, space_after=12)
    R.para("Submitted by", italic=True, size=12, align=C, space_after=2)
    for name, usn in TEAM:
        R.para(f"{name}  ({usn})", True, size=12, align=C, space_after=0)
    R.para("", space_after=8)
    R.para("Under the guidance of", italic=True, size=12, align=C, space_after=2)
    R.para(GUIDE, True, size=12, align=C, space_after=0)
    R.para("Department of Machine Learning", size=12, align=C, space_after=14)
    R.para("DEPARTMENT OF MACHINE LEARNING", True, size=13, align=C, space_after=0)
    R.para("B.M.S. COLLEGE OF ENGINEERING", True, size=14, align=C, space_after=0)
    R.para("(Autonomous Institute, Affiliated to VTU, Belagavi)", size=11, align=C, space_after=0)
    R.para("Bull Temple Road, Basavanagudi, Bengaluru – 560019", size=11, align=C, space_after=0)
    R.para("2026 – 2027", True, size=12, align=C, space_after=0)

    # --- Certificate ----------------------------------------------------------------------
    R.page_break()
    R.para("B.M.S. COLLEGE OF ENGINEERING", True, size=14, align=C, space_after=0)
    R.para("(Autonomous Institute, Affiliated to VTU, Belagavi)", size=11, align=C, space_after=0)
    R.para("DEPARTMENT OF MACHINE LEARNING", True, size=13, align=C, space_after=10)
    p = R.para(align=C, space_after=2); p.add_run().add_picture(logo, width=Inches(0.9))
    R.para("CERTIFICATE", True, size=16, align=C, space_after=8)
    names = ", ".join(f"{a} ({b})" for a, b in TEAM[:-1]) + f" and {TEAM[-1][0]} ({TEAM[-1][1]})"
    R.para(f"This is to certify that the mini project work entitled **“{TITLE}”** has been carried out by "
           f"{names}, bonafide students of B.M.S. College of Engineering, in partial fulfilment of the requirements "
           "of the course Mini Project Work (24AM5PWMPW) for the Bachelor of Engineering in Artificial "
           "Intelligence and Machine Learning during the academic year 2026–2027. The mini project report has "
           "been approved as it satisfies the academic requirements in respect of the mini project work "
           "prescribed for the said degree.")
    R.para("", space_after=20)
    t = doc.add_table(rows=3, cols=2)
    for i, (left, right) in enumerate([("Signature of the Guide", "Signature of the Head of the Department"),
                                       (GUIDE, "Head of the Department"),
                                       ("Department of Machine Learning", "Department of Machine Learning")]):
        for k, value in enumerate((left, right)):
            cp = t.cell(i, k).paragraphs[0]
            cp.alignment = C
            cp.paragraph_format.line_spacing = 1.0
            r = cp.add_run(value); r.bold = i == 0
    R.para("", space_after=10)
    R.para("External Viva", True, align=C, space_after=4)
    t = doc.add_table(rows=3, cols=2, style="Table Grid")
    for k, value in enumerate(("Name of the Examiner", "Signature with Date")):
        r = t.cell(0, k).paragraphs[0].add_run(value); r.bold = True
    for i in (1, 2):
        t.cell(i, 0).paragraphs[0].add_run(f"{i}.")

    # --- Declaration ------------------------------------------------------------------------
    R.page_break()
    R.para("DECLARATION", True, size=16, align=C, space_after=14)
    R.para(f"We, {names}, students of the fifth semester B.E. in Artificial Intelligence and Machine Learning, "
           f"B.M.S. College of Engineering, Bengaluru, hereby declare that the mini project work entitled "
           f"**“{TITLE}”** has been carried out by us under the guidance of {GUIDE}, Department of Machine "
           "Learning, and submitted in partial fulfilment of the requirements of the course Mini Project Work "
           "(24AM5PWMPW) during the academic year 2026–2027. The work in this report has not been submitted "
           "for any other degree or course.")
    R.para("", space_after=24)
    R.para("Place: Bengaluru", space_after=0)
    R.para("Date:", space_after=30)
    t = doc.add_table(rows=len(TEAM) + 1, cols=3, style="Table Grid")
    for k, value in enumerate(("Name", "USN", "Signature")):
        r = t.cell(0, k).paragraphs[0].add_run(value); r.bold = True
    for i, (name, usn) in enumerate(TEAM, 1):
        t.cell(i, 0).paragraphs[0].add_run(name); t.cell(i, 1).paragraphs[0].add_run(usn)

    # --- Acknowledgement ----------------------------------------------------------------------
    R.page_break()
    R.para("ACKNOWLEDGEMENT", True, size=16, align=C, space_after=14)
    R.para(f"We thank our guide, **{GUIDE}**, Department of Machine Learning, for the guidance, reviews and "
           "suggestions that shaped this project at every stage.")
    R.para("We thank the Head of the Department of Machine Learning and the Principal, B.M.S. College of "
           "Engineering, for the facilities and the opportunity to carry out this work, and the mini project "
           "coordinators, Prof. Shridevi A Desai and Prof. Spoorti Admani, for organising the reviews.")
    R.para("We also thank the faculty and staff of the department, and our families and friends, for their "
           "support throughout the project.")
    for name, usn in TEAM:
        R.para(f"{name} ({usn})", align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=0)

    # --- Abstract ---------------------------------------------------------------------------
    R.page_break()
    R.para("ABSTRACT", True, size=16, align=C, space_after=14)
    sc = n.get("sim_cmp", {})
    R.para("A student's week depends on three sources of information that are handled by hand today: the "
           "printed college timetable, a busy inbox spread over a college and a personal mailbox, and a commute "
           "across Bengaluru that changes with the hour and the rain. This project builds three machine-learning "
           "modules on data from the student's own phone app (PathOS, used read-only) and joins them into one "
           "weekly planner.")
    R.para(f"**Timetable recognition** fine-tunes the Table Transformer (DETR) table detector and structure model on "
           f"synthetic photographed timetables and reads each cell with OCR. On {n['tt_heldout_n']} timetable styles "
           f"never seen in training it reads sessions with an F1 score of {f3(n['tt_heldout_f1'])}, against "
           f"{f3(n['tt_heldout_pathos_f1'])} for the reader in PathOS, and it reads both real timetables fully. "
           f"**E-mail understanding** fine-tunes DistilBERT to classify mail as an event, task, update or noise "
           f"and to tag dates, times, places and courses; it classifies {n['mail_real_acc']:.0%} of "
           f"{n['mail_real_n']} real mails correctly (macro-F1 {n['mail_real_f1']:.2f}) against "
           f"{n['mail_real_rules_acc']:.0%} for keyword rules, and extracts details with a span F1 of "
           f"{n['mail_span_f1']:.2f}. **Travel-time prediction** learns a LightGBM correction to a route planner "
           f"from the student's {n['tr_trips']} logged trips with weather and calendar features, and a conformal "
           f"90th-percentile bound for a safe time to leave. On {n['tr_tested']} later trips its mean error is "
           f"{n['tr_lightgbm']:.1f} minutes against {n['tr_planner']:.1f} for the planner, a gain that is not yet "
           f"statistically significant, while the bound covers {n['tr_p90']:.0f}% of trips; on a simulated semester "
           + (f"with larger delays it is {-sc['planner']['mean_diff_min']:.1f} minutes a trip better than the "
              "planner (p < 0.001). " if sc else ". "))
    R.para("Every model is tested on data it never trained on, against the method the student's app uses "
           "today. All models run on a laptop and mail is only read, so no personal data leaves the machine.")
    R.para("**Keywords:** table structure recognition, Table Transformer, DistilBERT, e-mail classification, "
           "named-entity tagging, travel-time prediction, LightGBM, conformal prediction, walk-forward evaluation.")

    # --- Contents -----------------------------------------------------------------------------
    R.page_break()
    R.para("CONTENTS", True, size=16, align=C, space_after=10)
    contents = [
        ("Abstract", []),
        ("1  Introduction", ["1.1 Overview", "1.2 Motivation", "1.3 Problem Statement", "1.4 Objectives", "1.5 Scope",
                              "1.6 Organisation of the Report"]),
        ("2  Literature Survey", ["2.1 Table Detection and Structure Recognition", "2.2 Language Models for E-mail",
                                  "2.3 Travel-Time Estimation", "2.4 Prediction Intervals under Drift", "2.5 Summary and Research Gap"]),
        ("3  Requirements and Data", ["3.1 Functional Requirements", "3.2 Non-Functional Requirements",
                                      "3.3 Hardware and Software", "3.4 Data"]),
        ("4  System Design", ["4.1 High Level Design", "4.2 Low Level Design", "4.3 Evaluation Design"]),
        ("5  Implementation", ["5.1 Timetable Recognition", "5.2 E-mail Understanding", "5.3 Travel-Time Prediction",
                               "5.4 Weekly Planner and Demo", "5.5 Tools, Pipeline and Testing"]),
        ("6  Results and Discussion", ["6.1 Metrics", "6.2 Timetable Recognition", "6.3 E-mail Understanding",
                                       "6.4 Travel-Time Prediction", "6.5 Comparison with the Existing System", "6.6 Limitations"]),
        ("7  Conclusion and Future Work", []),
        ("References", []),
        ("Appendix A  Running the Project", []),
        ("Appendix B  Mail Kinds and Labelling Rules", []),
    ]
    for head, subs in contents:
        p = R.para(head, True, space_after=0); p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(3)
        for sub in subs:
            p = R.para(sub, space_after=0); p.paragraph_format.left_indent = Inches(0.4)
            p.paragraph_format.line_spacing = 1.0

    # === Chapter 1 =========================================================================
    R.h1("Introduction")
    R.h2("Overview")
    for line in texts["intro"]:
        R.para(line)
    R.para("The three modules are: (1) **timetable recognition**, which turns a photograph of a college "
           "timetable into a weekly schedule; (2) **e-mail understanding**, which finds the events, deadlines and "
           "class changes in the student's mail; and (3) **travel-time prediction**, which says when to leave and "
           "how to travel. A weekly planner joins them: the schedule, minus classes cancelled by mail, plus events "
           "and tasks found in mail, each with a time to leave, a route and a fare.")
    R.h2("Motivation")
    R.para("PathOS, the student's iPhone app, already records the inputs: a schedule read from a timetable photo, "
           f"the mail it has fetched ({m['real']['mails']:,} mails over three months across two mailboxes), and every "
           "trip the phone sees. Its methods, however, are hand-written: a document reader with repair rules for "
           "timetables, keyword rules for mail, and the median ratio of past trips for travel time. Each fails in a "
           "way that costs the student time: retyping a misread timetable, missing a deadline buried among "
           "newsletters, or leaving too late on a rainy morning. This project asks whether learned models, trained "
           "mostly on synthetic data and checked on the student's real data, do better than those rules.")
    R.h2("Problem Statement")
    R.para(texts["problem"][0])
    R.h2("Objectives")
    R.bullets([o.split("  ", 1)[-1] for o in texts["objectives"]], numbered=True)
    R.h2("Scope")
    R.bullets(texts["scope"])
    R.h2("Organisation of the Report")
    R.para("Chapter 2 surveys the literature for each module. Chapter 3 lists the requirements and the data. "
           "Chapter 4 presents the design, and Chapter 5 the implementation of each module and the planner. "
           "Chapter 6 reports and discusses the results against the existing methods, and Chapter 7 concludes.")

    # === Chapter 2 =========================================================================
    R.h1("Literature Survey")
    papers = {i + 1: p for i, p in enumerate(texts["papers"])}

    def paper(k, ref):
        p = papers[k]
        cite, summary = p[1], p[2]
        lim = p[p.index("Limitations:") + 1] if "Limitations:" in p else ""
        sol = p[p.index("Solutions Addressed:") + 1] if "Solutions Addressed:" in p else ""
        R.para(f"**{cite.split(',')[0].split(' and ')[0].strip()} et al. [{ref}]** — {summary} "
               f"**Limitations:** {lim} **In this project:** {sol}")

    R.h2("Table Detection and Structure Recognition")
    paper(1, 2); paper(4, 4)
    R.h2("Language Models for E-mail")
    paper(6, 6); paper(5, 5); paper(8, 8)
    R.h2("Travel-Time Estimation")
    paper(2, 3); paper(7, 7)
    R.para("**Wang et al. [10]** show that a simple baseline, the median time of neighbouring trips between the "
           "same zones at the same hour, is hard to beat on large taxi data; it is used here as the baseline for "
           "the New York taxi check. **Ke et al. [9]** introduce LightGBM, a gradient-boosted decision tree that "
           "trains quickly and suits small tabular data such as one student's trips.")
    R.h2("Prediction Intervals under Drift")
    paper(3, 1)
    R.h2("Summary and Research Gap")
    w3 = texts["week3"]
    rows = [["Module", "State of the art", "Existing app (PathOS)", "Gap", "This project"]]
    for name, body in zip(w3[0::2], w3[1::2]):
        parts = {k: v.strip().rstrip(".") for k, v in
                 (seg.split(":", 1) for seg in body.split(". ") if ":" in seg)}
        rows.append([name, parts.get("State of the art", ""), parts.get("Existing app (PathOS)", parts.get("Existing app", "")),
                     parts.get("Gap", ""), parts.get("Ours", "")])
    R.table(rows, [1.0, 1.35, 1.2, 1.35, 1.3], "State of the art, the existing app and the gap, by module", size=9.5, text=True)

    # === Chapter 3 =========================================================================
    R.h1("Requirements and Data")
    R.h2("Functional Requirements")
    R.bullets([fr.replace("  ", ": ", 1) for fr in texts["fr"]])
    R.h2("Non-Functional Requirements")
    R.bullets([f"**{x.split(':', 1)[0]}:**{x.split(':', 1)[1]}" for x in texts["nfr"]])
    R.h2("Hardware and Software")
    R.table([["Item", "Used"],
             ["Computer", "A Mac with Apple silicon; models train and run on its GPU through PyTorch's MPS backend"],
             ["Phone", "iPhone with the PathOS app: the source of trips, receipts, schedule and mail (read-only)"],
             ["Language", "Python 3.12, managed with uv"],
             ["Deep learning", "PyTorch, Hugging Face Transformers, timm"],
             ["Machine learning", "LightGBM, scikit-learn, SHAP"],
             ["Vision and OCR", "OpenCV, Apple Vision OCR (Tesseract as fallback), Pillow"],
             ["Data", "pandas, Parquet, Open-Meteo weather API, IMAP"],
             ["MLOps", "DVC pipeline, MLflow tracking, pytest, Git"],
             ["Interface", "Gradio (local web demo), command-line tool"]],
            [1.6, 4.6], "Hardware and software used", text=True)
    R.h2("Data")
    R.para("Training data is mostly synthetic, generated with exact labels; the student's real data is kept for "
           "testing. Every result in Chapter 6 states which data it comes from.")
    R.table([["Data", "Size", "Used for"],
             ["Synthetic timetables (drawn)", "2,500 + 3,000 pages; 150 unseen styles for testing", "training and testing module 1"],
             ["Real timetables", "2 (the student's own; another college's phone photo)", "testing module 1"],
             ["Synthetic inbox", f"{n['mail_train']:,} training and {n['mail_test']:,} test mails; 64 hand-written validation mails", "training and testing module 2"],
             ["Real mail (PathOS)", f"{m['real']['mails']:,} mails; {n['mail_real_n']} labelled; {n['mail_decided']} add/dismiss decisions", "testing module 2"],
             ["Real trips (PathOS)", f"{n['tr_trips']} trips, {n['fare_receipts']} ride receipts", "training and testing module 3"],
             ["Weather (Open-Meteo)", "hourly rain and temperature, Bengaluru", "features for module 3"],
             ["Simulated semester", f"{n.get('sim_trips', '—')} trips, 70 college days", "stress-testing module 3"],
             ["NYC taxi, January 2025", f"{nyc['train_trips']:,} training and {nyc['test_trips']:,} test trips", "checking module 3 at scale"]],
            [1.7, 2.8, 1.7], "Data sources", text=True)
    R.para("Coordinates from PathOS are rounded to a 500 m grid before anything is saved, mail is fetched "
           "read-only and the mail password stays in the macOS Keychain.")

    # === Chapter 4 =========================================================================
    R.h1("System Design")
    R.h2("High Level Design")
    fig = R.figure(hld, "High level design: inputs, the three modules and the weekly planner", 6.0)
    R.para(f"{fig} shows the system. Four inputs (a timetable photo, the two mailboxes, the PathOS backup and "
           "context data such as weather and fares) feed three modules. Timetable recognition produces the "
           "weekly schedule; e-mail understanding produces events, tasks and class changes, matched to the "
           "schedule's courses; travel-time prediction gives a time range, a fare and the risk of being late. "
           "The weekly planner combines them into one view of the week.")
    R.h2("Low Level Design")
    fig = R.figure(lld, "Low level design: the pipeline of each module", 6.0)
    R.para(f"{fig} shows each module as a pipeline.")
    R.bullets([
        "**Timetable:** deskew and square up the photo (OpenCV) → find the table (fine-tuned DETR) → find the grid "
        "from the printed ruling lines, else with the Table Transformer → read each cell (Apple Vision OCR), "
        "re-reading doubtful cells → parse days, times, merged cells and electives into sessions.",
        "**E-mail:** fetch over IMAP (read-only) → clean quotes, footers and links → classify the kind with "
        "DistilBERT → tag date, time, place and course with a second DistilBERT → resolve dates and match courses "
        "to the timetable → merge duplicates into events, tasks and class changes.",
        "**Travel:** trips and receipts from the backup → clean double-logged rides and misread walks → build "
        "features (hour, weekday, rain, distance, mode, route history) → LightGBM on log(actual / planned) → "
        "conformal upper bound scaled by mode and rain → route and fare."])
    R.h2("Evaluation Design")
    R.bullets([
        "**Baselines are the methods in use today:** PathOS's timetable reader, its keyword rules and on-device "
        "mail model, and its travel-time rule; plus standard models (TF-IDF with logistic regression, ridge "
        "regression, random forest) and a local large language model.",
        "**Synthetic test data comes from held-out generators:** fonts, layouts and mail templates used for "
        "testing never appear in training.",
        "**Real data is used only for testing.** Real mail labels never enter training; real trips are tested "
        "walk-forward, training on earlier weeks and testing on the next.",
        "**Model choices are made on validation data only:** for example the ensemble weight for mail and the "
        "feature set for travel, which is chosen inside the training weeks."])

    # === Chapter 5 =========================================================================
    R.h1("Implementation")
    R.h2("Timetable Recognition")
    R.h3("Synthetic training data")
    R.para("A generator draws timetables the way colleges print them: days as rows or columns, time slots of "
           "varying length, labs merged across periods, electives sharing a slot, breaks and lunch, rooms and "
           "faculty names, in a range of fonts and ruling styles (fully ruled, horizontal lines only, outer "
           "border only, none). Pages are then distorted like phone photos (tilt, perspective, blur, shadow, "
           "JPEG noise), sometimes with a second faculty table on the page. Each page comes with its exact "
           "answer key. Fonts, layouts and styles used for the 150 test pages are held out of training.")
    R.h3("Models and training")
    R.para("Both models of the Table Transformer [2] are fine-tuned: the detector, which finds the table on the "
           "page, and the structure model, which finds rows, columns, header cells and spanning cells. Training "
           f"ran in two rounds on the laptop's GPU: 2,500 pages for 6 epochs, then {tt['round_2']['structure']}. "
           f"The detector was {tt['round_2']['detector']}.")
    R.h3("Grid, OCR and parsing")
    R.para("When a table is fully ruled, its grid is read directly from the printed lines found with OpenCV "
           "morphology; the structure model's grid is used as a cross-check and for every table that is not fully "
           "ruled. Apple Vision OCR reads each cell; low-confidence cells are cropped, enlarged and read again, and "
           "flagged for the student to check if still doubtful. A parser maps the grid to sessions: it finds the "
           "day and time headers, spreads merged cells over the periods they cover, splits electives (\"IOT / KDD\") "
           "and separates subject from room.")
    R.h3("Failure analysis")
    steps = [("Round 1 structure, Microsoft's detector", "v1_structure_pretrained_detector"),
             ("Round 1 structure, fine-tuned detector", "v1_structure_finetuned_detector"),
             ("Round 2 structure, fine-tuned detector", "v2_structure_finetuned_detector")]
    rows = [["Step", "Sessions F1", "Perfect pages", "Courier New", "Horizontal lines only", "With a faculty table"]]
    for label, key in steps:
        h = ab[key]["synthetic_heldout"]; b = h["breakdown"]
        rows.append([label, f3(h["full_f1"]), f"{h['perfect']}/{h['timetables']}", f"{b['font']['Courier New']['mean_f1']:.2f}",
                     f"{b['lines']['horizontal']['mean_f1']:.2f}", f"{b['faculty_table']['True']['mean_f1']:.2f}"])
    R.para("The first version was weakest on monospace fonts, on tables ruled only horizontally, and on pages with "
           "a second (faculty) table, which the detector confused with the timetable. Fine-tuning the detector "
           "and a second round of structure training on harder pages fixed most of this:")
    R.table(rows, [2.2, 0.8, 0.8, 0.8, 0.9, 0.9], "What each fix bought on the 150 held-out pages", size=9.5)

    R.h2("E-mail Understanding")
    R.h3("Synthetic inbox")
    R.para(f"A generator writes the mail a Bengaluru student receives: class and lab notices, exams and results, "
           "fee and registration deadlines, fests and talks, deliveries and ride receipts, newsletters and "
           "promotions, each with its kind, whether a student would act on it, and the exact character spans of "
           f"its date, time, place and course. {n['mail_train']:,} mails are used for training and {n['mail_test']:,} "
           "for testing, the latter written from templates and senders kept out of training. Sixty-four mails "
           "written by hand serve as a validation set.")
    R.h3("Models")
    R.bullets([
        "**Classifier:** DistilBERT [5] with two output heads on the [CLS] token: the kind (event, task, update, "
        "ignore; softmax) and whether the student will act on it (sigmoid), trained jointly for 4 epochs.",
        "**Detail tagger:** a second DistilBERT tags each token with BIO labels for DATE, TIME, PLACE and COURSE. "
        "Dates are then resolved against the mail's date (\"next Friday\", \"tomorrow\") and courses matched to the "
        "timetable's subjects.",
        "**Baselines:** PathOS's keyword rules and its on-device model's proposals; TF-IDF features with logistic "
        "regression; and a local LLM (Qwen2.5-1.5B) prompted zero-shot and few-shot.",
        f"**Ensemble:** a weighted average of TF-IDF and DistilBERT probabilities, the weight chosen on validation "
        f"mail; the chosen weight was {m.get('ensemble_weight_tfidf', 0)} on TF-IDF, so DistilBERT alone is used.",
        "**Active learning:** the classifier ranks unlabelled mail by uncertainty (smallest margin between the two "
        "most likely kinds) so the student labels the most useful mails first."])
    R.h3("Real mail")
    R.para("Real mail is read over IMAP from the college and personal mailboxes, or from PathOS's export, and "
           "cleaned of quoted replies, signatures and links. It is used only for testing: real labels never enter "
           "training, and the student's add or dismiss decisions in PathOS join the act head's training only once "
           "there are at least 20 of each. " + {
               "student": "A labelling tool shows each real mail without any proposed answer, so the test labels are "
                          "the student's own judgement.",
               "assistant": "The test labels were given by an AI assistant that saw only each mail's sender, subject and "
                            "summary, never a model's answer, and applied the written definitions of the four kinds "
                            "(Appendix B) the same way every time; mails it could not decide were left out. A labelling "
                            "tool lets the student replace them with their own answers.",
           }.get(n["mail_labels_by"], "The test labels are drafts; a labelling tool shows each real mail without any "
                                      "proposed answer so the student can confirm them."))

    R.h2("Travel-Time Prediction")
    R.h3("Trips and features")
    R.para("PathOS's travel log records every stretch of travel the phone sees: mode, start and end time, distance, "
           "origin and destination. Each stretch becomes a training example: the route planner's time for that "
           "mode and distance at that hour against the time it really took. Features are the planned time and "
           "speed, straight-line distance, mode, hour (as sine and cosine), weekday, peak hours, holidays, rain in "
           "the hour and the hour before, temperature, and the history of the same route.")
    R.h3("Model")
    R.para("LightGBM [9] predicts r = log(actual / planned), the correction to the planner, so the prediction is "
           "planned × exp(r̂): the model only has to learn how this student's trips differ from the plan, which "
           "suits a few hundred examples. Ridge regression and a random forest are trained on the same target as "
           "further baselines. The feature set is chosen by an inner walk-forward inside the training weeks only, "
           "between all features and all features without route history.")
    R.h3("Safe leave-by time")
    R.para("The time to leave uses an upper bound rather than the typical time. A normalised Mondrian conformal "
           "bound [1] is used: residuals r − r̂ on calibration trips are scaled by the spread of their group "
           "(mode × rain), weighted towards recent weeks (half-life four weeks), and the weighted 90th percentile "
           "q gives the bound planned × exp(r̂ + q·s_group). By construction it covers about 90% of trips when "
           "recent weeks resemble the coming one.")
    R.h3("Fares, late arrival and time left")
    R.bullets([
        "**Fares:** PathOS's tariff rule per vehicle, corrected with ridge and LightGBM models trained on the "
        "student's ride receipts.",
        "**Late arrival:** a two-step model turns the predicted distribution of travel time into the probability "
        "of arriving after the first class, compared with a direct classifier and the base rate.",
        "**Time left mid-trip:** at each change of mode, the remaining time is predicted from the legs still to go."])
    R.h3("Check at scale")
    R.para("The same method (planner correction, LightGBM, conformal bound) is run on a month of New York taxi "
           "trips, with the neighbour baseline of Wang et al. [10], to check that it holds at scale.")

    R.h2("Weekly Planner and Demo")
    R.para("The planner builds the student's week: the timetable sessions for each day, minus classes cancelled "
           "by mail, plus events and tasks found in mail with their dates, times and places. For the first class "
           "of each day and each event with a place, it plans the trip from wherever the student will be, door to "
           "door, and gives the time to leave from the upper bound, the route (walk, auto, bike taxi, cab, metro) "
           "and the fare. A Gradio demo on the laptop has five pages: My week, Timetable (read a new photo), Mail "
           "(the classified inbox), Getting there (ways to a place, ranked) and How well it works (the results).")
    R.h2("Tools, Pipeline and Testing")
    R.bullets([
        "**One command-line tool**, ontime, runs every step: copy PathOS's data off the phone, simulate, train and "
        "evaluate each module, read a timetable, fetch and read mail, plan the week, label mail, and start the demo.",
        "**DVC** describes the pipeline (simulate → travel, mail, timetable) so dvc repro rebuilds data, models "
        "and results; **MLflow** records the parameters and metrics of every run.",
        f"**{test_count()} automated tests** (pytest) cover the timetable parser and grid, mail rules, dates, span alignment "
        "and labels, the travel features and evaluation, and the planner.",
        "**Privacy:** the PathOS app is never modified; its data is copied read-only; coordinates are rounded; "
        "the mail password stays in the Keychain; personal data is excluded from the code repository."])

    # === Chapter 6 =========================================================================
    R.h1("Results and Discussion")
    R.h2("Metrics")
    R.bullets([
        "**Sessions F1** (timetable): a predicted session counts as right only if its day, start, end and subject "
        "all match the answer key; F1 is the harmonic mean of precision and recall over sessions.",
        "**Accuracy and macro-F1** (mail kind): macro-F1 averages the F1 of the four kinds, so the rare kinds count "
        "as much as the common ones. **Span F1** scores the tagged details. **AUC** scores the act head's ranking.",
        "**MAE** (travel): mean absolute error in minutes; **within ±5 min**: the share of trips predicted within "
        "five minutes; **P90 coverage**: the share of trips that took no longer than the upper bound (target 90%).",
        "**Brier score** (late arrival): the mean squared error of the predicted probability; lower is better.",
        "**Significance:** for travel, the paired difference in absolute error between two methods on the same "
        "trips, with a 95% bootstrap interval and the Wilcoxon signed-rank test."])

    R.h2("Timetable Recognition")
    readers = tt["readers"]
    rows = [["Reader", f"{n['tt_heldout_n']} unseen styles", "Our schedule, 6 college styles", "2 real timetables", "Perfect unseen pages"]]
    for label, key in (("PathOS's reader (existing)", "pathos_reader"), ("Table Transformer, pretrained", "tatr_pretrained"),
                       ("Table Transformer, fine-tuned (ours)", "tatr_finetuned")):
        rows.append([label, f3(readers["synthetic_heldout"][key]["full"]["f1"]), f3(readers["real_schedule"][key]["full"]["f1"]),
                     f3(readers["real_photos"][key]["full"]["f1"]), f"{readers['synthetic_heldout'][key]['timetables_perfect']}/{n['tt_heldout_n']}"])
    tab = R.table(rows, [2.2, 1.0, 1.2, 1.0, 0.9], "Sessions F1 by reader and test set", ours=3, size=10)
    st = tt["structure"]
    R.para(f"{tab} gives the results. The fine-tuned model reads sessions with F1 {f3(n['tt_heldout_f1'])} on styles it "
           f"never saw, against {f3(n['tt_heldout_pathos_f1'])} for PathOS's reader, and reads "
           f"{n['tt_heldout_perfect']} of {n['tt_heldout_n']} unseen pages perfectly against "
           f"{n['tt_heldout_pathos_perfect']}. On the two real timetables it reads all {n['tt_photos_sessions']} "
           "sessions (28 on the student's own, 22 on another college's). Structure recall on held-out crops rose "
           f"from {st['pretrained']['row_recall']:.2f} to {st['finetuned']['row_recall']:.2f} for rows and from "
           f"{st['pretrained']['spanning_recall']:.2f} to {st['finetuned']['spanning_recall']:.2f} for merged cells. "
           "Flags are useful: 56% of flagged sessions were really misread, against 12% of all sessions. The "
           "student's own timetable is scored against the schedule PathOS saved from it, an answer key made by "
           "PathOS's reader, which favours PathOS.")
    R.figure(FIGURES / "timetable_readings.png", "The grid found on two real timetables: the student's (top) and another college's", 5.6)

    R.h2("E-mail Understanding")
    real, syn = m["kind"]["real"], m["kind"]["synthetic_heldout"]
    sample, val = m["kind"].get("synthetic_heldout_sample", {}), m["kind"].get("validation", {})
    rows = [["Model", f"Real accuracy ({n['mail_real_n']})", "Real macro-F1", "Validation macro-F1", f"Held-out macro-F1"]]
    for label, key in (("PathOS keyword rules (existing)", "pathos_rules"), ("PathOS on-device model (existing)", "pathos_on_device_model"),
                       ("Local LLM, zero-shot", "local_llm_zero_shot"), ("Local LLM, few-shot", "local_llm_few_shot"),
                       ("TF-IDF + logistic regression", "tfidf_logreg"), ("DistilBERT, fine-tuned (ours)", "distilbert")):
        if key not in real:
            continue
        held = syn.get(key) or sample.get(key)
        rows.append([label, f"{real[key]['accuracy']:.1%}", f3(real[key]["macro_f1"]),
                     f3(val[key]["macro_f1"]) if key in val else "—", f3(held["macro_f1"]) if held else "—"])
    tab = R.table(rows, [2.2, 1.0, 0.9, 1.0, 1.0], "Mail kind: accuracy and macro-F1", ours=len(rows) - 1, size=10)
    R.para(f"{tab} compares the classifiers. DistilBERT classifies {n['mail_real_acc']:.0%} of real mail correctly "
           f"(macro-F1 {n['mail_real_f1']:.2f}{mail_label_note(n, inside=True)}), against {n['mail_real_rules_acc']:.0%} for PathOS's keyword "
           f"rules and {n['mail_real_tfidf_f1']:.2f} macro-F1 for TF-IDF. {mail_errors(n)} The synthetic training mail "
           "has few of either, which is where more training data would help most. General models do poorly here: the "
           "local LLM and PathOS's on-device model rarely answer \"ignore\", because a general model does not know "
           "which mail this student ignores; the on-device model files most mail as a task or an update. The "
           "validation scores are optimistic, since that set guided error analysis.")
    fx = m["extraction"]["fields"]
    rows = [["Details right", "Date", "Time", "Place", "Course"]]
    for label, key in (("Keyword rules", "rules"), ("DistilBERT tagger (ours)", "distilbert_tagger")):
        rows.append([label] + [f"{fx[key][k]:.0%}" if fx[key].get(k) is not None else "—" for k in ("date", "time", "place", "course")])
    tab = R.table(rows, [2.2, 0.9, 0.9, 0.9, 0.9], "Details extracted from held-out mail", ours=2, size=10)
    R.para(f"Details ({tab}) are extracted with a span F1 of {n['mail_span_f1']:.2f}. The rules find dates and times "
           "but almost never places or courses. Fixing misaligned spans in the shortened synthetic mails raised "
           f"span F1 from 0.77 to {n['mail_span_f1']:.2f}. Whether the student will act on a mail is ranked with AUC "
           f"{n['mail_act_auc']:.2f} on held-out synthetic mail; on real mail, only {n['mail_added']} of "
           f"{n['mail_decided']} decided mails were added, too few to judge.")
    al = m["active_learning"]
    fig = R.figure(FIGURES / "mail_active_learning.png", "Active learning: labels chosen by uncertainty against random labels", 4.6)
    R.para(f"{fig} shows active learning: 100 labels chosen by uncertainty reach macro-F1 "
           f"{al['uncertainty']['100']:.2f}, 100 random ones {al['random']['100']:.2f}; after 200 labels, "
           f"{al['uncertainty']['200']:.2f} against {al['random']['200']:.2f}.")

    R.h2("Travel-Time Prediction")
    s = j["scores"]
    rows = [["Method", "MAE (min)", "RMSE (min)", "Within ±5 min", "Bias (min)"]]
    for label, key in (("Planner (map estimate)", "planner"), ("PathOS's learned rule (existing)", "pathos_rule"),
                       ("Ridge regression", "ridge"), ("Random forest", "random_forest"),
                       ("LightGBM, all features", "lightgbm_all_features"), ("LightGBM, features chosen (ours)", "lightgbm")):
        v = s[key]
        rows.append([label, f"{v['mae_min']:.2f}", f"{v['rmse_min']:.2f}", f"{v['within_5min_pct']:.0f}%", f"{v['bias_min']:+.2f}"])
    tab = R.table(rows, [2.4, 0.9, 0.9, 1.0, 0.9], f"Journey time on the student's real trips ({n['tr_tested']} tested over {n['tr_weeks']} weeks)", ours=6, size=10)
    c = n["tr_cmp"]
    rows = [["LightGBM compared with", "Mean difference (min)", "95% interval", "Wilcoxon p", "Significant"]]
    for label, key in (("Planner", "planner"), ("PathOS's rule", "pathos_rule"), ("Random forest", "random_forest")):
        rows.append([label, f"{c[key]['mean_diff_min']:+.2f}", f"[{c[key]['ci95_low']:+.2f}, {c[key]['ci95_high']:+.2f}]",
                     f"{c[key]['wilcoxon_p']:.3f}", "yes" if c[key]["significant"] else "no"])
    tab2 = R.table(rows, [2.0, 1.2, 1.3, 0.9, 0.8], "Paired comparison on the same real trips (negative: LightGBM better)", size=10)
    R.para(f"{tab} and {tab2} give the results on the student's {n['tr_trips']} real trips. LightGBM has the "
           f"lowest error among the planner-based methods ({n['tr_lightgbm']:.2f} min against {n['tr_planner']:.2f} "
           f"for the planner and {n['tr_pathos_rule']:.2f} for PathOS's rule) and the smallest bias, but the paired "
           "tests show the gain over the planner is within noise, and LightGBM ties the random forest. The planner "
           "is already close on this student's short commutes, and 60 test trips are few. With so little data, the "
           f"planned time alone did as well as the full feature set (ablation MAE {n['tr_ablation']['planned time only']:.2f} "
           f"against {n['tr_ablation']['all features']:.2f}).")
    if js:
        cs = js["compared_with_lightgbm"]; ss = js["scores"]
        R.para(f"On the simulated semester ({js['trips']} trips, {js['tested_trips']} tested over {js['weeks_tested']} "
               "weeks), where rain and peak-hour delays are larger, the learned correction pays off clearly: LightGBM's "
               f"error is {ss['lightgbm']['mae_min']:.2f} min against {ss['planner']['mae_min']:.2f} for the planner "
               f"({cs['planner']['mean_diff_min']:+.2f} min a trip, 95% interval [{cs['planner']['ci95_low']:+.2f}, "
               f"{cs['planner']['ci95_high']:+.2f}], p < 0.001) and {ss['pathos_rule']['mae_min']:.2f} for PathOS's rule "
               f"(p = {cs['pathos_rule']['wilcoxon_p']:.3f}).")
    fig = R.figure(FIGURES / "travel_predicted_vs_actual.png", "Predicted against actual minutes on the real test trips", 6.0)
    fig2 = R.figure(FIGURES / "travel_p90_coverage.png", "Coverage of the upper bound by week on real trips", 4.4)
    R.para(f"The conformal upper bound covers {n['tr_p90']:.0f}% of real test trips (target 90%), against "
           f"{n['tr_p90_raw']:.0f}% for a quantile LightGBM alone, with a mean margin of {n['tr_p90_margin']:.1f} "
           f"minutes ({fig2}). It is conservative: with few trips per group the bound is wide.")
    fig = R.figure(FIGURES / "travel_shap_summary.png", "What moves the prediction: SHAP values on the real trips", 4.6)
    R.para(f"{fig} explains the model with SHAP values: the planned time and speed matter most, then peak hours, "
           "temperature and distance.")
    rows = [["Check", "Data", "Result"],
            ["Fares", f"{fares['tested']} real receipts", f"ridge ₹{n['fare']['ridge']:.1f} error; PathOS's rule ₹{n['fare']['pathos_rule']:.1f}; tariff only ₹{n['fare']['tariff_only']:.1f}"],
            ["Late arrival", f"{late['source']}, {late['tested_days']} mornings", f"Brier {late['scores']['two_step']['brier']:.3f} (two-step), {late['scores']['direct']['brier']:.3f} (direct), {late['scores']['base_rate']['brier']:.3f} (base rate)"],
            ["Time left mid-trip", f"{mid['source']}, {mid['boundaries']} stops", f"{mid['mae_min']['midtrip_p50']:.1f} min error against {mid['mae_min']['planner']:.1f} for the planner"],
            ["At scale", f"NYC taxi, {nyc['test_trips']:,} trips", f"LightGBM {nyc['scores']['lightgbm']['mae_min']:.2f} min; neighbours {nyc['scores']['neighbour']['mae_min']:.2f}; planner {nyc['scores']['planned']['mae_min']:.2f}; P90 coverage {nyc['p90_coverage_pct']:.0f}%"]]
    tab = R.table(rows, [1.2, 1.9, 3.1], "Fares, late arrival, time left and the check at scale", size=10, text=True)
    R.para(f"{tab} gives the remaining results. Fares are learned from receipts with a ₹{n['fare']['ridge']:.1f} error. "
           "The late-arrival and mid-trip models are tested on the simulated semester: PathOS has logged arrivals at "
           "college only since 30 October, giving 18 usable mornings, below the 40 needed for a meaningful test. "
           "On New York taxi data the method beats the neighbour baseline by a wide margin, but the bound covers "
           f"only {nyc['p90_coverage_pct']:.0f}%: the test week ran slower than the calibration weeks, and a "
           "conformal bound holds only when the weeks behave alike [1].")

    R.h2("Comparison with the Existing System")
    tab = R.table([["Objective", "This project", "PathOS today"],
                   ["Timetable photo → weekly schedule", f"F1 {f3(n['tt_heldout_f1'])} on unseen styles; real timetables read fully", f"F1 {f3(n['tt_heldout_pathos_f1'])}"],
                   ["Mail → events, tasks, updates, details", f"{n['mail_real_acc']:.0%} of real mail right; details span F1 {n['mail_span_f1']:.2f}", f"{n['mail_real_rules_acc']:.0%} (keyword rules)"],
                   ["Travel time and leave-by bound", f"{n['tr_lightgbm']:.2f} min error; bound covers {n['tr_p90']:.0f}%", f"{n['tr_pathos_rule']:.2f} min (learned rule)"],
                   ["Weekly plan", "schedule + mail + travel in one view", "separate screens"]],
                  [2.0, 2.6, 1.6], "Objectives against the existing system", text=True)
    R.para(f"{tab} summarises the comparison. All three modules beat PathOS's current methods on data they never "
           "trained on; the timetable and mail gains are large, the travel gain is clear on the simulated semester "
           "and not yet significant on the student's real trips.")
    R.h2("Limitations")
    R.bullets([
        f"**Small real test sets:** two real timetables, {n['mail_real_n']} labelled real mails and {n['tr_tested']} "
        "real test trips. The synthetic and simulated results are larger, but they show the method works, not how "
        "it does in Bengaluru.",
        "**Real-mail labels**" + {
            "student": " come from one student, so they reflect one person's idea of what matters.",
            "assistant": " were given by an AI assistant from the written definitions, not by the student, so they "
                         "test whether the model follows the definitions rather than one person's sense of what "
                         "matters. The same assistant helped write the synthetic mail, so the score may be a little "
                         "higher than it would be against the student's own labels.",
        }.get(n["mail_labels_by"], " were drafted and are being confirmed by the student with the labelling tool."),
        "**Newsletters on the live inbox:** on the student's personal mailbox, some professional-society "
        "newsletters are classified as events; more real labels are the fix.",
        "**Late arrival and time left mid-trip** are tested only on the simulated semester until there are enough "
        "college mornings.",
        "**One student:** the travel models learn one person's trips; another student needs their own history."])

    # === Chapter 7 =========================================================================
    R.h1("Conclusion and Future Work")
    R.para("This project built three machine-learning modules on a student's own data and joined them into one "
           "weekly planner. A fine-tuned Table Transformer reads photographed timetables far better than the "
           "existing reader; fine-tuned DistilBERT models find what matters in the student's mail and its details; "
           "and a LightGBM correction to the route planner, with a conformal upper bound, gives a safe time to leave. "
           "Every model was tested on data it never trained on, against the method the student's app uses today, "
           "with real data kept for testing only, and everything runs on a laptop without sending personal data "
           "anywhere.")
    R.para("The work also showed where the evidence is thin. On the student's real commutes the planner is "
           "already close, so the travel model's gain is not yet significant; it becomes clear when delays are "
           "larger, as in the simulated semester.")
    R.para("**Future work:**", keep=True)
    R.bullets([
        "Collect a full semester of trips, so late arrival and time left mid-trip are tested on real days.",
        "Label more real mail and record more add/dismiss decisions, and feed confirmed labels back through "
        "active learning.",
        "Run the models on the iPhone with Core ML, so PathOS uses them directly.",
        "Test timetable recognition on timetables from more colleges."])

    # === References ========================================================================
    R.h1("References", numbered=False)
    for ref in texts["refs"]:
        num, body = ref.split("\t", 1)
        p = R.para(f"{num} {body}", space_after=4)
        p.paragraph_format.left_indent = Inches(0.45)
        p.paragraph_format.first_line_indent = Inches(-0.45)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # === Appendix ==========================================================================
    R.h1("Appendix A: Running the Project", numbered=False)
    R.para("The code, results and documents are at github.com/Vaibhav-Reddy560/MIni_Project. Personal data "
           "(mail, trips, the PathOS backup, labels) and trained models are not in the repository; the pipeline "
           "rebuilds the models.")
    for line in ["ontime extract — copy PathOS's data off the phone (read-only)",
                 "ontime all — simulate, then train and evaluate all three modules",
                 "ontime label-mail — label real mail for the real-mail test",
                 "ontime plan — the week: schedule, mail and getting there",
                 "ontime demo — the demo at http://127.0.0.1:7860",
                 "dvc repro — the same pipeline through DVC",
                 f"pytest — the {test_count()} automated tests"]:
        cmd, what = line.split(" — ")
        p = R.para(space_after=2)
        r = p.add_run(cmd); r.font.name = "Courier New"; r.font.size = Pt(11)
        p.add_run(f"  {what}")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    R.h1("Appendix B: Mail Kinds and Labelling Rules", numbered=False)
    R.para("The four kinds a mail can be, as the labelling tool shows them:")
    R.chapter, R.tab = "B", 0
    R.table([["Kind", "Meaning"],
             ["Event", "something at a set time you might attend: a class, talk, exam, meeting, fest"],
             ["Task", "something you have to do or submit, usually by a date: an assignment, form, fee, registration"],
             ["Update", "news that matters to you but asks nothing of you: results, a class moved, a notice, an order's or ride's status"],
             ["Ignore", "promotions, newsletters, ads, social-media and app notifications"]],
            [1.0, 5.2], "The four kinds of mail", size=10, text=True)
    if n["mail_labels_by"] == "assistant":
        R.para(f"The {n['mail_real_n']} real test mails were labelled blind: for each, only the date, sender, subject "
               "and PathOS's one-line summary were shown, never a draft label or any model's answer. Mails that "
               "could not be decided were left out. These rules were applied the same way to every mail:")
        R.table([["Mails like", "Kind"],
                 ["A talk, lecture, workshop, conference, meeting or career fair from IEEE or the placement cell, on a set date", "Event"],
                 ["A hackathon held at a named place on set dates", "Event"],
                 ["A job or internship to apply for, or a competition to register or submit for, from the placement cell", "Task"],
                 ["A Google Classroom post that asks you to do or submit something; an online-course assignment; a bill to pay", "Task"],
                 ["Bank debit alerts, ride receipts, security alerts, form receipts, failed build notices, account status", "Update"],
                 ["A Google Classroom post of notes with nothing asked; meeting minutes; a bank strike notice", "Update"],
                 ["Sales and offers, product launches, company newsletters and webinars, sponsored or magazine mail", "Ignore"],
                 ["LinkedIn and other social notifications; opportunity platforms that are not the college's", "Ignore"]],
                [5.0, 1.2], "Rules used to label the real test mail", size=10, text=True)

    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None:
        zoom.set(qn("w:percent"), "100")
    doc.save(out)


if __name__ == "__main__":
    build(*sys.argv[1:6])
