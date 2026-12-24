"""The final project report (Review 2) in the department's Cluster A format, from the saved results.

    python docs/build/final_report.py OUT.docx [PAGES.json]

Starts from docs/templates/Mini_Project_Report_Format_ClusterA.docx: the cover, certificate, declaration,
acknowledgement and abstract are filled in place; the template's empty chapters are replaced by the report;
the contents, figure and table lists are filled. Page numbers come from PAGES.json, which docs/build/pages.py
writes from a PDF of a first build (the build also writes OUT.entries.json, the headings to look for)."""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.text.run import Run

from common import (FIGURES, GUIDE, ROOT, SUBTITLE, TEAM, TITLE, load, mail_errors, mail_label_note, mail_sender_text,
                    mail_senders, mlflow_runs, numbers, p_text, real_timetables, test_count)

HERE = Path(__file__).resolve().parent
TEMPLATE = ROOT / "docs" / "templates" / "Mini_Project_Report_Format_ClusterA.docx"
ASSETS, SCREENS = HERE / "assets", HERE / "assets" / "screens"
DESIGNATION = "Assistant Professor"
FONT = "Times New Roman"
TEXT_WIDTH = 6.27          # A4 with 1-inch side margins
BLACK = RGBColor(0, 0, 0)
C, L, J, RIGHT = WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.RIGHT



def few_lines(lines: dict) -> float:
    """Mean F1 over the tables with few or no printed lines (horizontal rules only, an outer border and
    header rule only, or none), weighted by how many of each there are."""
    groups = [lines[k] for k in ("horizontal", "outer_and_header", "none") if k in lines]
    return sum(g["n"] * g["mean_f1"] for g in groups) / sum(g["n"] for g in groups)


def f3(x):
    return f"{x:.3f}"


def roman(n: int) -> str:
    out = ""
    for value, letters in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + letters, n - value
    return out


def lines_of_code() -> dict:
    src = ROOT / "src" / "ontime"
    count = lambda files: sum(len(f.read_text().splitlines()) for f in files)
    parts = {name: count((src / name).glob("*.py")) for name in ("timetable", "mail", "travel", "plan", "data", "ui")}
    parts["top"] = count(src.glob("*.py"))
    parts["tests"] = count((ROOT / "tests").glob("*.py"))
    parts["total"] = sum(v for k, v in parts.items() if k != "tests")
    return parts


# --- editing the template's own paragraphs -----------------------------------------------------
def set_runs(p, parts):
    """Replace a paragraph's text with parts — "text" or ("text", {"bold": .., "italic": .., "size": ..}) —
    each a copy of the paragraph's first run, so the template's font and size carry over."""
    runs = list(p.runs)
    proto = copy.deepcopy(runs[0]._r) if runs else OxmlElement("w:r")
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)
    for part in parts:
        text, fmt = (part, {}) if isinstance(part, str) else part
        r = copy.deepcopy(proto)
        for child in list(r):
            if child.tag != qn("w:rPr"):
                r.remove(child)
        p._p.append(r)
        run = Run(r, p)
        run.text = text
        for key in ("bold", "italic"):
            if key in fmt:
                setattr(run, key, fmt[key])
        if "size" in fmt:
            run.font.size = Pt(fmt["size"])
    return p


def tcs(tr):
    return tr.findall(qn("w:tc"))


def tc_text(tc) -> str:
    return "".join(t.text or "" for t in tc.iter(qn("w:t"))).strip()


def set_tc(tc, text: str, bold: bool | None = None):
    paras = tc.findall(qn("w:p"))
    for extra in paras[1:]:
        tc.remove(extra)
    p = paras[0]
    for child in list(p):
        if child.tag != qn("w:pPr"):
            p.remove(child)
    r = OxmlElement("w:r")
    if bold:
        rpr = OxmlElement("w:rPr"); rpr.append(OxmlElement("w:b")); r.append(rpr)
    t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    p.append(r)


def regrid(tbl, widths):
    """New column widths for a table, carried into every cell (merged cells get the sum of theirs)."""
    for col, w in zip(tbl.find(qn("w:tblGrid")).findall(qn("w:gridCol")), widths):
        col.set(qn("w:w"), str(w))
    for tr in tbl.findall(qn("w:tr")):
        pos = 0
        for tc in tr.findall(qn("w:tc")):
            tcpr = tc.find(qn("w:tcPr"))
            span = tcpr.find(qn("w:gridSpan"))
            k = int(span.get(qn("w:val"))) if span is not None else 1
            tcpr.find(qn("w:tcW")).set(qn("w:w"), str(sum(widths[pos:pos + k])))
            pos += k


def page_footer(section, fmt: str, start: int | None):
    """A page-number field, right-aligned as on the template's chapter pages, in the given format."""
    footer = section.footer
    footer.is_linked_to_previous = False
    paras = footer.paragraphs
    for extra in paras[1:]:
        extra._p.getparent().remove(extra._p)
    p = paras[0]
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)
    p.alignment = RIGHT
    for kind, text in (("begin", None), ("instr", " PAGE "), ("separate", None), ("text", "1"), ("end", None)):
        r = OxmlElement("w:r")
        if kind == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        elif kind == "text":
            el = OxmlElement("w:t"); el.text = text
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        r.append(el)
        p._p.append(r)
    sect = section._sectPr
    pg = sect.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        anchor = sect.find(qn("w:cols"))
        (anchor.addprevious if anchor is not None else sect.append)(pg)
    for attr in list(pg.attrib):
        del pg.attrib[attr]
    pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))


# --- the report body ---------------------------------------------------------------------------
class Report:
    def __init__(self, doc):
        self.doc = doc
        self.chapter, self.sub, self.subsub, self.fig, self.tab, self.eqn = 0, 0, 0, 0, 0, 0
        self.figures: list[tuple[str, str]] = []
        self.tables: list[tuple[str, str]] = []
        self.toc: dict[str, str] = {}               # contents key -> heading text as printed
        self.order: list[tuple[str, str, str]] = []  # (kind, key, text to find), in document order
        self._styles()

    def _styles(self):
        st = self.doc.styles
        for name, size, align, before, after in (("Heading 1", 16, C, 0, 18), ("Heading 2", 14, L, 14, 6),
                                                 ("Heading 3", 12, L, 10, 4)):
            s = st[name]
            s.font.size, s.font.bold, s.font.name, s.font.color.rgb = Pt(size), True, FONT, BLACK
            pf = s.paragraph_format
            pf.alignment, pf.space_before, pf.space_after = align, Pt(before), Pt(after)
            pf.keep_with_next, pf.line_spacing = True, 1.15
        body = st.add_style("Report Body", WD_STYLE_TYPE.PARAGRAPH)
        body.base_style = st["Normal"]
        body.font.name, body.font.size = FONT, Pt(12)
        pf = body.paragraph_format
        pf.alignment, pf.line_spacing, pf.space_after, pf.space_before = J, 1.5, Pt(6), Pt(0)
        bullet = st.add_style("Report Bullet", WD_STYLE_TYPE.PARAGRAPH)
        bullet.base_style = body
        pf = bullet.paragraph_format
        pf.left_indent, pf.first_line_indent, pf.space_after = Inches(0.35), Inches(-0.25), Pt(3)
        pf.tab_stops.add_tab_stop(Inches(0.35))
        cap = st.add_style("Caption", WD_STYLE_TYPE.PARAGRAPH)
        cap.base_style = st["Normal"]
        cap.font.name, cap.font.size = FONT, Pt(11)
        pf = cap.paragraph_format
        pf.alignment, pf.space_before, pf.space_after, pf.line_spacing = C, Pt(4), Pt(10), 1.0
        code = st.add_style("Report Code", WD_STYLE_TYPE.PARAGRAPH)
        code.base_style = st["Normal"]
        code.font.name, code.font.size = "Courier New", Pt(8.5)
        pf = code.paragraph_format
        pf.alignment, pf.line_spacing, pf.space_after, pf.space_before = L, 1.0, Pt(0), Pt(0)
        pf.left_indent = Inches(0.15)
        cell = st.add_style("Report Cell", WD_STYLE_TYPE.PARAGRAPH)
        cell.base_style = st["Normal"]
        cell.font.name = FONT
        pf = cell.paragraph_format
        pf.line_spacing, pf.space_after, pf.space_before = 1.0, Pt(2), Pt(1)

    # text
    def para(self, text="", align=None, keep=False, style="Report Body"):
        p = self.doc.add_paragraph(style=style)
        self._runs(p, text)
        if align is not None:
            p.alignment = align
        if keep:
            p.paragraph_format.keep_with_next = True
        return p

    @staticmethod
    def _runs(p, text, size=None):
        """**bold**, _{subscript} and ^{superscript} inside text."""
        for i, part in enumerate(text.split("**")):
            for piece in re.split(r"([_^]\{[^}]*\})", part):
                if not piece:
                    continue
                if re.fullmatch(r"[_^]\{[^}]*\}", piece):
                    r = p.add_run(piece[2:-1])
                    r.font.subscript, r.font.superscript = piece[0] == "_", piece[0] == "^"
                else:
                    r = p.add_run(piece)
                r.bold = True if i % 2 == 1 else None
                if size:
                    r.font.size = Pt(size)

    def bullets(self, items, numbered=False):
        for i, item in enumerate(items, 1):
            self.para((f"{i}.\t" if numbered else "•\t") + item, style="Report Bullet")

    def eq(self, text):
        """A displayed equation, numbered by chapter at the right margin."""
        self.eqn += 1
        p = self.doc.add_paragraph(style="Report Body")
        p.alignment = L
        p.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_WIDTH / 2), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_WIDTH), WD_TAB_ALIGNMENT.RIGHT)
        self._runs(p, "\t" + text + f"\t({self.chapter}.{self.eqn})")
        return f"({self.chapter}.{self.eqn})"

    def code(self, label, lines):
        self.para(f"**{label}**", keep=True, align=L)
        for k, line in enumerate(lines):
            p = self.doc.add_paragraph(style="Report Code")
            run = p.add_run(line if line else " ")
            ppr = p._p.get_or_add_pPr()
            shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F2F2")
            ppr.append(shd)
            if k < len(lines) - 1:
                p.paragraph_format.keep_with_next = True
        self.doc.add_paragraph(style="Report Body").paragraph_format.space_after = Pt(0)

    # headings
    def h1(self, title, numbered=True, key=None, first=False):
        p = self.doc.add_paragraph(style="Heading 1")
        if numbered:
            self.chapter += 1
            self.sub = self.fig = self.tab = self.eqn = 0
            p.add_run(f"CHAPTER {self.chapter}")
            p.add_run().add_break(WD_BREAK.LINE)
            p.add_run(title.upper())
            self.toc[str(self.chapter)] = title
            self.order.append(("toc", str(self.chapter), f"CHAPTER {self.chapter}"))
        else:
            p.add_run(title.upper())
            self.toc[key or title] = title
            self.order.append(("toc", key or title, title.upper()))
        if not first:
            p.paragraph_format.page_break_before = True

    def h2(self, title, numbered=True):
        if numbered:
            self.sub += 1
            self.subsub = 0
            label = f"{self.chapter}.{self.sub}  {title}"
            self.toc[f"{self.chapter}.{self.sub}"] = title
            self.order.append(("toc", f"{self.chapter}.{self.sub}", f"{self.chapter}.{self.sub} {title}"))
        else:
            label = title
        self.doc.add_paragraph(label, style="Heading 2")

    def h3(self, title):
        self.subsub += 1
        self.doc.add_paragraph(f"{self.chapter}.{self.sub}.{self.subsub}  {title}", style="Heading 3")

    # figures and tables
    def figure(self, path, caption, width=6.0):
        self.fig += 1
        number = f"{self.chapter}.{self.fig}"
        p = self.doc.add_paragraph(style="Report Body")
        p.alignment = C
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Inches(min(width, TEXT_WIDTH)))
        cap = self.doc.add_paragraph(style="Caption")
        cap.add_run(f"Figure {number}: ").bold = True
        cap.add_run(caption)
        self.figures.append((number, caption))
        self.order.append(("fig", number, f"Figure {number}:"))
        return f"Figure {number}"

    def table(self, rows, widths, caption, ours=None, size=10, text=False):
        """A captioned table; text=True left-aligns every column (wordy tables)."""
        if sum(widths) > TEXT_WIDTH - 0.05:
            widths = [w * (TEXT_WIDTH - 0.05) / sum(widths) for w in widths]
        self.tab += 1
        number = f"{self.chapter}.{self.tab}"
        cap = self.doc.add_paragraph(style="Caption")
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before, cap.paragraph_format.space_after = Pt(8), Pt(4)
        cap.add_run(f"Table {number}: ").bold = True
        cap.add_run(caption)
        self.tables.append((number, caption))
        self.order.append(("tab", number, f"Table {number}:"))
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for i, row in enumerate(rows):
            trpr = t.rows[i]._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trpr.append(OxmlElement("w:tblHeader"))
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                p = cell.paragraphs[0]
                p.style = self.doc.styles["Report Cell"]
                p.alignment = L if (j == 0 or text) else C
                if i < len(rows) - 1:
                    p.paragraph_format.keep_with_next = True
                self._runs(p, str(value), size=size)
                if i == 0 or (ours is not None and i == ours):
                    for r in p.runs:
                        r.bold = True
                if i == 0:
                    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "D9E2F3")
                    cell._tc.get_or_add_tcPr().append(shd)
        gap = self.doc.add_paragraph(style="Report Body")
        gap.paragraph_format.space_after = Pt(4)
        return f"Table {number}"


# --- build -------------------------------------------------------------------------------------
def build(out, pages_path=None):
    texts = json.loads((HERE / "texts.json").read_text())
    pages = json.loads(Path(pages_path).read_text()) if pages_path and Path(pages_path).exists() else {}
    n = numbers()
    tt, ab, lines = load("timetable"), load("timetable_ablation"), load("timetable_lines")
    real_timetables(tt)
    m = load("mail")
    j, js = load("travel_journey"), load("travel_journey_simulated")
    fares, late, mid, nyc = load("travel_fares"), load("travel_late"), load("travel_midtrip"), load("travel_nyc")
    loc = lines_of_code()
    tests = test_count()
    names_usn = [f"{a} (USN: {b})" for a, b in TEAM]
    names_sentence = ", ".join(names_usn[:-1]) + f" and {names_usn[-1]}"

    doc = Document(str(TEMPLATE))
    els = list(doc.element.body.iterchildren())

    def P(i, expect=None):
        p = Paragraph(els[i], doc._body)
        if expect is not None:
            assert p.text.strip().startswith(expect), (i, p.text)
        return p

    # Cover --------------------------------------------------------------------------------------
    set_runs(P(6, "Project Title"), [(TITLE, {"bold": True, "size": 18})])
    sub = P(7)
    sub.add_run(SUBTITLE).italic = True
    sub.runs[0].font.size = Pt(14)
    for i, (name, usn) in zip((18, 19, 20), TEAM):
        set_runs(P(i, "Name"), [(name, {"bold": True}), (f" - (USN: {usn})", {"bold": False})])
    set_runs(P(22, "Semester & Section"), ["Semester & Section: 5th Semester, Section E"])
    set_runs(P(26, "Guide Name"), [(GUIDE, {"bold": True})])
    set_runs(P(27, "Designation"), [DESIGNATION])

    # Certificate --------------------------------------------------------------------------------
    names_bold = ", ".join(f"{a} bearing USN: {b}" for a, b in TEAM[:-1]) + f" and {TEAM[-1][0]} bearing USN: {TEAM[-1][1]}"
    set_runs(P(46, "This is to certify"), [
        ("This is to certify that ", {"bold": False}), (names_bold, {"bold": True}),
        (" have satisfactorily presented the Course – ", {"bold": False}),
        ("Mini Project Work (Course Code: 24AM5PWMPW)", {"bold": True}), (" with the title ", {"bold": False}),
        (f"“{TITLE}”", {"bold": True}),
        (" in partial fulfillment of academic curriculum requirements of the 5th semester UG Program – B. E. in "
         "Artificial Intelligence and Machine Learning during A.Y 2026-2027. It is also stated that the base work & "
         "materials considered for completion of the said course is used only for academic purpose and not used in "
         "its original form anywhere for award of any degree.", {"bold": False})])
    for i, left, right, bold in ((51, "Signature of the Supervisor", "Signature of the Head", True),
                                 (52, GUIDE, "Dr. M Dakshayini", True),
                                 (53, DESIGNATION, "Prof. & HOD.", False)):
        p = P(i)
        set_runs(p, [(left, {"bold": bold}), ("\t", {"bold": bold}), (right, {"bold": bold})])
        p.paragraph_format.tab_stops.clear_all()
        p.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_WIDTH), WD_TAB_ALIGNMENT.RIGHT)

    # Declaration --------------------------------------------------------------------------------
    for i in (66, 67):
        P(i).style = doc.styles["Normal"]
    set_runs(P(66, "We,"), [(
        f"We, {names_sentence}, hereby declare that the project titled “{TITLE}” is an original work carried out "
        f"by us under the guidance of {GUIDE}, {DESIGNATION}, Department of Machine Learning, B.M.S. College of "
        "Engineering, Bengaluru. The work presented in this report has not been submitted elsewhere for any other "
        "degree, diploma, or certification.", {"bold": False})])
    set_runs(P(67, "We declare"), [(P(67).text, {"bold": False})])
    for i, (name, usn) in zip((72, 73, 74), TEAM):
        set_runs(P(i, "Name"), [(name, {"bold": True}), (f" - (USN: {usn})", {"bold": False})])

    # Acknowledgement ----------------------------------------------------------------------------
    set_runs(P(82, "We would like"), [
        "We would like to express our deepest gratitude and sincere thanks to our guide, ", (GUIDE, {"bold": True}),
        f", {DESIGNATION}, Department of Machine Learning, BMSCE, Bengaluru, for the keen interest and encouragement "
        "in guiding us and bringing the work to reality."])
    set_runs(P(84, "We are grateful"), [
        "We are grateful to ", ("Dr. M Dakshayini", {"bold": True}),
        ", Professor and HOD, for the valuable suggestions and advice throughout our work period."])
    set_runs(P(88, "We would like to thank all"), [
        "We would like to thank all the Staff, Department of Machine Learning, for their support and encouragement "
        "during the course of this project, and the mini project coordinators, ", ("Prof. Shridevi A Desai", {"bold": True}),
        " and ", ("Prof. Spoorti Admani", {"bold": True}), ", for organising the reviews."])
    for i, (name, usn) in zip((100, 101, 102), TEAM):
        set_runs(P(i, "Name"), [(name, {"bold": True}), (f" - (USN: {usn})", {"bold": False})])

    # Abstract -------------------------------------------------------------------------------------
    R = Report(doc)
    sc = n.get("sim_cmp", {})
    abstract = [
        "A student's week depends on three sources of information that are handled by hand today: the printed "
        "college timetable, a busy inbox spread over a college and a personal mailbox, and a commute across "
        "Bengaluru that changes with the hour and the rain. This project builds three machine-learning modules on "
        "data from the student's own phone app (PathOS, used read-only) and joins them into one weekly planner.",
        f"**Timetable recognition** fine-tunes the Table Transformer (DETR) detector and structure model on synthetic "
        f"photographed timetables and reads each cell with OCR. On {n['tt_heldout_n']} timetable styles never seen in "
        f"training it reads sessions with an F1 score of {f3(n['tt_heldout_f1'])}, against {f3(n['tt_heldout_pathos_f1'])} "
        f"for the reader in PathOS, and it reads both real timetables fully. **E-mail understanding** fine-tunes "
        f"DistilBERT to classify mail as an event, task, update or noise and to tag dates, times, places and courses; "
        f"it classifies {n['mail_real_acc']:.0%} of {n['mail_real_n']} real mails correctly (macro-F1 "
        f"{n['mail_real_f1']:.2f}) against {n['mail_real_rules_acc']:.0%} for keyword rules, and extracts details "
        f"with a span F1 of {n['mail_span_f1']:.2f}. **Travel-time prediction** learns a LightGBM correction to a "
        f"route planner from the student's {n['tr_trips']} logged trips with weather and calendar features, and a "
        f"conformal 90th-percentile bound for a safe time to leave. On {n['tr_tested']} later trips its mean error is "
        f"{n['tr_lightgbm']:.1f} minutes against {n['tr_planner']:.1f} for the planner, a gain that is not yet "
        f"statistically significant, while the bound covers {n['tr_p90']:.0f}% of trips"
        + (f"; on a simulated semester with larger delays it is {-sc['planner']['mean_diff_min']:.1f} minutes a "
           f"trip better than the planner ({p_text(sc['planner']['wilcoxon_p'])})." if sc else "."),
        "Every model is tested on data it never trained on, against the method the student's app uses today. All "
        "models run on a Mac, and mail is only read, so no personal data leaves the machine.",
        "**Keywords:** table structure recognition, Table Transformer, DistilBERT, e-mail classification, "
        "named-entity tagging, travel-time prediction, LightGBM, conformal prediction, walk-forward evaluation."]
    anchor = P(112)._p
    for text in abstract:
        p = R.para(text)
        anchor.addnext(p._p)
        anchor = p._p

    # Remove the template's spacer paragraphs, the stray appendix notes and its empty chapters; start each
    # front-matter page with a page break instead of blank lines.
    spacer = [50, 55, 56, 57, *range(75, 78), *range(91, 97), *range(103, 110), 111, 112, *range(113, 133), *range(135, 160), 162,
              *range(164, 202), 204, *range(206, 244), *range(245, len(els) - 1)]
    for i in (110, 133, 160, 202, 244):
        P(i).paragraph_format.page_break_before = True
    P(110).paragraph_format.space_after = Pt(12)
    P(133)._p.addnext(OxmlElement("w:p"))
    abbr = P(244, "List of Abbreviations")
    for i in spacer:
        el = els[i]
        if el.tag == qn("w:p") and el.find(".//" + qn("w:sectPr")) is not None:
            raise AssertionError(f"paragraph {i} carries a section break")
        el.getparent().remove(el)

    # The contents, figure and table lists are tables positioned on the page; make them ordinary tables.
    toc_t, lof_t, lot_t = doc.tables[0], doc.tables[1], doc.tables[2]
    regrid(toc_t._tbl, [1250, 562, 5708, 1694])
    for t in (toc_t, lof_t, lot_t):
        tblpr = t._tbl.tblPr
        for el in tblpr.findall(qn("w:tblpPr")):
            tblpr.remove(el)

    # List of abbreviations, then the section break that ends the front matter.
    abbreviations = [
        ("AUC", "Area Under the ROC Curve"), ("BERT", "Bidirectional Encoder Representations from Transformers"),
        ("BIO", "Begin–Inside–Outside tagging scheme"), ("CIE", "Continuous Internal Evaluation"),
        ("CLI", "Command-Line Interface"), ("DETR", "DEtection TRansformer"), ("DVC", "Data Version Control"),
        ("ETA", "Estimated Time of Arrival"), ("F1", "Harmonic mean of precision and recall"),
        ("GPU", "Graphics Processing Unit"), ("HLD / LLD", "High Level Design / Low Level Design"),
        ("IMAP", "Internet Message Access Protocol"), ("LLM", "Large Language Model"),
        ("MAE", "Mean Absolute Error"), ("ML", "Machine Learning"), ("MPS", "Metal Performance Shaders (Apple GPU backend for PyTorch)"),
        ("NYC", "New York City"), ("OCR", "Optical Character Recognition"), ("P90", "90th percentile"),
        ("PO", "Program Outcome"), ("RMSE", "Root Mean Square Error"), ("SHAP", "SHapley Additive exPlanations"),
        ("TF-IDF", "Term Frequency – Inverse Document Frequency"), ("UI", "User Interface")]
    sect_pr = abbr._p.pPr.find(qn("w:sectPr"))
    abbr._p.pPr.remove(sect_pr)
    tpos = len(doc.element.body)
    R.chapter = 0
    t = doc.add_table(rows=len(abbreviations) + 1, cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, (a, b) in enumerate([("Abbreviation", "Full form")] + abbreviations):
        for col, (value, w) in enumerate(((a, 1.5), (b, 4.5))):
            cell = t.cell(k, col)
            cell.width = Inches(w)
            p = cell.paragraphs[0]
            p.style = doc.styles["Report Cell"]
            r = p.add_run(value)
            r.bold = k == 0
    gap = OxmlElement("w:p")
    abbr._p.addnext(gap)
    gap.addnext(t._tbl)
    end = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr"); ppr.append(sect_pr); end.append(ppr)
    t._tbl.addnext(end)

    # Page numbers: roman from the certificate (i), arabic from Chapter 1.
    sections = doc.sections
    page_footer(sections[1], "lowerRoman", 1)
    page_footer(sections[2], "lowerRoman", None)
    page_footer(sections[3], "decimal", 1)
    title_pg = sections[2]._sectPr.find(qn("w:titlePg"))
    if title_pg is not None:
        sections[2]._sectPr.remove(title_pg)

    # =========================================================================================
    # Chapter 1 — Introduction
    R.h1("Introduction", first=True)
    R.h2("Background of the Study")
    R.para(" ".join(texts["intro"]))
    R.para("The three modules are: (1) **timetable recognition**, which turns a photograph of a college timetable into "
           "a weekly schedule; (2) **e-mail understanding**, which finds the events, deadlines and class changes in the "
           "student's mail; and (3) **travel-time prediction**, which says when to leave and how to travel. A weekly "
           "planner joins them: the schedule, minus classes cancelled by mail, plus events and tasks found in mail, "
           "each with a time to leave, a route and a fare.")
    R.para("PathOS, the student's iPhone app, already records the inputs: a schedule read from a timetable photo, "
           f"the mail it has fetched ({m['real']['mails']:,} mails over three months across two mailboxes), and every "
           "trip the phone sees. Its methods, however, are hand-written: a document reader with repair rules for "
           "timetables, keyword rules for mail, and the median ratio of past trips for travel time.")
    R.h2("Problem Statement")
    R.para(texts["problem"][0])
    R.para("This breaks into three learning problems:", keep=True)
    R.bullets(["**Table structure recognition** on photographed timetables: find the table, its rows, columns and "
               "merged cells, read the text, and turn it into sessions (day, start, end, subject, room).",
               "**Text classification and information extraction** on e-mail: decide what kind of mail it is and "
               "whether the student will act on it, and find its date, time, place and course.",
               "**Regression with calibrated uncertainty** for travel: predict how long a door-to-door trip will take "
               "at a given hour and weather, and an upper bound that holds about nine times in ten."])
    R.h2("Objectives of the Project")
    R.bullets(texts["objectives"], numbered=True)
    R.para("**Scope.**", keep=True)
    R.bullets(texts["scope"])
    R.h2("Significance / Motivation")
    R.para("Each hand-written method fails in a way that costs the student time: retyping a misread timetable, "
           "missing a deadline buried among newsletters, or leaving too late on a rainy morning. This project asks "
           "whether learned models, trained mostly on synthetic data and checked on the student's real data, do "
           "better than those rules.")
    R.bullets(["**Less manual work:** a timetable photo becomes a schedule in under a second a page, with doubtful "
               "cells flagged rather than silently wrong.",
               "**Fewer missed items:** events and deadlines are pulled out of a mixed inbox and placed on the week, "
               "next to the classes they clash with.",
               "**Arriving on time:** the time to leave comes from an upper bound learned from the student's own trips, "
               "not from a city-average plan.",
               "**Private by design:** every model runs on the student's own Mac; mail is read, never sent or changed.",
               "**Honest measurement:** each model is compared with the method the app uses today, on data it never "
               "trained on."])
    R.h2("Methodology Overview")
    R.para("The work followed the same four steps for every module:", keep=True)
    R.bullets(["**Data.** Generate synthetic training data with exact labels (drawn timetables, a synthetic inbox, a "
               "simulated semester of trips), and copy the student's real data out of PathOS read-only for testing.",
               "**Model.** Fine-tune a pretrained model where one exists (Table Transformer, DistilBERT) and use "
               "gradient boosting for the small tabular travel data.",
               "**Evaluation.** Compare against the existing method and standard baselines on held-out data, then on "
               "real data; look at the failures and fix the biggest ones.",
               "**Integration.** Join the three modules in a weekly planner, a command-line tool and a local demo."],
              numbered=True)
    R.table([["Data", "Size", "Used for"],
             ["Synthetic timetables (drawn)", "2,500 + 3,000 pages; 150 unseen styles for testing", "training and testing module 1"],
             ["Real timetables", "2 (the student's own; another college's phone photo)", "testing module 1"],
             ["Synthetic inbox", f"{n['mail_train']:,} training and {n['mail_test']:,} test mails; 64 hand-written validation mails", "training and testing module 2"],
             ["Real mail (PathOS)", f"{m['real']['mails']:,} mails; {n['mail_real_n']} labelled; {n['mail_decided']} add/dismiss decisions", "testing module 2"],
             ["Real trips (PathOS)", f"{n['tr_trips']} trips, {n['fare_receipts']} ride receipts", "training and testing module 3"],
             ["Weather (Open-Meteo)", "hourly rain and temperature, Bengaluru", "features for module 3"],
             ["Simulated semester", f"{n.get('sim_trips', '—')} trips, 70 college days", "stress-testing module 3"],
             ["NYC taxi, January 2025", f"{nyc['train_trips']:,} training and {nyc['test_trips']:,} test trips", "checking module 3 at scale"]],
            [1.7, 2.9, 1.6], "Data used in the project", text=True)
    R.para("Four rules keep the evaluation honest:", keep=True)
    R.bullets(["**Baselines are the methods in use today:** PathOS's timetable reader, its keyword rules and on-device "
               "mail model, and its travel-time rule; plus standard models (TF-IDF with logistic regression, ridge "
               "regression, random forest) and a local large language model (LLM).",
               "**Synthetic test data comes from held-out generators:** fonts, layouts and mail templates used for "
               "testing never appear in training.",
               "**Real data is used only for testing.** Real mail labels never enter training; real trips are tested "
               "walk-forward, training on earlier weeks and testing on the next.",
               "**Model choices are made on validation data only,** such as the ensemble weight for mail and the "
               "feature set for travel, which is chosen inside the training weeks."])
    R.h2("Organization of the Report")
    R.para("Chapter 2 surveys existing systems and research and identifies the gap. Chapter 3 presents the high "
           "and low level design. Chapter 4 lists the hardware and software used. Chapter 5 describes the "
           "implementation of each module, key code, screenshots, testing and a discussion of the results. Chapter 6 "
           "covers project management: schedule, roles, challenges and ethics. The report ends with the conclusion "
           "and future work, the program outcomes attained, and the references.")

    # =========================================================================================
    # Chapter 2 — Literature survey
    R.h1("Literature Survey")
    R.h2("Introduction to Existing Systems / Studies")
    R.para("**The existing system** is the student's phone app, PathOS. It reads a timetable photo with Apple's "
           "Vision document reader and hand-written repair rules; it files mail with keyword rules, helped by an "
           "on-device language model that proposes a kind for each mail; and it predicts travel time as the route "
           "planner's estimate multiplied by the median ratio of the student's past trips on the same route. These "
           "methods work on easy cases but have no way to learn from mistakes.")
    R.para("**Research** has strong methods for each part, but built for other settings: table recognition models "
           "trained on clean documents, language models fine-tuned on large labelled corpora, and travel-time "
           "models trained on city-scale taxi fleets. The papers below were chosen because each is either the state "
           "of the art for one module or the method this project adapts.")
    R.h2("Related Research Work")
    papers = texts["papers"]
    ref_of = {0: 2, 1: 3, 2: 1, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8}

    def paper(k):
        p = papers[k]
        who = p["cite"].split(",")[0].split(" and ")[0].replace(" et al.", "").strip().split()[-1]
        R.para(f"**{who} et al. [{ref_of[k]}].** {p['summary']} **Limitations:** {p['limitations']} "
               f"**In this project:** {p['solution']}")

    R.h3("Table detection and structure recognition")
    paper(0); paper(3)
    R.para("**Carion et al. [11]** introduced DETR, which treats detection as predicting a set of boxes matched "
           "one-to-one to the true boxes; the Table Transformer is DETR trained for tables.")
    R.h3("Language models for e-mail")
    paper(5); paper(4); paper(7)
    R.para("**Settles [14]** surveys active learning: letting the model pick the examples to label next, which is "
           "how this project ranks real mail for labelling.")
    R.h3("Travel-time estimation")
    paper(1); paper(6)
    R.para("**Wang et al. [10]** show that a simple baseline, the median time of neighbouring trips between the same "
           "zones at the same hour, is hard to beat on large taxi data; it is the baseline for the New York taxi check. "
           "**Ke et al. [9]** introduce LightGBM, a gradient-boosted decision tree that trains quickly and suits small "
           "tabular data such as one student's trips.")
    R.h3("Prediction intervals")
    paper(2)
    R.para("**Lei et al. [12]** give split conformal prediction, which turns any regression model into intervals "
           "with guaranteed coverage, and **Papadopoulos et al. [13]** scale each interval by how hard the case is. "
           "Both are used in the travel bound. **Lundberg and Lee [15]** introduce SHAP values, used to explain the "
           "travel model.")
    R.h2("Gap Analysis")
    rows = [["Module", "State of the art", "Existing app (PathOS)", "Gap", "This project"]]
    for w in texts["week3"]:
        rows.append([w["module"], w["state_of_art"], w["existing"], w["gap"], w["ours"]])
    tab = R.table(rows, [1.0, 1.25, 1.25, 1.45, 1.3], "State of the art, the existing app and the gap, by module", size=9.5, text=True)
    R.para(f"{tab} summarises the gap. No existing method combines the three tasks for one student, learns from "
           "that student's own data, and measures itself against the app the student already uses. The common gap "
           "is data: there are no public labelled photographed timetables, no labelled student inboxes and no "
           "public door-to-door trips for Bengaluru, so this project generates labelled synthetic data for training "
           "and keeps the scarce real data for testing.")

    # =========================================================================================
    # Chapter 3 — System architecture
    R.h1("System Architecture")
    R.h2("High Level Design")
    fig = R.figure(ASSETS / "hld.png", "High level design: inputs, the three modules and the weekly planner", 6.0)
    R.para(f"{fig} shows the system. Four inputs feed three modules: a timetable photo, the two mailboxes, the "
           "PathOS backup, and context data such as weather and fares. Timetable recognition produces the weekly "
           "schedule; e-mail understanding produces events, tasks and class changes, matched to the schedule's "
           "courses; travel-time prediction gives a time range, a fare and the risk of being late. The weekly "
           "planner combines them into one view of the week, shown in a local demo and printed by a command-line "
           "tool (CLI).")
    R.h3("Functional requirements")
    R.table([["ID", "Requirement"]] + [[fr.split("  ", 1)[0], fr.split("  ", 1)[1]] for fr in texts["fr"]],
            [0.6, 5.6], "Functional requirements", text=True)
    R.h3("Non-functional requirements")
    R.table([["Quality", "Requirement"]] + [[x.split(":", 1)[0], x.split(":", 1)[1].strip()] for x in texts["nfr"]],
            [1.3, 4.9], "Non-functional requirements", text=True)
    R.h2("Low Level Design")
    fig = R.figure(ASSETS / "lld.png", "Low level design: the pipeline of each module", 6.0)
    R.para(f"{fig} shows each module as a pipeline:", keep=True)
    R.bullets([
        "**Timetable:** deskew and square up the photo (OpenCV) → find the table (fine-tuned DETR) → find the grid "
        "from the printed ruling lines, else with the Table Transformer → read each cell (Apple Vision OCR), "
        "re-reading doubtful cells → parse days, times, merged cells and electives into sessions.",
        "**E-mail:** fetch over IMAP (read-only) → clean quotes, footers and links → classify the kind with "
        "DistilBERT → tag date, time, place and course with a second DistilBERT → resolve dates and match courses "
        "to the timetable → merge duplicates into events, tasks and class changes.",
        "**Travel:** trips and receipts from the backup → clean double-logged rides and misread walks → build "
        "features (hour, weekday, rain, distance, mode, route history) → LightGBM on log(actual / planned) → "
        "conformal upper bound scaled by mode and rain → route and fare.",
        "**Planner:** for each day, timetable sessions minus cancelled classes, plus events and tasks from mail; for "
        "the first class and every event with a place, a door-to-door plan with a time to leave."])
    R.table([["Structure", "Module", "Holds", "Why this shape"],
             ["Cell", "Timetable", "row and column span (r0, r1, c0, c1), box, OCR words, re-read text and its confidence",
              "a merged lab cell is one Cell spanning several periods, so it is parsed once"],
             ["Grid", "Timetable", "row and column boundaries, number of header rows, list of Cells; at(r, c) finds the cell covering a slot",
              "the parser walks slots by day and time without caring how the grid was found"],
             ["Session", "Timetable → planner", "day, start, end, subject, room, elective group, flag", "one row per class; the planner's input"],
             ["Mail frame", "E-mail", "sender, subject, cleaned text, kind, act, spans [(start, end, type)], fields",
              "a pandas DataFrame: the same table flows through cleaning, both models and evaluation"],
             ["Trip frame", "Travel", "planned and actual minutes, mode, distance, hour, weekday, rain, route history",
              "one row per stretch of travel; LightGBM trains on it directly"],
             ["JourneyModel", "Travel", "feature list, P50 and P90 LightGBM models, conformal margin per mode × rain group",
              "everything needed to turn a planned trip into a range and a leave-by time"],
             ["Option / Leg", "Travel → planner", "a way to travel as legs (walk, auto, metro…), each with minutes, distance and fare",
              "door-to-door trips mix modes; each leg is priced and timed on its own"],
             ["Week", "Planner", "start date, days, rows of the plan, sessions, mails, data sources", "what the demo and the CLI print"]],
            [1.0, 1.0, 2.4, 1.9], "Main data structures", size=9.5, text=True)

    # =========================================================================================
    # Chapter 4 — Modern tools usage
    R.h1("Modern Tools Usage")
    R.para("The project uses current open-source machine-learning tools end to end: pretrained transformer models "
           "from Hugging Face, PyTorch on the Mac's GPU, gradient boosting, and MLOps tools that make every result "
           "repeatable from one command.")
    R.h2("Hardware Requirements")
    R.table([["Component", "Used in this project", "Minimum to run"],
             ["Computer", "Apple iMac, Apple M6 chip, 24 GB unified memory, macOS 27", "any Mac or PC with 16 GB memory"],
             ["GPU", "the M6's integrated GPU through PyTorch's MPS backend; used to fine-tune the Table Transformer and DistilBERT",
              "optional: inference runs on the CPU, more slowly"],
             ["College GPU", "not used; all training ran on the Mac above", "—"],
             ["Phone", "iPhone with the PathOS app: source of trips, receipts, schedule and mail (read-only)", "only to refresh the real data"],
             ["Storage", "about 1 GB of trained models; data and results a few hundred MB", "2 GB free"]],
            [1.1, 3.2, 1.9], "Hardware used and needed", text=True)
    R.h2("Software Requirements")
    R.table([["Tool", "Version", "Used for"],
             ["Python, uv", "3.12.13", "language; uv manages the environment and dependencies"],
             ["PyTorch", "2.15.0", "fine-tuning the Table Transformer and DistilBERT on the Apple GPU (MPS)"],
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
             ["Matplotlib", "3.11.2", "figures in this report"]],
            [1.9, 1.1, 3.2], "Software used, with versions", size=9.5, text=True)
    R.para("**Own work and reuse.** All of the project's code was written for this project: "
           f"{loc['total']:,} lines of Python in the package, plus {loc['tests']:,} lines of tests. No code was copied "
           "from other repositories. What is reused is open-source libraries, installed as dependencies, and "
           "pretrained model weights: the Table Transformer (MIT licence), DistilBERT (Apache 2.0) and Qwen2.5-1.5B "
           "(Apache 2.0, used only as a baseline). Measured in lines of project code, the contribution is 100% the "
           "team's; the libraries and weights are cited where they are used.")
    R.table([["Part", "Lines", "What it contains"],
             ["Timetable recognition", f"{loc['timetable']:,}", "synthetic timetables, Table Transformer training, ruling-line grid, OCR, parser, evaluation"],
             ["E-mail understanding", f"{loc['mail']:,}", "synthetic inbox, mailbox reader, classifier, tagger, baselines, local LLM, active learning, labelling tool"],
             ["Travel-time prediction", f"{loc['travel']:,}", "trips from PathOS, features, planner, LightGBM, conformal bound, fares, late arrival, NYC check"],
             ["Weekly planner", f"{loc['plan']:,}", "the week: sessions, mail, clashes, leave-by times"],
             ["PathOS data and UI", f"{loc['data'] + loc['ui']:,}", "reading the PathOS backup read-only; demo components"],
             ["CLI, demo, config, reports", f"{loc['top']:,}", "the ontime command, the Gradio demo, settings, results summary"],
             ["Total (package)", f"{loc['total']:,}", f"plus {loc['tests']:,} lines of tests"]],
            [1.8, 0.7, 3.7], "Lines of project code by part", ours=7, size=9.5, text=True)

    # =========================================================================================
    # Chapter 5 — Implementation & testing
    R.h1("Implementation & Testing")
    R.h2("Working Module Details")
    R.h3("Module 1: Timetable recognition")
    R.para("**Algorithm.**", keep=True)
    R.bullets(["Load the photo; find the page outline and square it up (perspective warp), then deskew.",
               "Find the table with the fine-tuned DETR detector; crop it. If a second (faculty) table is on the page, "
               "keep the one with day names.",
               "If the table is fully ruled, read the grid from the printed lines (OpenCV morphology finds long "
               "horizontal and vertical strokes); otherwise ask the fine-tuned structure model for rows, columns, "
               "header and spanning cells.",
               "Build the Grid of Cells; read every cell with Apple Vision OCR. Re-read low-confidence cells alone, "
               "enlarged; flag them if still doubtful.",
               "Parse: find the day and time headers, spread merged cells over the periods they cover, split "
               "electives (\"IOT / KDD\"), separate subject from room, and emit Sessions."], numbered=True)
    R.para("**Training data.** A generator draws timetables the way colleges print them: days as rows or columns, "
           "time slots of varying length, labs merged across periods, electives sharing a slot, breaks, rooms and "
           "faculty names, in a range of fonts and ruling styles (fully ruled, horizontal lines only, outer border "
           "only, none). Pages are then distorted like phone photos (tilt, perspective, blur, shadow, JPEG noise), "
           "sometimes with a second faculty table. Each page comes with its exact answer key. Fonts, layouts and "
           "styles used for the 150 test pages are held out of training.")
    R.para(f"**Training.** Both Table Transformer models [2] are fine-tuned with AdamW (learning rate 5×10^{{-5}}, "
           f"backbone 10^{{-5}}, batch 4). The structure model trained for 6 epochs on 2,500 pages, then "
           f"{tt['round_2']['structure']}; the detector was {tt['round_2']['detector']}.")
    R.para("**Mathematical model.** DETR [11] predicts a fixed set of N boxes with classes. Each true box b_{i} is "
           "matched to one predicted box by the Hungarian algorithm, and the loss over matched pairs is", keep=True)
    R.eq("L = Σ_{i} [ −log p(c_{i}) + λ_{1}·‖b_{i} − b′_{i}‖_{1} + λ_{2}·(1 − GIoU(b_{i}, b′_{i})) ]")
    R.para("where p(c_{i}) is the predicted probability of the true class (row, column, header, spanning cell), "
           "b′_{i} the matched prediction and GIoU the generalised intersection over union. Unmatched predictions "
           "are trained towards \"no object\".")
    R.h3("Module 2: E-mail understanding")
    R.table([["Kind", "Meaning"],
             ["Event", "something at a set time you might attend: a class, talk, exam, meeting, fest"],
             ["Task", "something you have to do or submit, usually by a date: an assignment, form, fee, registration"],
             ["Update", "news that matters to you but asks nothing of you: results, a class moved, a notice, an order's or ride's status"],
             ["Ignore", "promotions, newsletters, ads, social-media and app notifications"]],
            [1.0, 5.2], "The four kinds of mail", size=10, text=True)
    R.para("**Algorithm.**", keep=True)
    R.bullets(["Fetch mail read-only over IMAP from the college and personal mailboxes (or read PathOS's export); "
               "the password stays in the macOS Keychain.",
               "Clean each mail: drop quoted replies, signatures, footers and links; join sender, subject and body; "
               "cut to 128 tokens.",
               "Classify with the two-head DistilBERT: the kind (softmax over four) and whether the student will act "
               "on it (sigmoid).",
               "Tag DATE, TIME, PLACE and COURSE tokens with a second DistilBERT (BIO labels), widen tags to whole words.",
               "Resolve each date against the day the mail arrived (\"next Friday\", \"tomorrow\"); when a mail names "
               "both a weekday and a calendar day, the calendar day wins. Match courses to the timetable's subjects.",
               "Merge duplicates and hand events, tasks and cancellations to the planner."], numbered=True)
    R.para(f"**Training.** The synthetic inbox has {n['mail_train']:,} training and {n['mail_test']:,} test mails; the "
           "test mails are written from subject and body templates kept out of training, and 64 hand-written mails form the "
           "validation set. The classifier trains for 4 epochs with AdamW (learning rate 4×10^{-5}, weight decay "
           "0.01, warm-up over the first 10% of steps then linear decay, gradient clipping at 1.0, batch 32); the "
           "tagger for 3 epochs (learning rate 5×10^{-5}, batch 16).")
    R.para("**Mathematical model.** For a batch, with z the logits and M the mails whose act label is known, the "
           "classifier minimises", keep=True)
    R.eq("L = CE(z_{kind}, y_{kind}) + (1/|M|) · Σ_{i∈M} BCE(z_{act,i}, y_{act,i})")
    R.para("Active learning ranks unlabelled mail by the margin between the two most likely kinds, labelling the "
           "smallest margins first:", keep=True)
    R.eq("m(x) = p_{(1)}(x) − p_{(2)}(x)")
    R.para("**Baselines:** PathOS's keyword rules and its on-device model's proposals; TF-IDF features with logistic "
           "regression; a local LLM (Qwen2.5-1.5B) prompted zero-shot and few-shot; and a weighted average of TF-IDF "
           f"and DistilBERT, whose weight, chosen on validation mail, was {m.get('ensemble_weight_tfidf', 0):.1f} on "
           "TF-IDF, so DistilBERT alone is used.")
    R.h3("Module 3: Travel-time prediction")
    R.para("**Algorithm.**", keep=True)
    R.bullets(["Read PathOS's travel log and ride receipts read-only; round coordinates to a 500 m grid.",
               "Clean double-logged rides and walks misread as rides; each stretch becomes one trip: the route "
               "planner's time for that mode and distance at that hour, against the time it really took.",
               "Build features: planned time and speed, distance, mode, hour (sine and cosine), weekday, peak hours, "
               "holidays and exam weeks, rain in the hour and the hour before, temperature, and the route's history.",
               "Choose the feature set by an inner walk-forward inside the training weeks only.",
               "Fit LightGBM on the log ratio; fit the conformal margin per mode × rain group.",
               "For a trip: predict the typical time and the upper bound; leave by the arrival time minus the bound."],
              numbered=True)
    R.para("**Mathematical model.** The model learns the correction to the planner, which suits a few hundred "
           "examples:", keep=True)
    R.eq("y = log(t_{actual} / t_{planned}),    t_{typical} = t_{planned} · exp(ŷ)")
    R.para("LightGBM [9] uses 300 trees, learning rate 0.03, 15 leaves and the absolute-error objective. For the "
           "bound, each trip's overrun e_{i} = y_{i} − ŷ_{i} is measured against a model that never saw it (5 folds), "
           "and scaled by its group's typical overrun, shrunk towards the pooled one σ̄ and weighted towards recent "
           "weeks:", keep=True)
    R.eq("σ_{g} = (Σ_{i∈g} w_{i}|e_{i}| + 10·σ̄) / (Σ_{i∈g} w_{i} + 10),    w_{i} = 0.5^{a / 4}")
    R.para("Here a is the trip's age in weeks, so a trip four weeks old counts half. The margin q is the weighted 90th percentile of the scaled overruns s_{i} = e_{i} / σ_{g(i)}, counting the "
           "new trip's own weight as unknown [1]: the smallest s_{(k)} with Σ_{j≤k} w_{(j)} / (Σ_{j} w_{j} + max w) ≥ 0.9. "
           "The bound and the time to leave are", keep=True)
    R.eq("t_{P90} = t_{planned} · exp(ŷ + q·σ_{g}),    t_{leave} = t_{arrive} − t_{P90}")
    R.para("**Fares** use PathOS's tariff rule per vehicle, corrected with ridge regression trained on the student's "
           "ride receipts. **Late arrival** turns the predicted distribution of travel time into the probability of "
           "arriving after the first class. **Time left mid-trip** is predicted at each change of mode from the legs "
           "still to go. The same method also runs on a month of New York taxi trips to check that it holds at scale.")
    R.h3("Weekly planner and demo")
    R.para("The planner builds the student's week: the timetable sessions for each day, minus classes cancelled by "
           "mail, plus events and tasks found in mail with their dates, times and places, with clashes marked. For "
           "the first class of each day and each event with a place, it plans the trip from wherever the student "
           "will be, door to door, and gives the time to leave, the route (walk, auto, bike taxi, cab, metro) and "
           "the fare. A Gradio demo on the Mac has five pages: My week, Timetable (read a new photo), Mail (try any "
           "mail), Getting there (ways to a place, ranked) and How well it works (the results). One command-line "
           "tool, ontime, runs every step, from copying PathOS's data to starting the demo.")

    R.h2("Key Code Snippets")
    R.para("Four short excerpts from the repository show the core of each module. They are copied from the source, "
           "shortened only where marked.")
    R.code("Snippet 5.1 – Timetable grid data structures (src/ontime/timetable/grid.py)", [
        "@dataclass", "class Cell:", "    r0: int; r1: int; c0: int; c1: int      # rows and columns it spans",
        "    box: list[float]", "    words: list[Word] = field(default_factory=list)",
        "    override: str | None = None          # text read from the cell on its own",
        "    override_conf: float | None = None", "",
        "@dataclass", "class Grid:", "    rows: list[list[float]]", "    columns: list[list[float]]",
        "    header_rows: int", "    cells: list[Cell]", "",
        "    def at(self, r: int, c: int) -> Cell | None:", "        for cell in self.cells:",
        "            if cell.r0 <= r <= cell.r1 and cell.c0 <= c <= cell.c1:", "                return cell"])
    R.code("Snippet 5.2 – Two-head DistilBERT and its loss (src/ontime/mail/classify.py, shortened)", [
        "class Net(nn.Module):", "    def __init__(self):", "        super().__init__()",
        "        self.encoder = encoder                    # distilbert-base-uncased",
        "        self.dropout = nn.Dropout(0.1)", "        self.kind = nn.Linear(hidden, len(KINDS))",
        "        self.act = nn.Linear(hidden, 1)", "",
        "    def forward(self, input_ids, attention_mask):",
        "        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]",
        "        out = self.dropout(out)", "        return self.kind(out), self.act(out).squeeze(-1)", "",
        "# in the training loop", "loss = ce(kind_logits, kind_y[idx])", "mask = act_mask[idx]",
        "if mask.sum() > 0:", "    loss = loss + (bce(act_logits, act_y[idx]) * mask).sum() / mask.sum()"])
    R.code("Snippet 5.3 – Weighted conformal margin (src/ontime/travel/journey.py)", [
        "def conformal_margin(scores, weights=None, level=P90):",
        "    scores = np.asarray(scores, dtype=float)", "    if len(scores) == 0:", "        return 0.0",
        "    weights = np.ones_like(scores) if weights is None else np.asarray(weights, dtype=float)",
        "    order = np.argsort(scores)",
        "    cumulative = np.cumsum(weights[order]) / (weights.sum() + weights.max())",
        "    index = int(np.searchsorted(cumulative, level))",
        "    return float(scores[order][min(index, len(scores) - 1)])"])
    R.code("Snippet 5.4 – Choosing a mail's date (src/ontime/mail/extract.py, shortened)", [
        "# A mail that names a calendar day anywhere means that day: \"CIE-2 on Monday ...",
        "# Monday, 4 January\" is the 4th, even though the bare \"Monday\" comes first.",
        "phrases = [text[a:b].strip() for a, b, kind in spans if kind == \"DATE\"]",
        "for phrase in sorted(phrases, key=lambda p: not dates.is_explicit(p)):",
        "    out[\"date\"] = dates.parse_date(phrase, received)", "    if out[\"date\"] is not None:", "        break"])

    R.h2("Screenshots")
    R.para("The screenshots are from the demo running on the Mac. The week uses a made-up sample inbox and the mail "
           "page a made-up mail, so no real mail is shown; the stops on the way are left off the travel page because "
           "they would show roughly where the student lives.")
    fig = R.figure(SCREENS / "timetable_overlay.png", "Timetable page: the grid found on the student's real timetable (blue rows and columns, green merged cells)", 6.2)
    fig = R.figure(SCREENS / "week.png", "My week: classes from the timetable, events and tasks from mail, clashes and times to leave", 4.3)
    fig = R.figure(SCREENS / "mail.png", "Mail page: a made-up mail classified as an event, with the date, time, place and course found", 5.6)
    fig = R.figure(SCREENS / "ways.png", "Getting there: the time to leave from the upper bound, the weather, and every way with its fare where known", 4.6)

    R.h2("Unit and Integration Testing Results")
    R.para(f"**Unit tests.** {tests} automated tests (pytest) cover each module's logic; all {tests} pass.")
    per = {f.name: str(len(re.findall(r"^def test_", f.read_text(), re.M))) for f in (ROOT / "tests").glob("test_*.py")}
    R.table([["Test file", "Tests", "What is checked", "Result"],
             ["test_timetable.py", per["test_timetable.py"], "every drawn session recovered by the parser; real schedule round trip; weekday and time reading; fuzzy subject matching; one-off misspellings corrected but room numbers never swapped; ruled grids read from lines; tables ruled only outside left to the model; electives and rooms split out", "pass"],
             ["test_mail.py", per["test_mail.py"], "keyword rules; dates (explicit beats weekday, relatives resolve; calendar day beats a bare weekday); times; spans point at their text; span F1; cut mail keeps valid spans; tags widened to words; label priority and queue", "pass"],
             ["test_travel.py", per["test_travel.py"], "PathOS's rule reproduced; conformal margin reaches its level; planner offers sensible ways; fare factor; margins follow how variable each kind of trip is; travel log becomes trips; rain slows roads", "pass"],
             ["test_week.py", per["test_week.py"], "abbreviated courses in mail match subjects; a cancellation mail removes the session; parallel sessions become electives; a typed time means today", "pass"],
             ["test_inbox.py", per["test_inbox.py"], "mail bodies cleaned of quotes, links and footers; mbox round trip; Gmail and Workspace addresses use Gmail's IMAP; each mailbox kept apart", "pass"],
             ["test_pathos_import.py", per["test_pathos_import.py"], "backup tables read in IST; unknown versions rejected; travel-log dates; coordinates rounded", "pass"]],
            [1.4, 0.5, 3.8, 0.5], f"Unit tests ({tests}, all passing)", size=9, text=True)
    R.para("**Integration tests.** The whole pipeline is checked end to end: dvc repro (or ontime all) regenerates "
           "the synthetic data, trains all three modules, evaluates them and rewrites every results file, and the "
           "demo is exercised page by page:", keep=True)
    R.table([["Case", "Input", "Expected", "Observed", "Result"],
             ["Timetable photo → schedule", "the student's real timetable scan", "28 sessions over 6 days, nothing misread", "28 of 28 sessions and 23 of 23 rooms right, 6 days, 0 flagged", "pass"],
             ["Second real timetable", "another college's phone photo", "every session read", "22 of 22 sessions", "pass"],
             ["Mail → kind and details", "made-up CIE notice (Figure 5.3)", "event; 4 Jan, 10:00, CR-301, Deep Learning", "event (100%); 2027-01-04, 10:00, CR-301, Deep Learning", "pass"],
             ["Week = schedule + mail + travel", "week of 14 Dec, sample inbox", "classes, mail items, clashes, leave-by times", "22 items from mail, clashes marked, a leave-by time each day", "pass"],
             ["Getting there", "college by 09:00, Mon 28 Dec", "a time to leave; every way with its time, and its fare where known", "leave 08:25 (bike taxi, 24–34 min, ₹98); 4 ways, 3 with a fare", "pass"],
             ["Rebuild from scratch", "dvc repro", "all models retrained, results files rewritten", "all stages ran; results match this report", "pass"]],
            [1.3, 1.3, 1.4, 1.6, 0.5], "Integration tests", size=9, text=True)

    R.h2("Discussion of Findings")
    R.h3("Metrics")
    R.bullets([
        "**Sessions F1** (timetable): a predicted session counts as right only if its day, start, end and subject "
        "all match the answer key. With P = matched / predicted and R = matched / true sessions, F1 = 2PR / (P + R).",
        "**Accuracy and macro-F1** (mail kind): macro-F1 averages the F1 of the four kinds, so the rare kinds count "
        "as much as the common ones. **Span F1** scores the tagged details. **AUC** scores the act head's ranking.",
        "**MAE** (travel): (1/n) Σ |t_{predicted} − t_{actual}| in minutes; **within ±5 min**: the share of trips "
        "predicted within five minutes; **P90 coverage**: the share of trips that took no longer than the upper "
        "bound (target 90%).",
        "**Brier score** (late arrival): (1/n) Σ (p_{i} − y_{i})^{2}; lower is better.",
        "**Significance:** for travel, the paired difference in absolute error between two methods on the same "
        "trips, with a 95% bootstrap interval and the Wilcoxon signed-rank test."])

    R.h3("Timetable recognition")
    readers = tt["readers"]
    rows = [["Reader", f"{n['tt_heldout_n']} unseen styles", "Our schedule, 6 college styles", "2 real timetables", "Perfect unseen pages"]]
    for label, key in (("PathOS's reader (existing)", "pathos_reader"), ("Table Transformer, pretrained", "tatr_pretrained"),
                       ("Table Transformer, fine-tuned (ours)", "tatr_finetuned")):
        rows.append([label, f3(readers["synthetic_heldout"][key]["full"]["f1"]), f3(readers["real_schedule"][key]["full"]["f1"]),
                     f3(readers["real_photos"][key]["full"]["f1"]), f"{readers['synthetic_heldout'][key]['timetables_perfect']}/{n['tt_heldout_n']}"])
    tab = R.table(rows, [2.2, 1.0, 1.2, 1.0, 0.9], "Sessions F1 by reader and test set", ours=3)
    st = tt["structure"]
    held = readers["synthetic_heldout"]["tatr_finetuned"]
    R.para(f"{tab} gives the results. The fine-tuned model reads sessions with F1 {f3(n['tt_heldout_f1'])} on styles it "
           f"never saw, against {f3(n['tt_heldout_pathos_f1'])} for PathOS's reader, and reads {n['tt_heldout_perfect']} "
           f"of {n['tt_heldout_n']} unseen pages perfectly against {n['tt_heldout_pathos_perfect']}. On the two real "
           f"timetables it reads all {n['tt_photos_sessions']} sessions (28 on the student's own, 22 on another "
           f"college's). Structure recall on held-out crops rose from {st['pretrained']['row_recall']:.2f} to "
           f"{st['finetuned']['row_recall']:.2f} for rows and from {st['pretrained']['spanning_recall']:.2f} to "
           f"{st['finetuned']['spanning_recall']:.2f} for merged cells. Flags are useful: "
           f"{held['flagged_actually_wrong']} of {held['flagged']} flagged sessions were really misread. The "
           "student's own timetable is scored against the schedule PathOS saved from it, an answer key made by "
           "PathOS's reader, which favours PathOS.")
    R.para(f"Rooms are scored apart from sessions: {readers['real_photos']['tatr_finetuned']['room_accuracy']:.0%} were "
           "right on the two real timetables. Testing found one wrong room on the student's timetable: the step "
           "that corrects one-off misspellings had changed MEL-CR-508 to the more common MEL-CR-506. It no longer "
           "swaps one digit for another, though it still removes a stray digit or a letter read as a digit; the "
           "rule was chosen on training pages, not test pages. On the other college's timetable the OCR reads the "
           "closing bracket in "
           "\"[… No. 19]\" as a 1, so both of its printed rooms gain a stray digit.")
    rows = [["Step", "Sessions F1", "Perfect pages", "Courier New", "Fully ruled", "Few or no lines", "With a faculty table"]]
    for label, key in (("Round 1 structure, Microsoft's detector", "v1_structure_pretrained_detector"),
                       ("Round 1 structure, fine-tuned detector", "v1_structure_finetuned_detector"),
                       ("Round 2 structure, fine-tuned detector", "v2_structure_finetuned_detector")):
        h = ab[key]["synthetic_heldout"]; b = h["breakdown"]
        rows.append([label, f3(h["full_f1"]), f"{h['perfect']}/{h['timetables']}", f"{b['font']['Courier New']['mean_f1']:.2f}",
                     f"{b['lines']['all']['mean_f1']:.2f}", f"{few_lines(b['lines']):.2f}", f"{b['faculty_table']['True']['mean_f1']:.2f}"])
    lr, by = lines["synthetic_heldout"]["with_ruled_lines"], lines["synthetic_heldout"]["by_ruling"]
    rest = {k: {"n": v["n"], "mean_f1": v["with_ruled_lines"]} for k, v in by.items()}
    rows.append(["+ grid read off the printed lines (final)", f3(lr["full_f1"]), f"{lr['perfect']}/{lr['timetables']}", "—",
                 f"{by['all']['with_ruled_lines']:.2f}", f"{few_lines(rest):.2f}", "—"])
    R.para("The first version was weakest on monospace fonts, on tables with few or no printed lines, and on pages "
           "with a second (faculty) table, which the detector confused with the timetable. The first three rows read "
           "every table with the structure model; fine-tuning the detector and a second round of structure training "
           "on harder pages fixed most of this. Reading fully ruled grids off their printed lines then helps only "
           "fully ruled tables, and leaves the rest as the model reads them:", keep=True)
    R.table(rows, [1.9, 0.7, 0.7, 0.7, 0.7, 0.75, 0.8], "What each fix bought on the 150 held-out pages", ours=4, size=9.5)
    lp = lines["real_photos"]
    R.para(f"Reading the grid off the printed lines matters most on real photos: with the structure model alone, the "
           f"two real timetables score {lp['structure_model_only']['full_f1']:.2f}; with the lines, "
           f"{lp['with_ruled_lines']['full_f1']:.2f}.")
    R.figure(FIGURES / "timetable_readings.png", "The grid the fine-tuned reader found on the student's schedule drawn in a college style (top) and on an unseen practice page (bottom)", 5.6)

    R.h3("E-mail understanding")
    real, syn = m["kind"]["real"], m["kind"]["synthetic_heldout"]
    sample, val = m["kind"].get("synthetic_heldout_sample", {}), m["kind"].get("validation", {})
    rows = [["Model", f"Real accuracy ({n['mail_real_n']})", "Real macro-F1", "Validation macro-F1", "Held-out macro-F1"]]
    for label, key in (("PathOS keyword rules (existing)", "pathos_rules"), ("PathOS on-device model (existing)", "pathos_on_device_model"),
                       ("Local LLM, zero-shot", "local_llm_zero_shot"), ("Local LLM, few-shot", "local_llm_few_shot"),
                       ("TF-IDF + logistic regression", "tfidf_logreg"), ("DistilBERT, fine-tuned (ours)", "distilbert")):
        if key not in real:
            continue
        h = syn.get(key) or sample.get(key)
        rows.append([label, f"{real[key]['accuracy']:.1%}", f3(real[key]["macro_f1"]),
                     f3(val[key]["macro_f1"]) if key in val else "—", f3(h["macro_f1"]) if h else "—"])
    tab = R.table(rows, [2.2, 1.0, 0.9, 1.0, 1.0], "Mail kind: accuracy and macro-F1", ours=len(rows) - 1)
    R.para(f"{tab} compares the classifiers. DistilBERT classifies {n['mail_real_acc']:.0%} of real mail correctly "
           f"(macro-F1 {n['mail_real_f1']:.2f}{mail_label_note(n, inside=True)}), against {n['mail_real_rules_acc']:.0%} "
           f"for PathOS's keyword rules and {n['mail_real_tfidf_f1']:.2f} macro-F1 for TF-IDF. {mail_errors(n)} The "
           "synthetic training mail has few of either, which is where more training data would help most. General "
           "models do poorly here: the local LLM and PathOS's on-device model rarely answer \"ignore\", because a "
           "general model does not know which mail this student ignores. The validation scores are optimistic, "
           f"since that set guided error analysis. {mail_sender_text(n)}")
    if n["mail_labels_by"] == "assistant":
        R.para(f"**Who labelled the real test mail.** The {n['mail_real_n']} real test mails were labelled blind by an "
               "AI assistant: for each mail only the date, sender, subject and PathOS's one-line summary were shown, "
               "never a draft label or any model's answer, and mails that could not be decided were left out. The "
               "same written rules were applied to every mail:", keep=True)
        R.table([["Mails like", "Kind"],
                 ["A talk, lecture, workshop, conference, meeting or career fair from IEEE or the placement cell, on a set date", "Event"],
                 ["A hackathon held at a named place on set dates", "Event"],
                 ["A job or internship to apply for, or a competition to register or submit for, from the placement cell", "Task"],
                 ["A Google Classroom post that asks you to do or submit something; an online-course assignment; a bill to pay", "Task"],
                 ["Bank debit alerts, ride receipts, security alerts, form receipts, failed build notices, account status", "Update"],
                 ["A Google Classroom post of notes with nothing asked; meeting minutes; a bank strike notice", "Update"],
                 ["Sales and offers, product launches, company newsletters and webinars, sponsored or magazine mail", "Ignore"],
                 ["LinkedIn and other social notifications; opportunity platforms that are not the college's", "Ignore"]],
                [5.0, 1.2], "Rules used to label the real test mail", size=9.5, text=True)
    fx = m["extraction"]["fields"]
    rows = [["Details right", "Date", "Time", "Place", "Course"]]
    for label, key in (("Keyword rules", "rules"), ("DistilBERT tagger (ours)", "distilbert_tagger")):
        rows.append([label] + [f"{fx[key][k]:.0%}" if fx[key].get(k) is not None else "—" for k in ("date", "time", "place", "course")])
    tab = R.table(rows, [2.2, 0.9, 0.9, 0.9, 0.9], "Details extracted from held-out mail", ours=2)
    R.para(f"Details ({tab}) are extracted with a span F1 of {n['mail_span_f1']:.2f}. The rules find dates and times but "
           "almost never places or courses. Fixing misaligned spans in the shortened synthetic mails raised span F1 "
           f"from 0.77 to {n['mail_span_f1']:.2f}. Whether the student will act on a mail is ranked with AUC "
           f"{n['mail_act_auc']:.2f} on held-out synthetic mail; on real mail, only {n['mail_added']} of "
           f"{n['mail_decided']} decided mails were added, too few to judge.")
    al = m["active_learning"]
    fig = R.figure(FIGURES / "mail_active_learning.png", "Active learning: labels chosen by uncertainty against random labels", 4.4)
    R.para(f"{fig} shows active learning: 100 labels chosen by uncertainty reach macro-F1 "
           f"{al['uncertainty']['100']:.2f}, 100 random ones {al['random']['100']:.2f}; after 200 labels, "
           f"{al['uncertainty']['200']:.2f} against {al['random']['200']:.2f}.")

    R.h3("Travel-time prediction")
    s = j["scores"]
    rows = [["Method", "MAE (min)", "RMSE (min)", "Within ±5 min", "Bias (min)"]]
    for label, key in (("Planner (map estimate)", "planner"), ("PathOS's learned rule (existing)", "pathos_rule"),
                       ("Ridge regression", "ridge"), ("Random forest", "random_forest"),
                       ("LightGBM, all features", "lightgbm_all_features"), ("LightGBM, features chosen (ours)", "lightgbm")):
        v = s[key]
        rows.append([label, f"{v['mae_min']:.2f}", f"{v['rmse_min']:.2f}", f"{v['within_5min_pct']:.0f}%", f"{v['bias_min']:+.2f}"])
    tab = R.table(rows, [2.4, 0.9, 0.9, 1.0, 0.9], f"Journey time on the student's real trips ({n['tr_tested']} tested over {n['tr_weeks']} weeks)", ours=6)
    c = n["tr_cmp"]
    rows = [["LightGBM compared with", "Mean difference (min)", "95% interval", "Wilcoxon p", "Significant"]]
    for label, key in (("Planner", "planner"), ("PathOS's rule", "pathos_rule"), ("Random forest", "random_forest")):
        rows.append([label, f"{c[key]['mean_diff_min']:+.2f}", f"[{c[key]['ci95_low']:+.2f}, {c[key]['ci95_high']:+.2f}]",
                     f"{c[key]['wilcoxon_p']:.3f}", "yes" if c[key]["significant"] else "no"])
    tab2 = R.table(rows, [2.0, 1.2, 1.3, 0.9, 0.8], "Paired comparison on the same real trips (negative: LightGBM better)")
    R.para(f"{tab} and {tab2} give the results on the student's {n['tr_trips']} real trips. LightGBM has the lowest "
           f"error among the planner-based methods ({n['tr_lightgbm']:.2f} min against {n['tr_planner']:.2f} for the "
           f"planner and {n['tr_pathos_rule']:.2f} for PathOS's rule) and the smallest bias, but the paired tests show "
           "the gain over the planner is within noise, and LightGBM ties the random forest. The planner is already "
           f"close on this student's short commutes, and {n['tr_tested']} test trips are few. With so little data, the "
           f"planned time alone did as well as the full feature set (ablation MAE {n['tr_ablation']['planned time only']:.2f} "
           f"against {n['tr_ablation']['all features']:.2f}).")
    if js:
        cs, ss = js["compared_with_lightgbm"], js["scores"]
        R.para(f"On the simulated semester ({js['trips']} trips, {js['tested_trips']} tested over {js['weeks_tested']} "
               "weeks), where rain and peak-hour delays are larger, the learned correction pays off clearly: LightGBM's "
               f"error is {ss['lightgbm']['mae_min']:.2f} min against {ss['planner']['mae_min']:.2f} for the planner "
               f"({cs['planner']['mean_diff_min']:+.2f} min a trip, 95% interval [{cs['planner']['ci95_low']:+.2f}, "
               f"{cs['planner']['ci95_high']:+.2f}], {p_text(cs['planner']['wilcoxon_p'])}) and "
               f"{ss['pathos_rule']['mae_min']:.2f} for PathOS's rule ({p_text(cs['pathos_rule']['wilcoxon_p'])}).")
    R.figure(FIGURES / "travel_predicted_vs_actual.png", "Predicted against actual minutes on the real test trips", 5.6)
    fig2 = R.figure(FIGURES / "travel_p90_coverage.png", "Coverage of the upper bound by week on real trips", 4.2)
    R.para(f"The conformal upper bound covers {n['tr_p90']:.0f}% of real test trips (target 90%), against "
           f"{n['tr_p90_raw']:.0f}% for a quantile LightGBM alone, with a mean margin of {n['tr_p90_margin']:.1f} "
           f"minutes ({fig2}). It is conservative: with few trips per group the bound is wide.")
    fig = R.figure(FIGURES / "travel_shap_summary.png", "What moves the prediction: SHAP values on the real trips", 4.4)
    R.para(f"{fig} explains the model with SHAP values [15]: the planned time and speed matter most, then peak hours, "
           "temperature and distance.")
    rows = [["Check", "Data", "Result"],
            ["Fares", f"{fares['tested']} real receipts", f"ridge ₹{n['fare']['ridge']:.1f} error; PathOS's rule ₹{n['fare']['pathos_rule']:.1f}; tariff only ₹{n['fare']['tariff_only']:.1f}"],
            ["Late arrival", f"{late['source']}, {late['tested_days']} mornings", f"Brier {late['scores']['two_step']['brier']:.3f} (two-step), {late['scores']['direct']['brier']:.3f} (direct), {late['scores']['base_rate']['brier']:.3f} (base rate)"],
            ["Time left mid-trip", f"{mid['source']}, {mid['boundaries']} stops", f"{mid['mae_min']['midtrip_p50']:.1f} min error against {mid['mae_min']['planner']:.1f} for the planner"],
            ["At scale", f"NYC taxi, {nyc['test_trips']:,} trips", f"LightGBM {nyc['scores']['lightgbm']['mae_min']:.2f} min; neighbours {nyc['scores']['neighbour']['mae_min']:.2f}; planner {nyc['scores']['planned']['mae_min']:.2f}; P90 coverage {nyc['p90_coverage_pct']:.0f}%"]]
    tab = R.table(rows, [1.2, 1.9, 3.1], "Fares, late arrival, time left and the check at scale", size=9.5, text=True)
    R.para(f"{tab} gives the remaining results. Fares are learned from receipts with a ₹{n['fare']['ridge']:.1f} error. "
           "The late-arrival and mid-trip models are tested on the simulated semester: PathOS has logged arrivals at "
           "college only since 30 October, giving 18 usable mornings, below the 40 needed for a meaningful test. On "
           "New York taxi data the method beats the neighbour baseline by a wide margin, but the bound covers only "
           f"{nyc['p90_coverage_pct']:.0f}%: the test week ran slower than the calibration weeks, and a conformal "
           "bound holds only when the weeks behave alike [1].")

    R.h3("Comparison with the existing system")
    tab = R.table([["Objective", "This project", "PathOS today"],
                   ["Timetable photo → weekly schedule", f"F1 {f3(n['tt_heldout_f1'])} on unseen styles; real timetables read fully", f"F1 {f3(n['tt_heldout_pathos_f1'])}"],
                   ["Mail → events, tasks, updates, details", f"{n['mail_real_acc']:.0%} of real mail right; details span F1 {n['mail_span_f1']:.2f}", f"{n['mail_real_rules_acc']:.0%} (keyword rules)"],
                   ["Travel time and leave-by bound", f"{n['tr_lightgbm']:.2f} min error; bound covers {n['tr_p90']:.0f}%", f"{n['tr_pathos_rule']:.2f} min (learned rule)"],
                   ["Weekly plan", "schedule + mail + travel in one view", "separate screens"]],
                  [2.0, 2.6, 1.6], "Objectives against the existing system", text=True)
    R.para(f"{tab} summarises the comparison. All three modules beat PathOS's current methods on data they never "
           "trained on; the timetable and mail gains are large, the travel gain is clear on the simulated semester "
           "and not yet significant on the student's real trips.")
    R.h3("Limitations")
    R.bullets([
        f"**Small real test sets:** two real timetables, {n['mail_real_n']} labelled real mails and {n['tr_tested']} real "
        "test trips. The synthetic and simulated results are larger, but they show the method works, not how it "
        "does in Bengaluru.",
        "**Real-mail labels**" + {
            "student": " come from one student, so they reflect one person's idea of what matters.",
            "assistant": " were given by an AI assistant from the written definitions, not by the student, so they "
                         "test whether the model follows the definitions rather than one person's sense of what "
                         "matters. The same assistant helped write the synthetic mail, so the score may be a little "
                         "higher than it would be against the student's own labels.",
        }.get(n["mail_labels_by"], " were drafted and are being confirmed by the student with the labelling tool."),
        "**Newsletters on the live inbox:** some professional-society newsletters are classified as events; more real "
        "labels are the fix.",
        *([f"**Familiar senders score higher:** mail from senders the synthetic inbox imitates was classified right "
           f"{mail_senders(n)[0]['accuracy']:.0%} of the time, other mail {mail_senders(n)[1]['accuracy']:.0%}. No real "
           "mail was trained on, but the lower figure is the better guide to new kinds of mail."] if mail_senders(n) else []),
        "**OCR slips in small print:** sessions on both real timetables were read in full, but a closing bracket "
        "read as a 1 still spoils some room numbers.",
        "**Late arrival and time left mid-trip** are tested only on the simulated semester until there are enough "
        "college mornings.",
        "**One student:** the travel models learn one person's trips; another student needs their own history."])

    # =========================================================================================
    # Chapter 6 — Project management
    R.h1("Project Management")
    R.h2("Gantt Chart")
    fig = R.figure(ASSETS / "gantt.png", "Project schedule by course week, with the two reviews", 6.2)
    R.para(f"{fig} shows the plan the project followed, by course week. Weeks 1 to 6 covered the literature survey, the "
           "state-of-the-art comparison, the title, objectives and scope, and the design, ending with Review 1. In "
           "weeks 7 to 9 the three modules were built in parallel, one per team member; week 10 joined them in the "
           "weekly planner and demo; weeks 11 and 12 tested everything on real data, fixed the largest failures and "
           "compared the results with the baselines; weeks 13 and 14 produced the final models, this report and the "
           "plagiarism check, ending with Review 2.")
    R.para("**Planning tools.** A weekly report signed by the guide recorded each week's work; the code lived in one Git "
           "repository on GitHub; DVC and MLflow kept every experiment repeatable, so a change by one member could be "
           "rerun by the others with one command.")
    R.h2("Team Roles and Responsibilities in Project Execution")
    R.table([["Member", "USN", "Responsibilities"],
             ["G. Shivam", "1BM24AI046", "Module 1, timetable recognition: the synthetic timetable generator, fine-tuning the Table Transformer detector and structure model, the ruling-line grid, OCR and the parser, and the timetable failure analysis"],
             ["Karthik Reddy B P", "1BM24AI065", "Module 2, e-mail understanding: the synthetic inbox, the mailbox reader, the two-head DistilBERT classifier and the detail tagger, the baselines including the local LLM, active learning and the labelling rules"],
             ["M. Vaibhav", "1BM24AI079", "Module 3, travel-time prediction: reading the PathOS data, features, LightGBM, the conformal bound and fares; and integration: the weekly planner, the Gradio demo, and the DVC and MLflow pipeline"],
             ["All three", "—", "literature survey, design, testing on real data, the reviews, the weekly reports and this report"]],
            [1.4, 1.0, 3.8], "Team roles and responsibilities", text=True)
    R.h2("Challenges Encountered and Mitigation Strategies")
    R.table([["Challenge", "Mitigation"],
             ["No public labelled data for photographed timetables, student inboxes or Bengaluru trips",
              "generators that produce labelled synthetic data, with held-out styles and templates; real data kept for testing only"],
             ["The first timetable model failed on monospace fonts, tables with few printed lines and pages with a faculty table",
              "failure analysis by style; fine-tuned the detector; a second training round on 3,000 harder pages; grids read off printed lines"],
             ["Tagged details in shortened synthetic mails pointed at the wrong words",
              f"spans checked against their text and widened to whole words; detail span F1 rose from 0.77 to {n['mail_span_f1']:.2f}"],
             ["Risk of testing on what the model was tuned on",
              "feature choice moved inside the training weeks of the walk-forward; real mail never used to choose settings"],
             ["Few real trips, so the travel gain over the planner is not significant",
              "paired bootstrap intervals and the Wilcoxon test reported as they are; a simulated semester and NYC taxi data test the method at scale"],
             ["The first set of real-mail labels was not usable (answers did not follow the mails)",
              "set aside; the real test mail relabelled blind from written rules, with the rules published in this report"],
             ["A mail naming a weekday in the subject and a full date in the body took the wrong date",
              "the calendar day now wins over a bare weekday; held-out detail accuracy unchanged, a unit test added"],
             ["No college GPU", "small models (DistilBERT) and batch sizes that fit the Mac's GPU through MPS"],
             ["Personal data (mail, trips, home location) in a project with a public repository",
              "data read-only; coordinates rounded; mail password in the Keychain; personal data excluded from the repository; screenshots use made-up mail"]],
            [2.6, 3.6], "Challenges and how they were handled", size=9.5, text=True)
    R.h2("Ethics and Professional Practice")
    R.bullets([
        "**Consent and ownership:** all real data is the team member's own (their timetable, mail and trips), used with "
        "their consent for this project only.",
        "**Data minimisation and security:** PathOS is never modified and its data is copied read-only; mail is fetched "
        "read-only and never sent or changed; the mail password stays in the macOS Keychain; coordinates are rounded "
        "to a 500 m grid before anything is saved; nothing personal leaves the machine.",
        "**Public repository:** code, results and documents are public; mail, trips, the PathOS backup, labels and "
        "trained models are excluded, and the screenshots in this report use made-up mail.",
        "**Fairness and bias:** the models learn from one student and one college, so they are not claimed to work for "
        "others; macro-F1 is reported so rare kinds of mail count as much as common ones; the labelling rules are "
        "published so the labels can be checked.",
        "**Honest reporting:** results that are not significant are reported as not significant; test data never "
        "chose a model setting; every number in this report is read from the saved results files.",
        "**Licences and credit:** pretrained models and libraries are used under their open-source licences (MIT, "
        "Apache 2.0, BSD) and cited.",
        "**Use of AI tools:** AI assistants were used as tools during development and writing, and an AI assistant "
        "labelled the real test mail from the written rules; every result comes from the code in the repository and "
        "was checked by the team."])

    # =========================================================================================
    R.h1("Conclusion and Future Work", numbered=False, key="CONCLUSION")
    R.h2("Conclusion", numbered=False)
    R.para("This project built three machine-learning modules on a student's own data and joined them into one weekly "
           "planner. A fine-tuned Table Transformer reads photographed timetables far better than the existing reader; "
           "fine-tuned DistilBERT models find what matters in the student's mail and its details; and a LightGBM "
           "correction to the route planner, with a conformal upper bound, gives a safe time to leave. Every model was "
           "tested on data it never trained on, against the method the student's app uses today, with real data kept "
           "for testing only, and everything runs on a Mac without sending personal data anywhere.")
    R.para("The work also showed where the evidence is thin. On the student's real commutes the planner is already "
           "close, so the travel model's gain is not yet significant; it becomes clear when delays are larger, as in "
           "the simulated semester.")
    R.h2("Future Work", numbered=False)
    R.bullets([
        "Collect a full semester of trips, so late arrival and time left mid-trip are tested on real days.",
        "Have the student label more real mail and record more add/dismiss decisions, and feed confirmed labels back "
        "through active learning.",
        "Run the models on the iPhone with Core ML, so PathOS uses them directly.",
        "Test timetable recognition on timetables from more colleges."])

    R.h1("Learning Outcomes: Program Outcomes (POs) Attained", numbered=False, key="POS")
    R.table([["PO", "Program outcome", "How this project attains it"],
             ["PO1", "Engineering knowledge", "transformers, gradient boosting, conformal prediction and evaluation statistics applied to real problems"],
             ["PO2", "Problem analysis", "the student's week broken into three learning problems; failure analysis found what each model got wrong and why"],
             ["PO3", "Design / development of solutions", "three pipelines and a weekly planner designed around the student's needs, privacy and the data available"],
             ["PO4", "Conduct investigations of complex problems", "held-out generators, walk-forward tests, ablations, paired significance tests and a check at scale"],
             ["PO5", "Engineering tool usage", "PyTorch, Transformers, LightGBM, OpenCV, DVC, MLflow, Gradio, pytest and Git (Chapter 4)"],
             ["PO6", "The engineer and the world", "a tool that saves students time while keeping their data on their own machine"],
             ["PO7", "Ethics", "consent, read-only data, rounding of locations, no personal data in the public repository, honest reporting (Section 6.4)"],
             ["PO8", "Individual and collaborative team work", "one module per member, joined through shared data structures and one pipeline (Section 6.2)"],
             ["PO9", "Communication", "weekly reports, two reviews, this report and a working demo"],
             ["PO10", "Project management and finance", "a 14-week plan followed through two reviews (Section 6.1); only free, open-source tools and the team's own hardware"],
             ["PO11", "Life-long learning", "new tools learnt during the project: DETR fine-tuning, BIO tagging, conformal prediction, SHAP, DVC, MLflow"]],
            [0.6, 1.7, 3.9], "Program outcomes attained", size=9.5, text=True)
    R.para("**What the team learnt.** Beyond the tools, the project taught three habits: measure against the method in "
           "use today, not against nothing; keep test data out of every decision; and report a result as strong as the "
           "evidence, no stronger.")

    R.h1("References", numbered=False, key="REFS")
    extra = [
        'N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2020, pp. 213–229.',
        "J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, \"Distribution-free predictive inference for regression,\" J. Amer. Statist. Assoc., vol. 113, no. 523, pp. 1094–1111, 2018.",
        'H. Papadopoulos, V. Vovk, and A. Gammerman, "Normalized nonconformity measures for regression conformal prediction," in Proc. IASTED Int. Conf. Artif. Intell. Appl. (AIA), 2008, pp. 64–69.',
        'B. Settles, "Active learning literature survey," Univ. Wisconsin–Madison, Comput. Sci. Tech. Rep. 1648, 2009.',
        'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017, pp. 4765–4774.']
    for k, ref in enumerate(texts["refs"] + extra, 1):
        p = R.para(f"[{k}]\t{ref}", align=L)
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.45), Inches(-0.45)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
        p.paragraph_format.line_spacing, p.paragraph_format.space_after = 1.15, Pt(6)

    R.h1("Appendix A: Snapshots", numbered=False, key="APPA")
    R.chapter, R.fig, R.tab = "A", 0, 0
    R.figure(SCREENS / "results.png", "How well it works: the results page of the demo", 6.2)
    R.figure(SCREENS / "timetable_summary.png", "Timetable page: the 28 sessions read from the student's timetable", 2.3)
    R.para("The code, results and documents are at github.com/Vaibhav-Reddy560/MIni_Project. Personal data and trained "
           "models are not in the repository; the pipeline rebuilds the models. The main commands:", keep=True)
    for line in ["ontime extract — copy PathOS's data off the phone (read-only)",
                 "ontime all — simulate, then train and evaluate all three modules",
                 "ontime plan — the week: schedule, mail and getting there",
                 "ontime demo — the demo at http://127.0.0.1:7860",
                 "dvc repro — the same pipeline through DVC",
                 f"pytest — the {tests} automated tests"]:
        cmd, what = line.split(" — ")
        p = R.para(align=L)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(cmd); r.font.name = "Courier New"; r.font.size = Pt(11)
        p.add_run(f"  {what}")

    R.h1("Appendix B: Similarity Plagiarism Report and AI Plagiarism Report", numbered=False, key="APPB")
    R.para("[To be attached: the similarity report and the AI-content report of this document, from the college's "
           "plagiarism checker.]", align=C)
    R.h1("Appendix C: Research Paper Status", numbered=False, key="APPC")
    R.para("No research paper, patent or poster based on this project has been submitted as of the date of this "
           "report.")

    # =========================================================================================
    # Contents, figures and tables lists
    toc_pages, fig_pages, tab_pages = pages.get("toc", {}), pages.get("fig", {}), pages.get("tab", {})
    unnumbered = {"Conclusion and Future work": "CONCLUSION", "Learning Outcomes: Program Outcomes(POs) Attained": "POS",
                  "References": "REFS"}
    rows = list(toc_t._tbl.findall(qn("w:tr")))
    row_of = {}
    for tr in rows[1:]:
        cells = tcs(tr)
        texts_ = [tc_text(tc) for tc in cells]
        if len(cells) == 4 and re.fullmatch(r"\d\.\d", texts_[1]):
            key = texts_[1]
            set_tc(cells[2], " " + R.toc.get(key, texts_[2]))
        elif re.fullmatch(r"\d", texts_[0]):
            key = texts_[0]
            set_tc(cells[1], R.toc.get(key, texts_[1]))
        else:
            key = unnumbered.get(texts_[1], texts_[1])
            if key in R.toc:
                set_tc(cells[1], R.toc[key])
        row_of[key] = tr
    new = copy.deepcopy(row_of["6.3"])
    set_tc(tcs(new)[1], "6.4"); set_tc(tcs(new)[2], " " + R.toc["6.4"])
    row_of["6.3"].addnext(new); row_of["6.4"] = new
    anchor = row_of["REFS"]
    for key in ("APPA", "APPB", "APPC"):
        new = copy.deepcopy(row_of["REFS"])
        set_tc(tcs(new)[1], R.toc[key])
        anchor.addnext(new); anchor = new; row_of[key] = new
    front = {"Certificate": "i", "Declaration": "ii", "Acknowledgement": "iii", "Abstract": "iv"}
    for key, tr in row_of.items():
        value = toc_pages.get(key, front.get(key, "") if not toc_pages else toc_pages.get(key, ""))
        set_tc(tcs(tr)[-1], str(value))

    for table, items, found in ((lof_t, R.figures, fig_pages), (lot_t, R.tables, tab_pages)):
        trs = table._tbl.findall(qn("w:tr"))
        proto = trs[1]
        for tr in trs[1:]:
            table._tbl.remove(tr)
        for number, caption in items:
            tr = copy.deepcopy(proto)
            cells = tcs(tr)
            set_tc(cells[0], number); set_tc(cells[1], caption); set_tc(cells[2], str(found.get(number, "")))
            table._tbl.append(tr)

    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None:
        zoom.set(qn("w:percent"), "100")
    doc.save(out)
    front_order = [("toc", "Certificate", "CERTIFICATE"), ("toc", "Declaration", "Declaration"),
                   ("toc", "Acknowledgement", "ACKNOWLEDGEMENT"), ("toc", "Abstract", "ABSTRACT")]
    Path(out).with_suffix(".entries.json").write_text(json.dumps(front_order + R.order, indent=1))
    return out


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
