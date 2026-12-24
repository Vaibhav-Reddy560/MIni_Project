import random

from ontime.timetable import evaluate, parse, synth
from ontime.timetable.grid import Cell, Grid


def _exact_grid(structure):
    """The drawn grid with each cell's own text: parsing tested without OCR."""
    rows, columns = structure["rows"], structure["columns"]
    cells = []
    covered = set()
    for c in structure["cells"]:
        cell = Cell(c["rows"][0], c["rows"][1], c["cols"][0], c["cols"][1], c["bbox"], override=c["text"], override_conf=95.0)
        cells.append(cell)
        for r in range(cell.r0, cell.r1 + 1):
            for k in range(cell.c0, cell.c1 + 1):
                covered.add((r, k))
    for r, row in enumerate(rows):
        for k, col in enumerate(columns):
            if (r, k) not in covered:
                cells.append(Cell(r, r, k, k, [col[0], row[1], col[2], row[3]], override="", override_conf=95.0))
    return Grid(rows, columns, structure["header_rows"], cells)


def test_parsing_recovers_every_drawn_session():
    for seed in range(25):
        rng = random.Random(seed)
        tt = synth.random_timetable(rng)
        style = synth.random_style(rng, synth.TRAIN_FONTS)
        _, structure = synth.render(tt, style, rng)
        result = parse.parse(_exact_grid(structure))
        counts = evaluate.match(result["sessions"], tt.sessions())
        assert counts["full_tp"] == counts["gold"] == counts["predicted"], (seed, style.time_format, style.transposed, result["problems"])


def test_real_schedule_round_trip():
    sessions = [{"weekday": 2, "start": 675, "end": 730, "subject": "RMD", "room": None},
                {"weekday": 2, "start": 730, "end": 840, "subject": "DAV lab", "room": "MEL-LAB3"},
                {"weekday": 3, "start": 675, "end": 730, "subject": "RMD", "room": None},
                {"weekday": 3, "start": 895, "end": 950, "subject": "SML", "room": "MEL-CR3"}]
    tt = synth.from_sessions(sessions)
    assert sorted((s["weekday"], s["start"], s["end"]) for s in tt.sessions()) == sorted((s["weekday"], s["start"], s["end"]) for s in sessions)


def test_weekday_and_time_reading():
    assert parse.weekday("MON") == 2 and parse.weekday("Thursday") == 5 and parse.weekday("THU") == 5
    assert parse.times("9:00 AM -\n9:55 AM") == [540, 595]
    assert parse.times("2.00 - 2.55") == [120, 175]                 # afternoon is fixed later
    assert parse.is_break("S\nH\nO\nR\nT\nB\nR\nE\nA\nK")
    assert parse.split_cell("Deep Learning\nCR-3") == ("Deep Learning", "CR-3")


def test_match_counts_fuzzy_subjects():
    gold = [{"weekday": 2, "start": 540, "end": 595, "subject": "Compiler Design", "room": "CR-2"}]
    near = [{"weekday": 2, "start": 540, "end": 595, "subject": "Compiler Desgin", "room": "CR-2"}]
    wrong = [{"weekday": 2, "start": 540, "end": 595, "subject": "Networks", "room": None}]
    assert evaluate.match(near, gold)["full_tp"] == 1
    assert evaluate.match(wrong, gold)["full_tp"] == 0 and evaluate.match(wrong, gold)["slot_tp"] == 1


def _ruled_table(merge_lab=True, rule_inside=True):
    """A 4-row, 5-column table drawn with lines; row 2's cells 2-3 merged (a lab) when asked."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (620, 300), "white")
    pen = ImageDraw.Draw(image)
    xs, ys = [10, 130, 250, 370, 490, 610], [10, 80, 150, 220, 290]
    for y in ys:
        pen.line([(xs[0], y), (xs[-1], y)], fill="black", width=2)
    for i, x in enumerate(xs):
        if not rule_inside and 0 < i < len(xs) - 1:
            continue
        for r, (y0, y1) in enumerate(zip(ys, ys[1:])):
            if merge_lab and r == 2 and x == xs[3]:
                continue                      # no line inside the lab: one cell across two columns
            pen.line([(x, y0), (x, y1)], fill="black", width=2)
    return image


def test_a_ruled_tables_grid_comes_from_its_lines():
    from ontime.timetable import lines

    found = lines.ruled_grid(_ruled_table())
    assert found is not None and len(found["row"]) == 4 and len(found["column"]) == 5
    (box, _), = found["spanning"]
    assert abs(box[0] - 250) < 6 and abs(box[2] - 490) < 6         # the lab: columns 2 and 3 of row 2


def test_a_table_ruled_only_outside_is_left_to_the_model():
    from ontime.timetable import lines

    assert lines.ruled_grid(_ruled_table(rule_inside=False)) is None


def test_electives_and_places_split_out_of_a_cell():
    from ontime.timetable import parse

    assert parse.split_electives("KDD: MEL-CR-01 | MEL-CR-02\nIOT : MEL-CR-506\nITSMF: MBA-CR1") == [
        ("KDD", "MEL-CR-01, MEL-CR-02"), ("IOT", "MEL-CR-506"), ("ITSMF", "MBA-CR1")]
    assert parse.split_cell("PHY. LAB\n[PhysicsDept, Building\nNo. 19]") == ("PHY. LAB", "PhysicsDept, Building No. 19")
    assert parse.split_cell("DAV(P)\nMEL-LAB3\n(Prof. NM, Prof. RV)") == ("DAV lab", "MEL-LAB3")


def test_one_off_misspellings_are_snapped_but_numbers_never_change():
    week = [{"subject": "Compiler Design", "room": "MEL-CR-506"} for _ in range(3)]
    week += [{"subject": "Compiler Desgin", "room": "MEL-CR-508"}]
    week += [{"subject": "Operating Systems", "room": "Room 109"} for _ in range(3)]
    week += [{"subject": "Operating Systems 1", "room": "Room 10g"}]
    fixed = parse.consensus([dict(s) for s in week])
    assert fixed[3]["subject"] == "Compiler Design"       # a misread letter is snapped to the usual spelling
    assert fixed[3]["room"] == "MEL-CR-508"               # a different digit is a different room
    assert fixed[-1]["subject"] == "Operating Systems"    # a stray digit (a ruling line read as 1) goes
    assert fixed[-1]["room"] == "Room 109"                # a letter read for a digit is still corrected
