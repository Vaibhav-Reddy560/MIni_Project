"""Screenshots of the demo's pages for the report and slides, rendered from the same HTML the
demo shows (headless Chrome, no server needed).

    OMP_NUM_THREADS=1 .venv/bin/python docs/build/screens.py OUT_DIR [WEEK_START]

The week uses the sample inbox and the mail page a made-up mail, so no real mail is shown."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageChops  # noqa: E402

from ontime import demo  # noqa: E402
from ontime.ui import components as ui  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
ARRIVE = "2026-12-28 09:00"      # a college morning (the day of Review 2), not whatever day the figures are made
PAGE = ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css} body{{margin:0;background:#0b0d0e;"
        "padding:14px;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text',system-ui,'Helvetica Neue',"
        "sans-serif;color:#E8F0ED}}</style></head><body>{body}</body></html>")

EXAMPLE_MAIL = dict(
    sender="Dept. of Machine Learning", address="office@college.example",
    subject="CIE-2 for Deep Learning on Monday",
    body="Dear students, CIE-2 for Deep Learning will be held on Monday, 4 January at 10:00 AM in CR-301. "
         "Bring your ID card. Syllabus: Units 3 and 4.",
    received="2026-12-28 09:15")


def shoot(html: str, out: Path, width: int = 1100) -> Path:
    page = out.with_suffix(".html")
    page.write_text(PAGE.format(css=ui.CSS, body=html))
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={width},2400", f"--screenshot={out}", page.as_uri()],
                   check=True, capture_output=True)
    image = Image.open(out).convert("RGB")
    background = Image.new("RGB", image.size, image.getpixel((2, image.size[1] - 2)))
    box = ImageChops.difference(image, background).point(lambda v: 255 if v > 12 else 0).getbbox()
    if box:
        left, top, right, bottom = box
        image = image.crop((max(left - 20, 0), max(top - 20, 0), min(right + 20, image.size[0]),
                            min(bottom + 30, image.size[1])))
    image.save(out)
    page.unlink()
    return out


def first_days(html: str, days: int = 2) -> str:
    """The week page cut after its first few days, so the figure stays readable."""
    marker, cut = '<div class="po-section">', -1
    for _ in range(days + 1):
        cut = html.find(marker, cut + 1)
        if cut < 0:
            return html
    return html[:cut]


def without_stops(html: str) -> str:
    """The travel page without its part-by-part section: the stops on the way would show
    roughly where home is, and these figures are published."""
    start = html.find("part by part")
    if start < 0:
        return html
    start = html.rfind('<div class="po-section">', 0, start)
    end = html.find('<details class="po-more"', start)
    return html[:start] + (html[end:] if end > 0 else "")


def main(out_dir: str, week_start: str = "2026-12-14") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shoot(demo.results_html(), out / "results.png")
    shoot(first_days(demo.week(week_start, "Sample inbox")), out / "week.png")
    shoot(demo.try_one_mail(**EXAMPLE_MAIL), out / "mail.png", width=900)
    overlay, summary, _ = demo.read_timetable(Image.open(ROOT / "data/raw/timetable_photos/bmsce_5e_scan.jpg"), False)
    if overlay is not None:
        (overlay if isinstance(overlay, Image.Image) else Image.fromarray(overlay)).convert("RGB").save(out / "timetable_overlay.png")
    shoot(summary, out / "timetable_summary.png", width=900)
    demo.destinations()
    page, _, _ = demo.ways("College", "Home", ARRIVE, "")
    shoot(without_stops(page), out / "ways.png", width=900)
    print("saved to", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
