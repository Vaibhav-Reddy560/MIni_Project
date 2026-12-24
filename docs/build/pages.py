"""Finds the page each heading, figure and table of the final report landed on, for its contents lists.

    python docs/build/pages.py REPORT.pdf REPORT.entries.json PAGES.json

REPORT.pdf is a PDF of a first build (exported from Pages or Word); the entries file is written by
final_report.py. Front matter is numbered in roman from the certificate, chapters in arabic from Chapter 1.
Needs pdftotext (poppler)."""
from __future__ import annotations

import json
import re
import subprocess
import sys


def roman(n: int) -> str:
    out = ""
    for value, letters in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + letters, n - value
    return out


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def page_lines(pdf: str) -> list[list[str]]:
    text = subprocess.run(["pdftotext", "-enc", "UTF-8", pdf, "-"], check=True, capture_output=True, text=True).stdout
    return [[norm(line) for line in page.splitlines() if line.strip()] for page in text.split("\f")]


def find(pages: list[list[str]], entries: list, ) -> dict:
    found = {"toc": {}, "fig": {}, "tab": {}}
    cursor, certificate, chapter_one = 0, None, None
    for kind, key, text in entries:
        target = norm(text)[:40]
        for i in range(cursor, len(pages)):
            if any(line.startswith(target) for line in pages[i]):
                cursor = i
                break
        else:
            print(f"not found: {kind} {key} {text!r}", file=sys.stderr)
            continue
        if key == "Certificate":
            certificate = cursor
        if kind == "toc" and key == "1":
            chapter_one = cursor
        if chapter_one is None:
            found[kind][key] = roman(cursor - certificate + 1) if certificate is not None else ""
        else:
            found[kind][key] = cursor - chapter_one + 1
    return found


if __name__ == "__main__":
    pdf, entries_path, out = sys.argv[1:4]
    result = find(page_lines(pdf), json.load(open(entries_path)))
    json.dump(result, open(out, "w"), indent=1)
    print(f"{len(result['toc'])} headings, {len(result['fig'])} figures, {len(result['tab'])} tables")
