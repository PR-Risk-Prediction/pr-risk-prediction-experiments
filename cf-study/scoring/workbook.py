"""One workbook (.xlsx) of a scoring run's tables, for Google Sheets: one tab per table, one plain style.

    <python with openpyxl> scoring/workbook.py scoring/<name>.sheet.toml       from cf-study/

The sheet file names the score folder that `cfstudy score` wrote, the output file, a source note and the
tabs: a Read me tab of labelled rows and a methods table, then one tab per CSV (or several CSVs one under
another), each with a title and the finding it shows. Upload the .xlsx to Google Drive, converted to a
Google Sheet. Needs openpyxl, which the tooling environment does not have (PR_Risk_Main's .venv does).
"""

from __future__ import annotations

import csv
import sys
import tomllib
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

STUDY = Path(__file__).resolve().parents[1]
FONT = "Arial"
HEADER = PatternFill("solid", fgColor="EFEFEF")
RULE = Border(bottom=Side(style="thin", color="BFBFBF"))
TOP = Alignment(vertical="top")
WRAP = Alignment(vertical="top", wrap_text=True)


def value(text: str):
    """A CSV cell as a number when it reads as one, else as text."""
    if text == "":
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_csv(path: Path) -> list[list]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return [rows[0]] + [[value(cell) for cell in row] for row in rows[1:]]


def put(ws, row: int, column: int, item, bold=False, size=10, wrap=False):
    cell = ws.cell(row, column, item)
    cell.font = Font(name=FONT, size=size, bold=bold)
    cell.alignment = WRAP if wrap else TOP
    return cell


def heading(ws, title: str, finding: str | None) -> int:
    put(ws, 1, 1, title, bold=True, size=12)
    if finding:
        put(ws, 2, 1, finding)
    return 4


def table(ws, top: int, rows: list[list], wrap: set[str], note: str | None, caption: str | None = None) -> int:
    """A table from row top (under its caption, if any). Returns the first free row after a gap."""
    if caption:
        put(ws, top, 1, caption, bold=True)
        top += 1
    for c, name in enumerate(rows[0], 1):
        cell = put(ws, top, c, name, bold=True, wrap=True)
        cell.fill, cell.border = HEADER, RULE
    if note:
        ws.cell(top, 1).comment = Comment(note, "cf-study")
    for r, row in enumerate(rows[1:], top + 1):
        for c, item in enumerate(row, 1):
            put(ws, r, c, item, wrap=rows[0][c - 1] in wrap)
    return top + len(rows) + 1


def widths(ws, first_row: int, wrapped: set[int]) -> None:
    """Columns as wide as their values (headers wrap), wrapped text columns wider."""
    longest: dict[int, int] = {}
    for row in ws.iter_rows(min_row=first_row):
        for cell in row:
            if cell.value is not None and not cell.font.bold:       # headers and captions wrap instead
                longest[cell.column] = max(longest.get(cell.column, 0), len(str(cell.value)))
    for column in range(1, ws.max_column + 1):
        width = 60 if column in wrapped else min(max(longest.get(column, 0) + 2, 12), 40)
        ws.column_dimensions[get_column_letter(column)].width = width


def build(sheet_file: Path) -> Path:
    spec = tomllib.loads(sheet_file.read_text(encoding="utf-8"))
    scores = STUDY / spec["scores"]
    book = Workbook()
    readme = book.active
    readme.title = "Read me"
    row = heading(readme, spec["readme"]["title"], None) - 1
    for label, text in spec["readme"]["rows"]:
        put(readme, row, 1, label, bold=True)
        put(readme, row, 2, text, wrap=True)
        row += 1
    summary = read_csv(scores / "summary.csv")
    keep = [summary[0].index(name) for name in spec["readme"]["methods"]]
    methods = [[line[i] for i in keep] for line in summary]
    table(readme, row + 1, methods, {"note"}, spec.get("source"), caption="Methods")
    readme.column_dimensions["A"].width = 22
    readme.column_dimensions["B"].width = 90
    readme.column_dimensions["C"].width = 70
    for tab in spec["tabs"]:
        ws = book.create_sheet(tab["name"])
        top = heading(ws, tab["title"], tab.get("finding"))
        wrap = set(tab.get("wrap", []))
        files = tab["tables"]
        for entry in files:
            name, caption = (entry, None) if isinstance(entry, str) else (entry["file"], entry.get("caption"))
            note = f"{spec['source']} File: {spec['scores']}/{name}." if spec.get("source") else None
            top = table(ws, top, read_csv(scores / name), wrap, note, caption if len(files) > 1 else None)
        header_row = 4 + (len(files) > 1)
        if len(files) == 1:
            ws.freeze_panes = ws.cell(header_row + 1, 2)
        first = read_csv(scores / (files[0] if isinstance(files[0], str) else files[0]["file"]))[0]
        widths(ws, header_row, {i for i, name in enumerate(first, 1) if name in wrap})
    out = STUDY / spec["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    book.save(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(build(Path(sys.argv[1])))
