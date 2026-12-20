"""The look of the model study's workbooks: the team's journal sheet. Plain titles, gridlines, bordered tables with
a tinted header row, pills for statuses, yellow rows for what matters, solid data bars.

The palette and pills are the ones of PR_Risk_Main's study/export_workbook.py (the Stage 1 workbook), copied so this
area stays independent of PR_Risk_Main's study code. Runs in PR_Risk_Main's environment (openpyxl).
"""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

from openpyxl.formatting.rule import DataBarRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

FONT, INK, MUTED, EDGE = "Arial", "2B3440", "697584", "000000"
HIGHLIGHT = "FFF2CC"
THEMES = {"green": ("38761D", "B6D7A8", "6AA84F"), "blue": ("0B5394", "9FC5E8", "3D85C6"),
          "purple": ("5B3F99", "B4A7D6", "8E7CC3"), "teal": ("1F6F6A", "A8DAD3", "2E9E94")}
PILLS = {"green": ("D9EAD3", "274E13"), "amber": ("FCE5CD", "B45F06"), "red": ("F4CCCC", "990000"),
         "gray": ("EFEFEF", "434343"), "blue": ("CFE2F3", "0B5394"), "purple": ("D9D2E9", "4C2F8F")}
THIN = Side(style="thin", color=EDGE)
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
X14 = "http://schemas.microsoft.com/office/spreadsheetml/2009/9/main"
XM = "http://schemas.microsoft.com/office/excel/2006/main"


def font(color=INK, size=10, bold=False, italic=False):
    return Font(name=FONT, size=size, bold=bold, italic=italic, color=color)


def solid(color):
    return PatternFill("solid", fgColor=color)


class Sheet:
    """One tab: a colour theme, column widths, and cells written in the journal sheet's look."""

    def __init__(self, wb, title, theme, widths):
        self.ws = wb.create_sheet(title)
        self.accent, self.head_fill, tab = THEMES[theme]
        self.ws.sheet_properties.tabColor = tab
        for i, w in enumerate(widths, 1):
            self.ws.column_dimensions[get_column_letter(i)].width = w

    def title(self, text, note):
        ws = self.ws
        ws["A1"] = text
        ws["A1"].font = font(INK, 14, bold=True)
        ws.row_dimensions[1].height = 24
        ws["A2"] = note
        ws["A2"].font = font(MUTED, 9, italic=True)

    def header(self, row, names, filtered=False, col=1):
        """A filtered header leaves room at the bottom for the filter buttons."""
        align = Alignment(horizontal="center", vertical="top", wrap_text=True) if filtered else CENTER
        for j, name in enumerate(names, col):
            c = self.ws.cell(row=row, column=j, value=name)
            c.font, c.fill, c.border, c.alignment = font(INK, bold=True), solid(self.head_fill), BOX, align
        self.ws.row_dimensions[row].height = 46 if filtered else 30

    def put(self, row, col, value, fmt=None, wrap=False, bold=False, center=False):
        c = self.ws.cell(row=row, column=col, value=value)
        c.font, c.border = font(INK, bold=bold), BOX
        c.alignment = CENTER if center else (WRAP if wrap else Alignment(vertical="top"))
        if fmt:
            c.number_format = fmt
        return c

    def pill(self, row, col, value, kind):
        c = self.put(row, col, value)
        fill, color = PILLS[kind]
        c.fill, c.font, c.alignment = solid(fill), font(color, 9, bold=True), CENTER
        return c

    def section(self, row, text, col=1):
        self.ws.cell(row=row, column=col, value=text).font = font(self.accent, 11, bold=True)

    def remark(self, row, col, text):
        """Small muted text outside a table."""
        self.ws.cell(row=row, column=col, value=text).font = font(MUTED, 9, italic=True)

    def live_pills(self, col, first, last, words, dropdown=True):
        """Colour a column's cells by their word, so a pill follows the cell when someone changes it or a formula
        does. words: {word: pill colour}. With a dropdown, only these words can be picked."""
        ref = f"{get_column_letter(col)}{first}:{get_column_letter(col)}{last}"
        if dropdown:
            dv = DataValidation(type="list", formula1=f'"{",".join(words)}"', allow_blank=True)
            self.ws.add_data_validation(dv)
            dv.add(ref)
        for word, kind in words.items():
            fill, color = PILLS[kind]
            self.ws.conditional_formatting.add(ref, FormulaRule(
                formula=[f'{get_column_letter(col)}{first}="{word}"'], stopIfTrue=True,
                fill=PatternFill(start_color=fill, end_color=fill, fill_type="solid"),
                font=Font(color=color, bold=True)))

    def auc_bars(self, col, first, last):
        ref = f"{get_column_letter(col)}{first}:{get_column_letter(col)}{last}"
        self.ws.conditional_formatting.add(ref, DataBarRule(start_type="num", start_value=0.5, end_type="num",
                                                            end_value=0.75, color="9FC5E8"))


def solid_data_bars(path: Path) -> None:
    """Solid data bars instead of Excel 2007's gradient ones (the Excel 2010 extension), as the Stage 1 workbook."""
    tmp = path.with_name(path.stem + "_tmp" + path.suffix)
    count = 0
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith("xl/worksheets/") and b'type="dataBar"' in data:
                xml, rules = data.decode("utf-8"), []

                def block(m, rules=rules):
                    sqref = m.group(1)

                    def rule(mr):
                        nonlocal count
                        count += 1
                        gid = f"{{00DA7ABA-0000-4000-8000-{count:012X}}}"
                        rules.append((gid, sqref, re.findall(r'<cfvo type="(\w+)"(?: val="([^"]*)")?\s*/>',
                                                             mr.group(0))))
                        return mr.group(0).replace(
                            "</cfRule>", f'<extLst><ext uri="{{B025F937-C7B1-47D3-B67F-A62EFF666E3E}}" '
                                         f'xmlns:x14="{X14}"><x14:id>{gid}</x14:id></ext></extLst></cfRule>')

                    body = re.sub(r'<cfRule type="dataBar".*?</cfRule>', rule, m.group(2), flags=re.S)
                    return f'<conditionalFormatting sqref="{sqref}">{body}</conditionalFormatting>'

                xml = re.sub(r'<conditionalFormatting sqref="([^"]+)">(.*?)</conditionalFormatting>', block, xml,
                             flags=re.S)
                parts = []
                for gid, sqref, cfvos in rules:
                    ends = "".join(f'<x14:cfvo type="{t}"><xm:f>{v}</xm:f></x14:cfvo>' if v else
                                   f'<x14:cfvo type="{t}"/>' for t, v in cfvos)
                    parts.append(f'<x14:conditionalFormatting xmlns:xm="{XM}"><x14:cfRule type="dataBar" id="{gid}">'
                                 f'<x14:dataBar minLength="0" maxLength="100" gradient="0">{ends}'
                                 '<x14:negativeFillColor rgb="FFFF0000"/><x14:axisColor rgb="FF000000"/>'
                                 f'</x14:dataBar></x14:cfRule><xm:sqref>{sqref}</xm:sqref></x14:conditionalFormatting>')
                xml = xml.replace("</worksheet>", f'<extLst><ext uri="{{78C0D931-6437-407d-A8EE-F0AAD7539E65}}" '
                                                  f'xmlns:x14="{X14}"><x14:conditionalFormattings>{"".join(parts)}'
                                                  '</x14:conditionalFormattings></ext></extLst></worksheet>')
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    os.replace(tmp, path)
