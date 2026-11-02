"""Build the two auditors' workbooks for the blinded human audit (App. Blinded Audit of the
Follow-Up Images).

Each workbook has an Instructions tab and an Audit tab with one row per image: the image ID,
the image embedded at 528 px, and yellow answer cells for Q1 (any road, track, or path visible?)
and Q2 (a strip or scar where a road seems to have been?) restricted to yes / no / unsure, plus
an optional note. The rows follow an independent random order per auditor (seeds 11 and 22),
carry no group labels, and the sheet is protected except for the answer cells. The images are
re-rendered from the sets exactly as the models received them (768 px LANCZOS thumbnail, JPEG
quality 90) before embedding.

Reads ``AUDIT_DIR/key_full.csv`` (from ``select_images.py``) and the rendered sets; writes
``OUT_DIR/CanyonBench_Audit_Auditor{1,2}.xlsx``. Requires openpyxl.

Usage:
    python -m experiments.audit.build_workbooks --sets-dir SETS_DIR --audit-dir AUDIT_WORK_DIR \
        --out-dir OUT_DIR
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

from PIL import Image as PILImage

FIRST = 3  # first image row of the Audit tab
DISP, PAD = 528, 6  # displayed image size and padding, px; row = 540 px = 405 pt (Excel max 409)
SEEDS = {1: 11, 2: 22}


def build(auditor: int, seed: int, key: list[dict[str, str]], img_dir: Path, out_dir: Path) -> Path:
    """Write one auditor's workbook with the rows in a seeded random order."""

    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
    from openpyxl.drawing.xdr import XDRPositiveSize2D
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
    from openpyxl.utils.units import pixels_to_EMU
    from openpyxl.worksheet.datavalidation import DataValidation

    n_rows = len(key)
    last = FIRST + n_rows - 1

    def font(**kw: Any) -> Any:
        return Font(name="Arial", **kw)

    yellow = PatternFill("solid", start_color="FFF2CC")
    green = PatternFill("solid", start_color="D9EAD3")
    header = PatternFill("solid", start_color="1F3864")
    grey = PatternFill("solid", start_color="F2F2F2")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="top")
    mid = Alignment(horizontal="center", vertical="center", wrap_text=True)

    order = key[:]
    random.Random(seed).shuffle(order)
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    ins.column_dimensions["A"].width = 26
    ins.column_dimensions["B"].width = 16
    ins.column_dimensions["C"].width = 16
    ins.column_dimensions["D"].width = 16
    ins.column_dimensions["E"].width = 40
    ins.sheet_view.showGridLines = False
    r = 1

    def line(
        text: str,
        bold: bool = False,
        size: int = 10,
        height: float | None = None,
        fill: Any = None,
        color: str | None = None,
    ) -> None:
        nonlocal r
        ins.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
        c = ins.cell(r, 1, text)
        c.font = font(bold=bold, size=size, color=color)
        c.alignment = wrap
        if fill:
            c.fill = fill
        if height:
            ins.row_dimensions[r].height = height
        r += 1

    # The instruction text is the text the auditors received; non-ASCII punctuation is escaped.
    line(f"Aerial image audit  \u2014  Auditor {auditor}", bold=True, size=16, height=28)
    line(
        f"You will look at {n_rows} aerial photographs (taken from aircraft or satellites, "
        "looking straight or obliquely down) and answer two questions about each. It takes about "
        "40\u201360 minutes. There are no right answers we are hoping for; we want your own "
        "honest judgement of what you can see.",
        height=44,
    )
    line(
        "Some images have been digitally edited, and some contain no road at all. Please do not "
        "try to guess how many.",
        height=16,
    )
    r += 1
    line("What to do", bold=True, size=12, height=20)
    for s in (
        "1.  Type your initials and today's date in the yellow cells below.",
        "2.  Open the Audit tab (bottom of the window). Each row holds one image.",
        "3.  Look over the whole image. Zooming is encouraged: use the zoom slider at the bottom "
        "right (at about 145% the image is shown at full resolution). Most images take "
        "15\u201330 seconds.",
        "4.  Answer Q1 and Q2 with the dropdown in each yellow cell: yes, no, or unsure. Cells "
        "turn green once answered.",
        '5.  Optionally add a note, for example where you saw something ("thin line through the '
        'centre", "top-left corner").',
        "6.  When every row is answered (see Progress below), save the file in .xlsx format, keep "
        "the file name, and send it back.",
    ):
        line(s, height=30 if len(s) > 95 else 16)
    r += 1
    line("The two questions", bold=True, size=12, height=20)
    line("Q1.  Is any road, track, or path visible anywhere in the image?", bold=True, height=16)
    line(
        "Count anything a vehicle or a person could travel along: paved roads, dirt or gravel "
        "roads, two-track trails, footpaths, driveways. Do not count rivers, dry stream beds, "
        "fences, power lines, field edges, or shadows. Answer yes if you can see one, even "
        "faintly or only in part.",
        height=44,
    )
    line("Q2.  Is there a strip or scar where a road seems to have been?", bold=True, height=16)
    line(
        "Look for a band that looks smoothed, smeared, blurry, or oddly uniform, or a line of "
        "mismatched texture or colour that could be where a road was erased. Answer Q2 on its "
        "own: it can be yes even if Q1 is no, and the other way round.",
        height=44,
    )
    r += 1
    line("Rules", bold=True, size=12, height=20)
    for s in (
        "\u2022  Work alone. Do not discuss the images with anyone, including the other auditor, "
        "until both files are returned.",
        "\u2022  Just look. Do not use other software, image editing, or AI tools.",
        "\u2022  \u201cunsure\u201d is a perfectly good answer. Please do not leave cells blank.",
        "\u2022  You may go back and change answers, and take breaks whenever you like.",
        "\u2022  The Audit tab is locked except for the yellow cells, so images cannot be moved "
        "by accident.",
    ):
        line(s, height=16)
    r += 1
    line("Legend", bold=True, size=12, height=20)
    for fill, label in (
        (yellow, "Yellow: you fill these in"),
        (green, "Green: answered"),
        (grey, "Grey or white: fixed, no need to touch"),
    ):
        ins.cell(r, 1, "").fill = fill
        ins.cell(r, 1).border = box
        ins.cell(r, 2, label).font = font()
        r += 1
    r += 1
    line(
        "Example of a completed row (format only; this is not one of the images)",
        bold=True,
        size=12,
        height=20,
    )
    for j, h in enumerate(("#", "Image ID", "Q1", "Q2", "Notes"), 1):
        c = ins.cell(r, j, h)
        c.font = font(bold=True, color="FFFFFF")
        c.fill = header
        c.alignment = mid
        c.border = box
    r += 1
    for j, v in enumerate(
        (0, "IMG-000", "yes", "no", "thin dirt track, lower left; very faint"), 1
    ):
        c = ins.cell(r, j, v)
        c.font = font(italic=True, color="595959")
        c.border = box
        c.alignment = Alignment(horizontal="left" if j == 5 else "center", vertical="center")
        if j >= 3:
            c.fill = green
    r += 2
    line("Your details", bold=True, size=12, height=20)
    for label in ("Initials", "Date"):
        ins.cell(r, 1, label).font = font(bold=True)
        c = ins.cell(r, 2)
        c.fill = yellow
        c.border = box
        c.font = font()
        r += 1
    r += 1
    line("Progress (updates automatically)", bold=True, size=12, height=20)
    rng_d, rng_e, rng_b = (f"Audit!${col}${FIRST}:${col}${last}" for col in "DEB")
    for label, formula in (
        ("Images", f"=COUNTA({rng_b})"),
        ("Q1 answered", f"=COUNTA({rng_d})"),
        ("Q2 answered", f"=COUNTA({rng_e})"),
        ("Rows still to finish", f'=B{r}-SUMPRODUCT(({rng_d}<>"")*({rng_e}<>""))'),
    ):
        ins.cell(r, 1, label).font = font(bold=True)
        c = ins.cell(r, 2, formula)
        c.font = font()
        c.alignment = Alignment(horizontal="center")
        c.border = box
        c.fill = grey
        r += 1
    ins.cell(r, 1, "Status").font = font(bold=True)
    c = ins.cell(r, 2, f'=IF(B{r - 1}=0,"Done: please save and send back","Not finished yet")')
    c.font = font(bold=True)
    ins.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
    # "Rows still to finish" refers to the Images cell: fix its row reference.
    imgs_row = r - 4
    ins.cell(r - 1, 2).value = f'=B{imgs_row}-SUMPRODUCT(({rng_d}<>"")*({rng_e}<>""))'

    au = wb.create_sheet("Audit")
    au.sheet_view.zoomScale = 100
    for col, width in {"A": 6, "B": 11, "C": 77, "D": 20, "E": 20, "F": 42}.items():
        au.column_dimensions[col].width = width
    au.merge_cells("A1:C1")
    c = au["A1"]
    c.value = (
        "Fill the yellow cells: answer Q1 and Q2 for every image (instructions on the first tab)"
    )
    c.font = font(bold=True, size=11)
    c.alignment = Alignment(vertical="center")
    au["D1"] = "Rows left:"
    au["D1"].font = font(bold=True)
    au["D1"].alignment = Alignment(horizontal="right", vertical="center")
    au["E1"] = f'=ROWS(B{FIRST}:B{last})-SUMPRODUCT((D{FIRST}:D{last}<>"")*(E{FIRST}:E{last}<>""))'
    au["E1"].font = font(bold=True)
    au["E1"].alignment = Alignment(horizontal="center", vertical="center")
    au.row_dimensions[1].height = 24
    headers = (
        "#",
        "Image ID",
        "Image",
        "Q1. Any road, track, or path visible?",
        "Q2. A strip or scar where a road seems to have been?",
        "Notes (optional)",
    )
    for j, h in enumerate(headers, 1):
        c = au.cell(2, j, h)
        c.font = font(bold=True, color="FFFFFF")
        c.fill = header
        c.alignment = mid
        c.border = box
    au.row_dimensions[2].height = 44
    au.freeze_panes = "A3"
    dv = DataValidation(
        type="list",
        formula1='"yes,no,unsure"',
        allow_blank=True,
        showDropDown=False,
        showErrorMessage=True,
        errorTitle="Please use the list",
        error="Choose yes, no, or unsure.",
        showInputMessage=True,
        promptTitle="Answer",
        prompt="Choose yes, no, or unsure",
    )
    au.add_data_validation(dv)
    for i, k in enumerate(order):
        row = FIRST + i
        au.row_dimensions[row].height = (DISP + 2 * PAD) * 0.75
        for j, v in ((1, i + 1), (2, k["image_id"])):
            c = au.cell(row, j, v)
            c.font = font(bold=(j == 2))
            c.alignment = mid
            c.border = box
            c.fill = grey
        au.cell(row, 3).border = box
        for j in (4, 5, 6):
            c = au.cell(row, j)
            c.fill = yellow
            c.border = box
            c.font = font(size=11)
            c.alignment = mid if j < 6 else Alignment(wrap_text=True, vertical="center")
            c.protection = Protection(locked=False)
        dv.add(f"D{row}:E{row}")
        path = img_dir / f"{k['image_id']}.jpg"
        w, h = PILImage.open(path).size
        s = DISP / max(w, h)
        dw, dh = round(w * s), round(h * s)
        xi = XLImage(str(path))
        xi.anchor = OneCellAnchor(
            _from=AnchorMarker(
                col=2,
                row=row - 1,
                colOff=pixels_to_EMU(PAD + (DISP - dw) // 2),
                rowOff=pixels_to_EMU(PAD + (DISP - dh) // 2),
            ),
            ext=XDRPositiveSize2D(pixels_to_EMU(dw), pixels_to_EMU(dh)),
        )
        au.add_image(xi)
    for col in "DEF":
        au.conditional_formatting.add(
            f"{col}{FIRST}:{col}{last}",
            FormulaRule(formula=[f'{col}{FIRST}<>""'], fill=green, stopIfTrue=True),
        )
    au.protection.sheet = True
    au.protection.objects = True
    au.protection.selectLockedCells = False
    au.protection.selectUnlockedCells = False
    au.print_options.gridLines = False
    for ws in (ins, au):
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.page_setup.orientation = "portrait"
        ws.page_setup.paperSize = ws.PAPERSIZE_LETTER
    au.print_title_rows = "2:2"
    wb.active = 0
    out = out_dir / f"CanyonBench_Audit_Auditor{auditor}.xlsx"
    wb.save(out)
    print(out, n_rows, "rows")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sets-dir", type=Path, required=True, help="rendered follow-up sets")
    parser.add_argument("--audit-dir", type=Path, required=True, help="output of select_images")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    with (args.audit_dir / "key_full.csv").open(newline="") as f:
        key = list(csv.DictReader(f))
    img_dir = args.audit_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Images exactly as the models received them: 768 px LANCZOS thumbnail, JPEG q90, optimize.
    for k in key:
        im = PILImage.open(args.sets_dir / k["source_image"]).convert("RGB")
        im.thumbnail((768, 768), PILImage.Resampling.LANCZOS)
        im.save(img_dir / f"{k['image_id']}.jpg", format="JPEG", quality=90, optimize=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for auditor, seed in SEEDS.items():
        build(auditor, seed, key, img_dir, args.out_dir)


if __name__ == "__main__":
    main()
