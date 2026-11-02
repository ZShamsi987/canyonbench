"""Export the returned audit workbooks to the published files (App. Blinded Audit of the Follow-Up
Images).

The completed workbooks are not published, because their document properties and sheets can
carry personal details. This script reads them with ``zipfile`` and the standard XML parser (no
openpyxl) and writes what the analysis needs:

* ``images/<image id>.<ext>``: the 128 embedded audit images, byte for byte. These are the
  768 px JPEGs exactly as the models received them. Each image is located through its drawing
  anchor: the anchor's row holds the image ID in column B. The script checks that every
  workbook embeds the same bytes for every image ID.
* ``responses.csv``: one row per auditor and image with the sheet position (each auditor saw
  an independent random order), the image ID, the answers to Q1 and Q2, and the optional note.
  The Instructions sheet (which held the auditor's initials) is not read.

Usage:
    python -m experiments.audit.export_workbooks AUDITOR1.xlsx AUDITOR2.xlsx \
        --out-dir ../canyonbench-data/audit
"""

from __future__ import annotations

import argparse
import csv
import posixpath
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}
SHEET = "Audit"
FIRST_ROW = 3  # rows 1-2 hold the banner and the column headers
COLUMNS = {"A": "position", "B": "image_id", "D": "q1", "E": "q2", "F": "notes"}


def _xml(z: zipfile.ZipFile, name: str) -> ElementTree.Element:
    return ElementTree.fromstring(z.read(name))


def _rels(z: zipfile.ZipFile, part: str) -> dict[str, str]:
    """Relationship ID -> target part (resolved against ``part``'s folder)."""

    folder, name = posixpath.split(part)
    root = _xml(z, posixpath.join(folder, "_rels", name + ".rels"))
    out = {}
    for rel in root.findall("pr:Relationship", NS):
        target = rel.attrib["Target"]
        if target.startswith("/"):
            out[rel.attrib["Id"]] = target.lstrip("/")
        else:
            out[rel.attrib["Id"]] = posixpath.normpath(posixpath.join(folder, target))
    return out


def read_workbook(path: Path) -> tuple[list[dict[str, str]], dict[str, tuple[str, bytes]]]:
    """Rows of the Audit sheet and, per image ID, (media file name, image bytes)."""

    with zipfile.ZipFile(path) as z:
        shared = [
            "".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
            for si in _xml(z, "xl/sharedStrings.xml").findall("m:si", NS)
        ]
        workbook_rels = _rels(z, "xl/workbook.xml")
        sheet_rid = next(
            s.attrib[f"{{{NS['r']}}}id"]
            for s in _xml(z, "xl/workbook.xml").iter(f"{{{NS['m']}}}sheet")
            if s.attrib["name"] == SHEET
        )
        sheet_part = workbook_rels[sheet_rid]
        sheet = _xml(z, sheet_part)

        cells: dict[str, str] = {}
        for c in sheet.iter(f"{{{NS['m']}}}c"):
            kind = c.attrib.get("t")
            if kind == "inlineStr":
                cells[c.attrib["r"]] = "".join(t.text or "" for t in c.iter(f"{{{NS['m']}}}t"))
                continue
            v = c.find("m:v", NS)
            if v is not None and v.text is not None:
                cells[c.attrib["r"]] = shared[int(v.text)] if kind == "s" else v.text

        rows = []
        row = FIRST_ROW
        while f"B{row}" in cells:
            rows.append({name: cells.get(f"{col}{row}", "") for col, name in COLUMNS.items()})
            row += 1

        drawing_rid = sheet.find("m:drawing", NS)
        assert drawing_rid is not None, f"{path}: the Audit sheet has no drawing"
        drawing_part = _rels(z, sheet_part)[drawing_rid.attrib[f"{{{NS['r']}}}id"]]
        drawing_rels = _rels(z, drawing_part)
        images: dict[str, tuple[str, bytes]] = {}
        for anchor in _xml(z, drawing_part):
            start = anchor.find("xdr:from/xdr:row", NS)
            blip = anchor.find(".//a:blip", NS)
            if start is None or blip is None or start.text is None:
                continue
            media = drawing_rels[blip.attrib[f"{{{NS['r']}}}embed"]]
            image_id = cells[f"B{int(start.text) + 1}"]  # anchor rows are zero-based
            images[image_id] = (posixpath.basename(media), z.read(media))
    return rows, images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workbooks", type=Path, nargs="+", help="returned workbooks, auditor order")
    parser.add_argument("--out-dir", type=Path, required=True, help="the data root's audit/")
    args = parser.parse_args()

    records = []
    reference: dict[str, tuple[str, bytes]] | None = None
    for auditor, path in enumerate(args.workbooks, 1):
        rows, images = read_workbook(path)
        ids = [r["image_id"] for r in rows]
        assert len(ids) == len(set(ids)) == len(images), f"{path}: rows and images disagree"
        assert all(re.fullmatch(r"IMG-\d{3}", i) for i in ids), f"{path}: unexpected image IDs"
        if reference is None:
            reference = images
        else:
            assert {i: b for i, (_, b) in images.items()} == {
                i: b for i, (_, b) in reference.items()
            }, f"{path}: embedded images differ from the first workbook"
        for r in rows:
            records.append(
                {
                    "auditor": auditor,
                    "position": int(float(r["position"])),
                    "image_id": r["image_id"],
                    "q1": r["q1"],
                    "q2": r["q2"],
                    "notes": r["notes"],
                }
            )
    assert reference is not None

    image_dir = args.out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for image_id, (name, data) in sorted(reference.items()):
        (image_dir / f"{image_id}{Path(name).suffix.lower()}").write_bytes(data)
    with (args.out_dir / "responses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(reference)} images -> {image_dir}; {len(records)} answers -> responses.csv")


if __name__ == "__main__":
    main()
