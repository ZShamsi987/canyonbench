"""Blur-test images for the 41 audit-clean road-free images (Sec. 7; App. What the Models Cite
on Road-Free Images, Table blurtest).

Question: is a "yes" on a road-free image carried by the elongated features the models cite
(dry washes, ridges, tonal edges), or by the scene as a whole? For each image, the union of the
cells the four proprietary models cited with "yes" in the follow-up run is blurred, and, as a
position-matched control, the same number of uncited cells at the closest distance from the
image centre (ties broken at random, seed 11). Blurring (Gaussian, sigma 16 px at 768 px,
feathered by 4 px) removes linear structure but keeps tone and colour. The unedited image is
queried again too, so all three conditions share one encoding: the audited 768 px JPEG,
re-encoded by the query protocol.

Reads ``audit/key.csv``, ``audit/responses.csv``, ``audit/images/`` and
``predictions/core/``. Writes SETS_DIR/context/<image id>/<condition>.png and
SETS_DIR/context_manifest.json (published as followup/manifests/context_blur.json) for
``query_models.py --sets context``.

Usage:
    python -m experiments.followup.build_context_blur_sets SETS_DIR --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from experiments.analysis.bands_indexing_context import (
    answers_on_audited,
    audit_clean_images,
    audit_condition,
    audit_image_path,
    neutral_rows,
)
from experiments.common import (
    GRID,
    PROPRIETARY,
    add_data_root_argument,
    layout_from_args,
    parse_cells,
)

SIGMA, FEATHER = 16.0, 4.0
Cell = tuple[int, int]


def blur_cells(im: np.ndarray, cells: list[Cell]) -> np.ndarray:
    """Blend in a Gaussian-blurred copy of the image over the given grid cells."""

    h, w = im.shape[:2]
    mask = np.zeros((h, w), float)
    for i, j in cells:
        mask[i * h // GRID : (i + 1) * h // GRID, j * w // GRID : (j + 1) * w // GRID] = 1.0
    mask = np.clip(gaussian_filter(mask, FEATHER), 0, 1)[..., None]
    bl = np.stack([gaussian_filter(im[..., c].astype(float), SIGMA) for c in range(3)], -1)
    return np.clip(im * (1 - mask) + bl * mask + 0.5, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("out", type=Path, help="output directory (the query SETS_DIR)")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out: Path = args.out

    rng = np.random.default_rng(11)
    key, clean = audit_clean_images(layout)
    ans = answers_on_audited(neutral_rows(layout))
    centre = (GRID - 1) / 2
    dist = {(i, j): np.hypot(i - centre, j - centre) for i in range(GRID) for j in range(GRID)}

    (out / "context").mkdir(parents=True, exist_ok=True)
    man = []
    for iid in clean:
        k = key[iid]
        cited: set[Cell] = set()
        for m in PROPRIETARY:
            r = ans[audit_condition(k)].get(m)
            if r and not r["format_failure"] and r["answer"] == "yes":
                cited |= {
                    (int(c.split(",")[0]), int(c.split(",")[1]))
                    for c in parse_cells(r["evidence_cells"], False)
                }
        im = np.asarray(Image.open(audit_image_path(layout, iid)).convert("RGB"))
        d = out / "context" / iid
        d.mkdir(parents=True, exist_ok=True)
        conds = {"asis": im}
        ctrl: list[Cell] = []
        if cited:
            free = [c for c in dist if c not in cited]
            for _ in sorted(cited, key=lambda c: dist[c]):
                if len(ctrl) >= len(free):
                    break
                best = min(dist[f] for f in free if f not in ctrl)
                opts = [f for f in free if f not in ctrl and abs(dist[f] - best) < 1e-9]
                ctrl.append(opts[rng.integers(len(opts))])
            conds["erase_cited"] = blur_cells(im, sorted(cited))
            conds["erase_control"] = blur_cells(im, ctrl)
        for cname, arr in conds.items():
            p = d / f"{cname}.png"
            Image.fromarray(arr).save(p)
            shown = cited if cname == "erase_cited" else ctrl if cname == "erase_control" else []
            man.append(
                {
                    "set": "context",
                    "image_id": iid,
                    "site_id": k["site_id"],
                    "view_id": k["view_id"],
                    "group": k["group"],
                    "condition": cname,
                    "target_class": "road",
                    "present": False,
                    "n_cells": len(cited) if cname != "asis" else 0,
                    "cells": sorted(f"{a},{b}" for a, b in shown),
                    "image": str(p.relative_to(out)),
                }
            )
    (out / "context_manifest.json").write_text(json.dumps(man, indent=1))
    n_edited = sum(m["condition"] == "erase_cited" for m in man)
    print(
        f"{len({m['image_id'] for m in man})} images, {n_edited} with cited cells, "
        f"{len(man)} queries per model;",
        "cells per edited image:",
        sorted(m["n_cells"] for m in man if m["condition"] == "erase_cited"),
    )


if __name__ == "__main__":
    main()
