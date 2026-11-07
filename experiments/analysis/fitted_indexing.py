"""Cell-based numbers under each model's fitted grid indexing (App. Cell Indexing; Table
removal, Table guardpairs, App. Tables guards and guardpairsfull; App. What the Models Cite on
Road-Free Images).

``bands_indexing_context.py`` (section 3) finds that the Qwen3-VL models' cited cells fit the
road better when shifted back by one row and one column, while the proprietary models follow
the prompt (zero-based). This script re-scores every cell-based number in the paper with that
fitted reading:

* cited cells on the road at 24 km, unedited and removed (Table removal);
* the cell-guard AUROC with site-cluster bootstrap intervals (1000 resamples, seed 0), as in
  ``removal_checks.py``;
* the leave-one-site-out operating-point guard (``guards_and_localization.loso_guards``;
  App. Table guards);
* the paired before/after guard (``paired_guards.paired_guard_rates``; Table guardpairs and
  App. Table guardpairsfull);

and adds the chain-shape statistic of the cells cited on the audited road-free scenes and on
unedited road views.

Under the fitted reading a Qwen3-VL cell that cannot be parsed, or that leaves the grid after
the shift, stays in the cited set as a miss (it is not dropped).

Reads ``predictions/core/``, ``analysis/removal_checks.json``, ``masks/``, ``audit/key.csv``
and ``audit/responses.csv``; writes ``analysis/fitted_indexing.json``.

Usage:
    python -m experiments.analysis.fitted_indexing --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.analysis.bands_indexing_context import (
    answers_on_audited,
    audit_clean_images,
    neutral_rows,
)
from experiments.analysis.guards_and_localization import loso_guards
from experiments.analysis.paired_guards import (
    paired_guard_rates,
    removal_by_view,
    verified_views,
)
from experiments.common import (
    AUDIT_REMOVED,
    AUDIT_ROADFREE,
    OPEN_WEIGHT,
    PROPRIETARY,
    RoadCells,
    Row,
    add_data_root_argument,
    auroc,
    frozen_removal,
    layout_from_args,
    load_audit_answers,
    load_predictions,
    outer_ring_z,
    parse_cells,
    short_name,
    write_json,
)

ONE_BASED = OPEN_WEIGHT  # models whose fitted reading is shifted back by one cell


def fitted_cells(r: Row) -> list[str]:
    """Cited cells under the model's fitted reading (unparseable cells kept as misses)."""

    cells = r.get("evidence_cells") or []
    if short_name(r["model"]) not in ONE_BASED:
        return list(cells)
    out = []
    for c in cells:
        try:
            i, j = (int(x) for x in str(c).split(","))
        except Exception:
            out.append("invalid")
            continue
        out.append(f"{i - 1},{j - 1}")
    return out


def chain(cells: list[str]) -> bool | None:
    """Three or more cells that are 8-connected with principal-variance ratio >= 3."""

    p = np.array([[int(x) for x in c.split(",")] for c in cells])
    if len(p) < 3:
        return None
    members = {tuple(q) for q in p}
    seen = {tuple(p[0])}
    stack = [tuple(p[0])]
    while stack:
        a, b = stack.pop()
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                q = (a + da, b + db)
                if q in members and q not in seen:
                    seen.add(q)
                    stack.append(q)
    ev = np.sort(np.linalg.eigvalsh(np.cov(p.T) + 1e-9))
    return bool(len(seen) == len(members) and ev[1] / max(ev[0], 1e-3) >= 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "fitted_indexing.json"

    oz = outer_ring_z(layout)
    rem = frozen_removal(load_predictions(layout, "core"))
    road_cells = RoadCells(layout.masks)
    res: dict = {}

    # Leave-one-site-out operating-point guard.
    res["guards_loso"] = loso_guards(
        rem, sorted({r["model"] for r in rem}), oz, road_cells, fitted_cells
    )

    # Paired before/after guard.
    rm = removal_by_view(rem)
    views, verified = verified_views(rm, oz)
    key, _ = audit_clean_images(layout)
    aud = [{i: q1 for i, (q1, _) in a.items()} for a in load_audit_answers(layout)]
    clean = [
        (key[i]["site_id"], key[i]["view_id"])
        for i in key
        if key[i]["group"] in AUDIT_REMOVED and aud[0][i] == "no" and aud[1][i] == "no"
    ]
    res["paired"] = paired_guard_rates(
        rm,
        sorted({short_name(r["model"]) for r in rem}),
        views,
        (("verified", verified), ("clean", clean)),
        oz,
        road_cells,
        fitted_cells,
    )

    # Cited cells on the road at 24 km, and the cell-guard AUROC.
    rng = np.random.default_rng(0)
    res["cells24"], res["auroc_cells"] = {}, {}
    for m in sorted({r["model"] for r in rem}):
        sm = short_name(m)
        c24 = {}
        for cond in ("orig", "rm3"):
            hit = tot = 0
            for r in rem:
                if (
                    r["model"] == m
                    and r["condition"] == cond
                    and r["answer"] == "yes"
                    and "a24km" in r["view_id"]
                ):
                    cells = fitted_cells(r)
                    rc = road_cells(r["site_id"], r["view_id"])
                    hit += sum(c in rc for c in cells)
                    tot += len(cells)
            c24[cond] = [hit, tot]
        res["cells24"][sm] = c24
        items = []
        for r in rem:
            if r["model"] != m or r["answer"] != "yes" or r["condition"] not in ("orig", "rm3"):
                continue
            zz = oz.get(f"{r['site_id']}|{r['view_id']}|orig")
            if r["condition"] == "orig" and (zz is None or abs(zz) <= 3):
                continue
            cells = fitted_cells(r)
            rc = road_cells(r["site_id"], r["view_id"])
            frac = (sum(c in rc for c in cells) / len(cells)) if cells else 0.0
            items.append((r["site_id"], int(r["condition"] == "orig"), frac))
        by = defaultdict(list)
        for s, label, v in items:
            by[s].append((label, v))
        keys = list(by)
        boot = []
        for _ in range(1000):
            pick = rng.choice(keys, len(keys), replace=True)
            a = auroc(
                [v for k in pick for label, v in by[k] if label == 1],
                [v for k in pick for label, v in by[k] if label == 0],
            )
            if a is not None:
                boot.append(a)
        res["auroc_cells"][sm] = [
            auroc(
                [v for _, label, v in items if label == 1],
                [v for _, label, v in items if label == 0],
            ),
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
        ]

    # Chain shape of cited cells: audited road-free scenes against unedited road views.
    rows = neutral_rows(layout)
    key, clean_ids = audit_clean_images(layout)
    ans = answers_on_audited(rows)
    free = []
    for i in clean_ids:
        k = key[i]
        if k["group"] != AUDIT_ROADFREE:
            continue
        for m in PROPRIETARY:
            r = ans[(k["site_id"], "view_a3km_nadir", "k1")].get(m)
            if r and not r["format_failure"] and r["answer"] == "yes":
                free.append(parse_cells(r["evidence_cells"], False))
    ch = [x for x in (chain(c) for c in free) if x is not None]
    res["chain"] = {"roadfree": [int(sum(ch)), len(ch), len(free)]}
    for a in ("a3km", "a8km", "a16km", "a24km"):
        cc = [
            chain(parse_cells(r["evidence_cells"], False))
            for r in rows
            if r["set"] == "removal"
            and r["condition"] == "orig"
            and short_name(r["model"]) in PROPRIETARY
            and not r["format_failure"]
            and r["answer"] == "yes"
            and a in r["view_id"]
        ]
        shapes = [x for x in cc if x is not None]
        res["chain"][a] = [int(sum(shapes)), len(shapes)]

    for sm in ONE_BASED:
        g = res["guards_loso"][sm]
        print(
            sm,
            "cells24",
            res["cells24"][sm],
            "auroc",
            np.round(res["auroc_cells"][sm], 2),
            "loso cells",
            round(g["cells"]["flag"], 3),
            np.round(g["cells"]["ci"], 2),
            "either",
            round(g["either"]["flag"], 3),
            "keep",
            round(g["cells"]["keep"], 3),
        )
    print("chain", res["chain"])
    write_json(out_path, res)


if __name__ == "__main__":
    main()
