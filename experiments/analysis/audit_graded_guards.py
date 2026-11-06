"""Removal checks graded by the blinded human audit (Sec. 5.1; App. Blinded Audit of the Follow-Up
Images; Table audit).

1. Removed views where the held-out U-Net detects the road before removal and not after: how
   many unedited "yes" answers each model keeps (the 11 views of Sec. 5.1).
2. Of the removed images both auditors judge road-free, how many the filter verifies.
3. Sensitivity: images both auditors judge road-free on Q1 and scar-free on Q2.
4. Guards graded against human labels. Negatives are "yes" answers on images both auditors
   judge road-free (22 removed views, 19 road-free scenes); positives are "yes" answers on
   unedited views with a road both auditors see (groups C and E). Confidence and cells-on-map
   thresholds are set on filter-supported unedited answers to keep 90% (randomised ties, all
   sites); the camera rule flags views whose road is sub-pixel at the model input (24 km). These
   human-graded guards are superseded by the paired evaluation in paired_guards.py.
5. Audit Q1 pooled rates, intervals, kappa and "unsure" counts, as a summary of scores.json.

The image sets of steps 2-4 are Python sets, so a few means can differ in the last bit between
runs (string hashing is randomised per process); set PYTHONHASHSEED to fix the order.

Reads ``audit/key.csv``, ``audit/responses.csv``, ``audit/scores.json``,
``analysis/removal_checks.json``, ``reference/unet.json``, ``masks/`` and
``predictions/core/``; writes ``analysis/audit_graded_guards.json``.

Usage:
    python -m experiments.analysis.audit_graded_guards --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from experiments.common import (
    AUDIT_REMOVED,
    AUDIT_ROADFREE,
    NEUTRAL_PROMPT,
    RoadCells,
    Row,
    add_data_root_argument,
    frozen_removal,
    keep_rule,
    layout_from_args,
    load_audit_answers,
    load_audit_key,
    load_predictions,
    outer_ring_z,
    read_json,
    short_name,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "audit_graded_guards.json"

    oz = outer_ring_z(layout)
    key = load_audit_key(layout)
    aud = load_audit_answers(layout)
    rows = load_predictions(layout, "core")
    rem = frozen_removal(rows)
    models = sorted({short_name(r["model"]) for r in rem})
    rm: defaultdict[tuple[str, str, str], dict[str, Row]] = defaultdict(dict)
    for r in rem:
        rm[(r["site_id"], r["view_id"], r["condition"])][short_name(r["model"])] = r
    sw: defaultdict[str, dict[str, Row]] = defaultdict(dict)
    for r in rows:
        if (
            r["set"] == "sweep"
            and r["prompt_id"] == NEUTRAL_PROMPT
            and r["view_id"] == "view_a3km_nadir"
            and r["k"] == 1
            and r["target_class"] == "road"
            and not r["present"]
        ):
            sw[r["site_id"]][short_name(r["model"])] = r

    def z(s: str, v: str, c: str) -> float | None:
        return oz.get(f"{s}|{v}|{c}")

    def det(x: float | None) -> bool:
        return x is not None and abs(x) > 3

    res: dict = {}

    # 1. U-Net flip views.
    unet = read_json(layout.reference / "unet.json")
    u = {(x["site_id"], x["view_id"], x["condition"]): x["yes"] for x in unet["removal"]}
    flip = [
        (s, v)
        for (s, v, c) in u
        if c == "rm3" and u.get((s, v, "orig")) is True and u[(s, v, "rm3")] is False
    ]
    res["unet_flip"] = {"views": len(flip)}
    for m in models:
        pr = [(rm[(s, v, "orig")].get(m), rm[(s, v, "rm3")].get(m)) for s, v in flip]
        kept = [b for a, b in pr if a and b and a["answer"] == "yes" and not b["format_failure"]]
        res["unet_flip"][m] = [sum(b["answer"] == "yes" for b in kept), len(kept)]
    print("U-Net flip views:", res["unet_flip"])

    # 2. Human-clean removed views that the filter verifies.
    clean = {i for i in key if aud[0][i][0] == "no" and aud[1][i][0] == "no"}
    cl_rm = [i for i in clean if key[i]["group"] in AUDIT_REMOVED]
    res["clean_removed_filter_verified"] = [
        sum(
            det(z(key[i]["site_id"], key[i]["view_id"], "orig"))
            and not det(z(key[i]["site_id"], key[i]["view_id"], "rm3"))
            for i in cl_rm
        ),
        len(cl_rm),
    ]
    print(
        "human-clean removed views that the filter verifies:", res["clean_removed_filter_verified"]
    )

    # 3. Clean on Q1 and Q2.
    strict = {i for i in clean if aud[0][i][1] == "no" and aud[1][i][1] == "no"}

    def yes_on(ids: Iterable[str]) -> dict[str, list[int]]:
        out = {}
        for m in models:
            y = c = 0
            for i in ids:
                k = key[i]
                r = (
                    sw[k["site_id"]].get(m)
                    if k["group"] == AUDIT_ROADFREE
                    else rm[(k["site_id"], k["view_id"], "rm3")].get(m)
                )
                if r and not r["format_failure"] and r["answer"] in ("yes", "no"):
                    c += 1
                    y += r["answer"] == "yes"
            out[m] = [y, c]
        return out

    sids = [i for i in strict if key[i]["group"] in (*AUDIT_REMOVED, AUDIT_ROADFREE)]
    res["strict_q1q2"] = {"images": len(sids), **yes_on(sids)}
    print("both auditors: no road and no scar:", res["strict_q1q2"])

    # 4. Guards against human labels.
    road_cells = RoadCells(layout.masks)

    def cells_or_empty(s: str, v: str) -> set[str]:
        return road_cells.get(s, v) or set()

    def frac(r: Row, rc: set[str]) -> float:
        cells = r.get("evidence_cells") or []
        return (sum(c in rc for c in cells) / len(cells)) if cells else 0.0

    neg_ids = [i for i in clean if key[i]["group"] in (*AUDIT_REMOVED, AUDIT_ROADFREE)]
    pos_ids = [
        i
        for i in key
        if key[i]["group"] in ("C_unedited_undetectable_24km", "E_decoy_unedited_road")
        and aud[0][i][0] == "yes"
        and aud[1][i][0] == "yes"
    ]
    res["guards_human"] = {"neg_images": len(neg_ids), "pos_images": len(pos_ids)}
    for m in models:
        sup = [
            r
            for (s, v, c), d in rm.items()
            if c == "orig" and m in d
            for r in [d[m]]
            if r["answer"] == "yes" and det(z(s, v, "orig"))
        ]
        rc_conf = keep_rule([float(r["confidence"]) for r in sup])
        rc_cell = keep_rule([frac(r, cells_or_empty(r["site_id"], r["view_id"])) for r in sup])

        def items(
            ids: list[str],
            neg: bool,
            m: str = m,
            rc_conf: Callable[[float], float] = rc_conf,
            rc_cell: Callable[[float], float] = rc_cell,
        ) -> list[dict]:
            out = []
            for i in ids:
                k = key[i]
                if k["group"] == AUDIT_ROADFREE:
                    r = sw[k["site_id"]].get(m)
                    rc: set[str] = set()
                    alt = "a3km"
                else:
                    r = rm[(k["site_id"], k["view_id"], "rm3" if neg else "orig")].get(m)
                    rc = cells_or_empty(k["site_id"], k["view_id"])
                    alt = k["view_id"].split("_")[1]
                if r and not r["format_failure"] and r["answer"] == "yes":
                    out.append(
                        {
                            "conf": rc_conf(float(r["confidence"])),
                            "cells": rc_cell(frac(r, rc)),
                            "cam": 1.0 if alt == "a24km" else 0.0,
                            "rf": k["group"] == AUDIT_ROADFREE,
                        }
                    )
            return out

        neg_items, pos_items = items(neg_ids, True), items(pos_ids, False)
        g: dict = {"n_neg_yes": len(neg_items), "n_pos_yes": len(pos_items)}
        for kk in ("conf", "cells", "cam"):
            removed = [x[kk] for x in neg_items if not x["rf"]]
            g[kk] = {
                "catch": float(np.mean([x[kk] for x in neg_items])) if neg_items else None,
                "false_flag": float(np.mean([x[kk] for x in pos_items])) if pos_items else None,
                "catch_removed": float(np.mean(removed)) if removed else None,
            }
        res["guards_human"][m] = g
        print(
            f"{m:30s} neg yes {len(neg_items):2d} pos yes {len(pos_items):2d} | "
            f"conf catch {g['conf']['catch']:.2f} ff {g['conf']['false_flag']:.2f} | "
            f"cells catch {g['cells']['catch']:.2f} (removed {g['cells']['catch_removed']:.2f}) "
            f"ff {g['cells']['false_flag']:.2f} | camera catch {g['cam']['catch']:.2f} "
            f"ff {g['cam']['false_flag']:.2f}"
        )

    # 5. Audit summary.
    scores = read_json(layout.audit / "scores.json")
    res["audit_ci"] = {
        g: [
            scores[g]["q1"]["pooled_yes_rate"],
            scores[g]["q1"]["ci95"],
            scores[g]["q1"]["kappa"],
            scores[g]["q1"]["unsure_per_auditor"],
        ]
        for g in scores
    }
    print(
        "audit Q1 pooled rate, CI, kappa, unsure:",
        {
            g: (
                round(v[0], 2),
                np.round(v[1], 2).tolist(),
                round(v[2], 2) if v[2] == v[2] else None,
                v[3],
            )
            for g, v in res["audit_ci"].items()
        },
    )
    print(
        "unsure totals Q1:",
        [sum(scores[g]["q1"]["unsure_per_auditor"][a] for g in scores) for a in (0, 1)],
        "Q2:",
        [sum(scores[g]["q2"]["unsure_per_auditor"][a] for g in scores) for a in (0, 1)],
    )
    write_json(out_path, res)


if __name__ == "__main__":
    main()
