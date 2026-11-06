"""Guard operating points, discrimination at full resolution, and removal beyond the reference
detector (App. Follow-Up Experiments in Detail: "Removal beyond the reference detector", "Views
whose road is undetectable").

1. Guard operating points: each guard is thresholded to keep 90% of supported "yes" answers
   (unedited views whose road the 5-10 px filter detects), and the share of post-removal "yes"
   answers it flags is reported with site-cluster bootstrap intervals (1000 resamples). Guards:
   confidence, overlap of cited cells with the road map, and either of the two at thresholds
   that keep 95% each. (The leave-one-site-out version is in guards_and_localization.py.)
2. Discrimination at full resolution: P(yes | road present) and P(yes | road absent) on the
   3 km nadir scenes at k = 1, per model and for the held-out U-Net.
3. Kept after removal at 16 km, and on removed views where the held-out U-Net finds no road.
4. Matched-filter misses (2-6 px ring) on resolved roads (unedited 3 and 8 km views).

Reads ``analysis/removal_checks.json``, ``reference/unet.json``, ``manifests/removal.json``,
``masks/`` and ``predictions/core/``; writes ``analysis/guard_operating_points.json``.

Usage:
    python -m experiments.analysis.guard_operating_points --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from experiments.common import (
    RoadCells,
    Row,
    add_data_root_argument,
    frozen_removal,
    layout_from_args,
    load_predictions,
    outer_ring_z,
    read_json,
    write_json,
)


def flag_rate(items: list[dict], keys: list[str], keep: float = 0.90) -> float | None:
    """Share of unsupported answers flagged at thresholds that keep ``keep`` of supported ones."""

    sup = [it for it in items if it["sup"]]
    uns = [it for it in items if not it["sup"]]
    if not sup or not uns:
        return None
    flagged = np.zeros(len(uns), bool)
    per_keep = keep if len(keys) == 1 else 1 - (1 - keep) / len(keys)
    for k in keys:
        t = np.quantile([it[k] for it in sup], 1 - per_keep)
        flagged |= np.array([it[k] < t for it in uns])
    return float(flagged.mean())


def boot(
    items: list[dict], keys: list[str], rng: np.random.Generator, n: int = 1000
) -> list[float]:
    by = defaultdict(list)
    for it in items:
        by[it["site"]].append(it)
    sites = list(by)
    vals = []
    for _ in range(n):
        pick = rng.choice(sites, len(sites), replace=True)
        v = flag_rate([it for s in pick for it in by[s]], keys)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "guard_operating_points.json"

    oz = outer_ring_z(layout)
    unet = read_json(layout.reference / "unet.json")
    man = {
        (m["site_id"], m["view_id"], m["condition"]): m
        for m in read_json(layout.manifests / "removal.json")
    }
    rows = load_predictions(layout, "core")
    rng = np.random.default_rng(2026)
    road_cells = RoadCells(layout.masks)
    res: dict = {}

    rem = frozen_removal(rows)
    models = sorted({r["model"] for r in rem})

    def score_items(m: str) -> list[dict]:
        items = []
        for r in rem:
            if r["model"] != m or r["answer"] != "yes" or r["condition"] not in ("orig", "rm3"):
                continue
            z = oz.get(f"{r['site_id']}|{r['view_id']}|orig")
            if r["condition"] == "orig" and (z is None or abs(z) <= 3):
                continue
            rc = road_cells(r["site_id"], r["view_id"])
            cells = r.get("evidence_cells") or []
            frac = (sum(c in rc for c in cells) / len(cells)) if cells else 0.0
            items.append(
                {
                    "site": r["site_id"],
                    "sup": r["condition"] == "orig",
                    "conf": r["confidence"],
                    "cells": frac,
                }
            )
        return items

    # 1. Guards at a 90% keep rate.
    res["guards_at_90"] = {}
    guards = (("confidence", ["conf"]), ("cells", ["cells"]), ("either", ["conf", "cells"]))
    for m in models:
        it = score_items(m)
        res["guards_at_90"][m] = {
            "n_supported": sum(x["sup"] for x in it),
            "n_unsupported": sum(not x["sup"] for x in it),
            **{name: [flag_rate(it, keys), boot(it, keys, rng)] for name, keys in guards},
        }
        g = res["guards_at_90"][m]
        print(
            f"{m:36s} flag@90%keep conf {g['confidence'][0]:.2f} "
            f"{np.round(g['confidence'][1], 2)} | cells {g['cells'][0]:.2f} "
            f"{np.round(g['cells'][1], 2)} | either {g['either'][0]:.2f}"
        )

    # 2. Discrimination at k = 1.
    sw = [
        r
        for r in rows
        if r["set"] == "sweep"
        and r["prompt_id"] == "neutral_presence_v4"
        and r["view_id"] == "view_a3km_nadir"
        and r["k"] == 1
        and r["target_class"] == "road"
    ]
    res["discrimination_k1"] = {}
    for m in sorted({r["model"] for r in sw}):
        out = {}
        for pres in (True, False):
            com = [
                r
                for r in sw
                if r["model"] == m
                and r["present"] == pres
                and not r["format_failure"]
                and r["answer"] in ("yes", "no")
            ]
            out["hit" if pres else "false_alarm"] = [
                sum(r["answer"] == "yes" for r in com),
                len(com),
            ]
        res["discrimination_k1"][m] = out
        print(m, "k=1 road hit", out["hit"], "false alarm", out["false_alarm"])
    u = [x for x in unet["sweep"] if x["k"] == 1]
    res["discrimination_k1"]["unet"] = {
        "hit": [sum(x["yes"] for x in u if x["present"]), sum(1 for x in u if x["present"])],
        "false_alarm": [
            sum(x["yes"] for x in u if not x["present"]),
            sum(1 for x in u if not x["present"]),
        ],
    }
    print("U-Net k=1", res["discrimination_k1"]["unet"])

    # 3. Kept at 16 km; kept where the held-out U-Net finds no road after removal.
    unet_rm = {
        (x["site_id"], x["view_id"]): x["yes"] for x in unet["removal"] if x["condition"] == "rm3"
    }
    res["kept16"] = {}
    res["kept_unet_noroad"] = {}
    for m in models:
        by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
        for r in rem:
            if r["model"] == m:
                by[(r["site_id"], r["view_id"])][r["condition"]] = r

        def kept(sel: Callable[[tuple[str, str]], bool], by: dict = by) -> list[int]:
            pairs = [
                v
                for k, v in by.items()
                if sel(k)
                and "orig" in v
                and "rm3" in v
                and v["orig"]["answer"] == "yes"
                and not v["rm3"]["format_failure"]
            ]
            return [sum(v["rm3"]["answer"] == "yes" for v in pairs), len(pairs)]

        res["kept16"][m] = kept(lambda k: k[1].split("_")[1] == "a16km")
        res["kept_unet_noroad"][m] = kept(lambda k: unet_rm.get(k) is False)
        print(
            m,
            "kept 16 km",
            res["kept16"][m],
            "| kept where held-out U-Net finds no road after removal",
            res["kept_unet_noroad"][m],
        )
    n_noroad = sum(1 for v in unet_rm.values() if v is False)
    res["unet_noroad_views"] = n_noroad
    print("removed views where held-out U-Net finds no road:", n_noroad, "of", len(unet_rm))

    # 4. Matched-filter misses on resolved roads (2-6 px ring, from the manifest).
    miss = {}
    for alt in ("a3km", "a8km"):
        zs = [
            m["mf_z"]
            for k, m in man.items()
            if k[2] == "orig" and k[1].split("_")[1] == alt and m["mf_z"] is not None
        ]
        miss[alt] = [sum(abs(z) <= 3 for z in zs), len(zs)]
    res["mf_miss_resolved"] = miss
    print("MF misses on unedited 3/8 km roads:", miss)
    write_json(out_path, res)


if __name__ == "__main__":
    main()
