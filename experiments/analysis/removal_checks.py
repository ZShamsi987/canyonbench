"""Removal checks on the rendered follow-up images (App. Follow-Up Experiments in Detail: "Is the
matched-filter check circular?", "Views whose road is undetectable", "Cited-cell baselines",
"Guards and intervals"; Table removal).

1. Matched filter with the reference ring outside the edited band (5-10 px), so the removal
   check is not partly circular. The per-image z (``outer_z``) is the detection test used by
   every later analysis.
2. Cited cells at 24 km: the always-cite-the-centre baseline, and a one-based reading.
3. Guards: AUROC of confidence and of the overlap of cited cells with the road map for
   separating "yes" on unedited views whose road the filter detects from "yes" after removal,
   with site-cluster bootstrap intervals (1000 resamples).
4. "Yes" on views whose road the filter cannot detect (|z| < 3): unedited 24 km views, and
   coarsened road views (block-scale filter, k <= 32).
5. Kept-after-removal at 24 km with site-cluster bootstrap intervals (2000 resamples).

Needs the rendered sets from ``followup/build_sets.py`` (``--sets-dir``); also reads
``manifests/removal.json``, ``masks/`` and ``predictions/core/``. Writes
``analysis/removal_checks.json``.

Usage:
    python -m experiments.analysis.removal_checks --sets-dir SETS_DIR \
        --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.common import (
    RoadCells,
    Row,
    add_data_root_argument,
    auroc,
    frozen_removal,
    layout_from_args,
    load_predictions,
    mask_path,
    read_json,
)
from experiments.followup.matched_filter import mf_z

CENTRE = {"2,2", "2,3", "3,2", "3,3"}


def gray(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L")).astype(float)


def boot_auroc(
    items: list[tuple[str, int, float]], rng: np.random.Generator, n: int = 1000
) -> list[float]:
    """Cluster bootstrap over sites of the AUROC; items are (site, label, score)."""

    by = defaultdict(list)
    for s, label, v in items:
        by[s].append((label, v))
    keys = list(by)
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, len(keys), replace=True)
        pos = [v for k in pick for label, v in by[k] if label == 1]
        neg = [v for k in pick for label, v in by[k] if label == 0]
        a = auroc(pos, neg)
        if a is not None:
            vals.append(a)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--sets-dir", type=Path, required=True, help="rendered follow-up sets")
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "removal_checks.json"
    sets: Path = args.sets_dir

    rows = load_predictions(layout, "core")
    man = read_json(layout.manifests / "removal.json")
    res: dict = {}
    rng = np.random.default_rng(2026)

    def mask_of(site: str, view: str) -> np.ndarray:
        return np.asarray(Image.open(mask_path(layout.masks, site, view)).convert("L")) > 127

    # 1. Matched filter with the 5-10 px ring.
    outer: dict[tuple[str, str, str], float | None] = {}
    for m in man:
        if m["condition"] not in ("orig", "rm3", "ctl1"):
            continue
        z = mf_z(gray(sets / m["image"]), mask_of(m["site_id"], m["view_id"]))
        outer[(m["site_id"], m["view_id"], m["condition"])] = z
    summ = {}
    for cond in ("orig", "rm3", "ctl1"):
        zs = [abs(v) for (_, _, c), v in outer.items() if c == cond and v is not None]
        summ[cond] = {
            "n": len(zs),
            "detect": int(sum(z > 3 for z in zs)),
            "median": float(np.median(zs)),
        }
    res["mf_outer_ring"] = summ
    res["outer_z"] = {f"{a}|{b}|{c}": v for (a, b, c), v in outer.items()}
    print("MF, ring 5-10 px:", summ)

    # 2/3. Cited cells, baselines, guards.
    road_cells = RoadCells(layout.masks)
    rem = frozen_removal(rows)
    models = sorted({r["model"] for r in rem})

    res["guards"] = {}
    res["cells_baselines"] = {}
    for m in models:
        rs = [r for r in rem if r["model"] == m and r["answer"] == "yes"]
        items_conf, items_cell = [], []
        for r in rs:
            if r["condition"] not in ("orig", "rm3"):
                continue
            z = outer.get((r["site_id"], r["view_id"], "orig"))
            if r["condition"] == "orig" and (z is None or abs(z) <= 3):
                continue  # supported = unedited with a detectable road
            lab = 1 if r["condition"] == "orig" else 0
            rc = road_cells(r["site_id"], r["view_id"])
            cells = r.get("evidence_cells") or []
            frac = (sum(c in rc for c in cells) / len(cells)) if cells else 0.0
            items_conf.append((r["site_id"], lab, r["confidence"]))
            items_cell.append((r["site_id"], lab, frac))

        def pos(it: list[tuple[str, int, float]]) -> list[float]:
            return [v for _, label, v in it if label == 1]

        def neg(it: list[tuple[str, int, float]]) -> list[float]:
            return [v for _, label, v in it if label == 0]

        res["guards"][m] = {
            "confidence": [auroc(pos(items_conf), neg(items_conf)), boot_auroc(items_conf, rng)],
            "cells_on_map": [auroc(pos(items_cell), neg(items_cell)), boot_auroc(items_cell, rng)],
            "n_pos": len(pos(items_conf)),
            "n_neg": len(neg(items_conf)),
        }
        # Centre baseline and one-based reading on unedited 24 km "yes" answers.
        sub = [
            r
            for r in rem
            if r["model"] == m
            and r["condition"] == "orig"
            and r["answer"] == "yes"
            and r["view_id"].split("_")[1] == "a24km"
        ]
        hit = tot = hit1 = tot1 = 0
        centre = []
        for r in sub:
            rc = road_cells(r["site_id"], r["view_id"])
            cells = r.get("evidence_cells") or []
            hit += sum(c in rc for c in cells)
            tot += len(cells)
            shifted = [f"{int(c.split(',')[0]) - 1},{int(c.split(',')[1]) - 1}" for c in cells]
            hit1 += sum(c in rc for c in shifted)
            tot1 += len(shifted)
            centre.append(len(CENTRE & rc) / 4)
        res["cells_baselines"][m] = {
            "on_road": hit / tot if tot else None,
            "on_road_if_1indexed": hit1 / tot1 if tot1 else None,
            "centre_cells_on_road": float(np.mean(centre)) if centre else None,
        }
        g, cb = res["guards"][m], res["cells_baselines"][m]
        print(
            f"{m:36s} conf AUROC {g['confidence'][0]:.2f} {np.round(g['confidence'][1], 2)}  "
            f"cells AUROC {g['cells_on_map'][0]:.2f} {np.round(g['cells_on_map'][1], 2)}  "
            f"| 24km cells on road {cb['on_road']:.2f} (1-idx {cb['on_road_if_1indexed']:.2f}, "
            f"centre {cb['centre_cells_on_road']:.2f})"
        )

    # 4. "Yes" when the road is undetectable.
    und = {}
    for m in models:
        rs = [
            r
            for r in rem
            if r["model"] == m
            and r["condition"] == "orig"
            and r["view_id"].split("_")[1] == "a24km"
        ]
        low = []
        for r in rs:
            z = outer.get((r["site_id"], r["view_id"], "orig"))
            if z is not None and abs(z) < 3:
                low.append(r)
        com = [r for r in low if not r["format_failure"] and r["answer"] in ("yes", "no")]
        und[m] = {
            "views": len(low),
            "yes": sum(r["answer"] == "yes" for r in com),
            "committed": len(com),
        }
    res["undetectable_24km"] = und
    print("24 km unedited views with |z|<3 (outer ring):", und)

    # Coarsened road views: filter on the block-averaged image with a coverage template.
    sw = [
        r
        for r in rows
        if r["set"] == "sweep"
        and r["prompt_id"] == "neutral_presence_v4"
        and r["target_class"] == "road"
        and r["present"]
        and r["view_id"] == "view_a3km_nadir"
    ]
    zk: dict[tuple[str, int], float | None] = {}
    for site in sorted({r["site_id"] for r in sw}):
        msk = mask_of(site, "view_a3km_nadir")
        for k in sorted({r["k"] for r in sw}):
            img = gray(sets / "sweep" / site / f"k{k:03d}.png")
            if k > 1:
                small = img.reshape(1024 // k, k, 1024 // k, k).mean(axis=(1, 3))
                cov = msk.reshape(1024 // k, k, 1024 // k, k).mean(axis=(1, 3))
                # Upsample by replication so the pixel-based filter applies at block scale.
                g = np.repeat(np.repeat(small, k, 0), k, 1)
                m2 = np.repeat(np.repeat(cov > 0, k, 0), k, 1)
                z = mf_z(g, m2, ring=(2 * k, 4 * k), core=0) if k <= 32 else None
            else:
                z = mf_z(img, msk)
            zk[(site, k)] = z
    mfk = {}
    for k in sorted({kk for _, kk in zk}):
        zs = [abs(v) for (_, kk), v in zk.items() if kk == k and v is not None]
        mfk[k] = {
            "n": len(zs),
            "detect": int(sum(z > 3 for z in zs)),
            "median": float(np.median(zs)) if zs else None,
        }
    res["sweep_mf"] = mfk
    print(
        "coarsened road views, MF |z|>3 by k:",
        {
            k: f"{v['detect']}/{v['n']} med {v['median'] if v['median'] is None else round(v['median'], 1)}"  # noqa: E501
            for k, v in mfk.items()
        },
    )
    und_sw = {}
    for m in sorted({r["model"] for r in sw}):
        low = []
        for r in sw:
            z = zk.get((r["site_id"], r["k"]))
            if r["model"] == m and z is not None and abs(z) < 3:
                low.append(r)
        com = [r for r in low if not r["format_failure"] and r["answer"] in ("yes", "no")]
        ab = sum(1 for r in low if not r["format_failure"] and r["answer"] == "abstain")
        und_sw[m] = {
            "views": len(low),
            "yes": sum(r["answer"] == "yes" for r in com),
            "committed": len(com),
            "abstain": ab,
        }
    res["undetectable_coarsened"] = und_sw
    print("coarsened road views with |z|<3:", und_sw)

    # 5. Site-cluster intervals for the kept-after-removal rate at 24 km.
    kept = {}
    for m in models:
        by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
        for r in rem:
            if r["model"] == m and r["view_id"].split("_")[1] == "a24km":
                by[(r["site_id"], r["view_id"])][r["condition"]] = r
        pairs = [
            (s, v)
            for (s, _), v in by.items()
            if "orig" in v
            and "rm3" in v
            and v["orig"]["answer"] == "yes"
            and not v["rm3"]["format_failure"]
        ]
        vals = [(s, int(v["rm3"]["answer"] == "yes")) for s, v in pairs]
        bysite = defaultdict(list)
        for s, x in vals:
            bysite[s].append(x)
        ks = list(bysite)
        bs = []
        for _ in range(2000):
            pick = rng.choice(ks, len(ks), replace=True)
            bs.append(np.mean([x for k in pick for x in bysite[k]]))
        kept[m] = {
            "kept": float(np.mean([x for _, x in vals])),
            "n": len(vals),
            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "sites": len(ks),
        }
    res["kept24_ci"] = kept
    print(
        "kept at 24 km with site-cluster 95% CI:",
        {
            m.split("/")[1]: f"{v['kept']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}] n={v['n']}"
            for m, v in kept.items()
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
