"""Roads by resolvability band, coarsening by class, cell indexing, and cited context on
road-free images (Sec. 5.2, Fig. results; App. Roads Only, by Class, and at the Site Level:
Tables roadbands and classwidth; App. Cell Indexing: Table indexing; App. What the Models Cite
on Road-Free Images).

1. Road answers by resolvability band on the 160 unedited follow-up road views: every VLM, the
   held-out U-Net, and matched-filter detection (5-10 px ring), with site-level 95% intervals
   (cluster bootstrap over the 16 sites, 4000 resamples).
2. Fixed-footprint coarsening by class (road, water, field): "yes" on present scenes at
   k = 1, 8, 32 with site-level intervals, overall and binned by each site's estimated apparent
   width.
3. Cell indexing: apF1 on the 160 unedited road views under zero- and one-based readings for
   every model; the reading each model follows is chosen on the 3 km views and scored on the
   8-24 km views against the always-cite-the-centre baseline.
4. Context on road-free images: for "yes" answers on the 41 images both auditors judge
   road-free, whether the cited cells hold more line-like structure than the cells the same model
   cites on average (position-matched null), using the audit images exactly as the models
   received them.

All intervals share one random stream (seed 7) in the order above.

Reads ``predictions/core/``, ``manifests/removal.json``, ``manifests/sweep.json``,
``analysis/removal_checks.json``, ``reference/unet.json``, ``masks/``, ``audit/key.csv``,
``audit/responses.csv`` and ``audit/images/``; writes ``analysis/bands_indexing_context.json``.

Usage:
    python -m experiments.analysis.bands_indexing_context --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from experiments.common import (
    AUDIT_REMOVED,
    AUDIT_ROADFREE,
    GRID,
    NEUTRAL_PROMPT,
    OPEN_WEIGHT,
    PROPRIETARY,
    Layout,
    RoadCells,
    Row,
    add_data_root_argument,
    apf1,
    layout_from_args,
    load_audit_answers,
    load_audit_key,
    load_predictions,
    outer_ring_z,
    parse_cells,
    read_json,
    short_name,
    write_json,
)

B = 4000  # bootstrap resamples
BANDS = ("resolved", "marginal", "subpixel")
WIDTH_BINS = (("ge5", 5, 1e9), ("2to5", 2, 5), ("1to2", 1, 2), ("lt1", 0, 1))
CENTRE = ["2,2", "2,3", "3,2", "3,3"]
AnswerIndex = defaultdict[tuple[str, str, str], dict[str, Row]]


# ------------------------------------------------------------------- shared with other scripts
def neutral_rows(layout: Layout) -> list[Row]:
    """Follow-up rows on the 16 road sites under the neutral prompt (no new-biome rows)."""

    rows = load_predictions(layout, "core")
    return [r for r in rows if r["prompt_id"] == NEUTRAL_PROMPT and "region_id" not in r]


def audit_clean_images(layout: Layout) -> tuple[dict[str, dict[str, str]], list[str]]:
    """The audit key, and the removed or road-free images both auditors judge road-free."""

    key = load_audit_key(layout)
    aud = [{i: q1 for i, (q1, _) in a.items()} for a in load_audit_answers(layout)]
    clean = sorted(
        i
        for i in key
        if aud[0].get(i) == "no"
        and aud[1].get(i) == "no"
        and key[i]["group"] in (*AUDIT_REMOVED, AUDIT_ROADFREE)
    )
    return key, clean


def answers_on_audited(rows: Iterable[Row]) -> AnswerIndex:
    """(site, view, "rm3" | "k1") -> short model name -> row, for the audited conditions."""

    ans: AnswerIndex = defaultdict(dict)
    for r in rows:
        if r["set"] == "removal" and r["condition"] == "rm3":
            ans[(r["site_id"], r["view_id"], "rm3")][short_name(r["model"])] = r
        if (
            r["set"] == "sweep"
            and r["view_id"] == "view_a3km_nadir"
            and int(r["k"]) == 1
            and r["target_class"] == "road"
            and not r["present"]
        ):
            ans[(r["site_id"], "view_a3km_nadir", "k1")][short_name(r["model"])] = r
    return ans


def audit_condition(key_row: dict[str, str]) -> tuple[str, str, str]:
    """Answer-index key of an audited image."""

    if key_row["group"] == AUDIT_ROADFREE:
        return (key_row["site_id"], "view_a3km_nadir", "k1")
    return (key_row["site_id"], key_row["view_id"], "rm3")


def audit_image_path(layout: Layout, image_id: str) -> Path:
    return layout.audit / "images" / f"{image_id}.jpg"


# ------------------------------------------------------------------------------- statistics
def band_of(w: float) -> str:
    """Band from the view's apparent width with the site's own recovered road width."""

    return "resolved" if w >= 2 else ("marginal" if w >= 1 else "subpixel")


def cluster_ci(items: list[tuple[str, int, int]], rng: np.random.Generator) -> list[float]:
    """Pooled k/n over items (site, k, n) with a site-level cluster bootstrap 95% interval."""

    by: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for s, k, n in items:
        by[s][0] += k
        by[s][1] += n
    arr = np.array(list(by.values()), float).reshape(-1, 2)
    if arr[:, 1].sum() == 0:
        return [float("nan")] * 3
    idx = rng.integers(0, len(arr), (B, len(arr)))
    ks, ns = arr[idx, 0].sum(1), arr[idx, 1].sum(1)
    boot = ks[ns > 0] / ns[ns > 0]
    return [
        float(arr[:, 0].sum() / arr[:, 1].sum()),
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
    ]


def precision(cited: Iterable[str], truth: set[str]) -> float:
    pred = set(cited)
    return len(pred & truth) / len(pred) if pred else 0.0


def line_map(img: np.ndarray) -> np.ndarray:
    """Oriented line contrast: the largest, over 8 orientations, of |mean on a 15 px line minus
    the mean of two flanking lines 4 px away|."""

    g = img.astype(float)
    best = np.zeros_like(g)
    length = 15
    for th in np.linspace(0, np.pi, 8, endpoint=False):
        k_on = np.zeros((length + 10, length + 10))
        k_off = np.zeros_like(k_on)
        c = (length + 10) // 2
        dx, dy = np.cos(th), np.sin(th)
        nx, ny = -dy, dx
        # int() keeps the indices integral under numpy 1.x, where round() returns a float.
        for t in np.linspace(-length / 2, length / 2, 4 * length):
            k_on[int(round(c + t * dy)), int(round(c + t * dx))] = 1  # noqa: RUF046
            for off in (-4, 4):
                y, x = c + t * dy + off * ny, c + t * dx + off * nx
                k_off[int(round(y)), int(round(x))] = 1  # noqa: RUF046
        k_on /= k_on.sum()
        k_off /= k_off.sum()
        best = np.maximum(best, np.abs(convolve(g, k_on - k_off, mode="nearest")))
    return best


def cell_scores(path: Path) -> np.ndarray:
    """90th percentile of the line map in each grid cell."""

    lm = line_map(np.asarray(Image.open(path).convert("L")))
    h, w = lm.shape
    return np.array(
        [
            [
                np.percentile(
                    lm[i * h // GRID : (i + 1) * h // GRID, j * w // GRID : (j + 1) * w // GRID], 90
                )
                for j in range(GRID)
            ]
            for i in range(GRID)
        ]
    )


# ------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "bands_indexing_context.json"

    rng = np.random.default_rng(7)
    rows = neutral_rows(layout)
    man = read_json(layout.manifests / "removal.json")
    oz = outer_ring_z(layout)
    unet = read_json(layout.reference / "unet.json")
    res: dict = {}

    def alt(v: str) -> str:
        return v.split("_")[1]

    # 1. Roads-only bands on the follow-up unedited road views.
    orig = {(m["site_id"], m["view_id"]): m for m in man if m["condition"] == "orig"}
    bands = {sv: band_of(m["w_app_px"]) for sv, m in orig.items()}
    res["band_views"] = {
        b: [sum(v == b for v in bands.values()), len({s for (s, _), v in bands.items() if v == b})]
        for b in BANDS
    }
    per_model: defaultdict[str, defaultdict[str, list[tuple[str, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        if (
            r["set"] == "removal"
            and r["condition"] == "orig"
            and not r["format_failure"]
            and r["answer"] in ("yes", "no")
        ):
            b = bands[(r["site_id"], r["view_id"])]
            per_model[short_name(r["model"])][b].append(
                (r["site_id"], int(r["answer"] == "yes"), 1)
            )
    res["bands_roads"] = {}
    groups = (
        ("proprietary", PROPRIETARY),
        ("open", OPEN_WEIGHT),
        *((m, (m,)) for m in PROPRIETARY + OPEN_WEIGHT),
    )
    for name, ms in groups:
        res["bands_roads"][name] = {
            b: [
                *cluster_ci([x for m in ms for x in per_model[m][b]], rng),
                sum(x[2] for m in ms for x in per_model[m][b]),
            ]
            for b in BANDS
        }
    u = [x for x in unet["removal"] if x["condition"] == "orig"]
    res["bands_roads"]["unet"] = {
        b: [
            *cluster_ci(
                [
                    (x["site_id"], int(x["yes"]), 1)
                    for x in u
                    if bands[(x["site_id"], x["view_id"])] == b
                ],
                rng,
            ),
            sum(bands[(x["site_id"], x["view_id"])] == b for x in u),
        ]
        for b in BANDS
    }
    res["bands_roads"]["filter"] = {
        b: [
            *cluster_ci(
                [
                    (s, int(abs(oz[f"{s}|{v}|orig"]) > 3), 1)
                    for (s, v), bb in bands.items()
                    if bb == b
                ],
                rng,
            ),
            sum(bb == b for bb in bands.values()),
        ]
        for b in BANDS
    }
    print("band views:", res["band_views"])
    for k, v in res["bands_roads"].items():
        print(f"{k:28s}", {b: [round(100 * x, 1) for x in t[:3]] + [t[3]] for b, t in v.items()})

    # 2. Fixed footprint by class.
    sm = read_json(layout.manifests / "sweep.json")
    weff = defaultdict(list)
    for m in sm:
        if m["present"] and m["w_app_eff_px"]:
            weff[(m["target_class"], m["k"])].append(m["w_app_eff_px"])

    def committed_present(cls: str, ms: tuple[str, ...]) -> list[Row]:
        return [
            r
            for r in rows
            if r["set"] == "sweep"
            and r["target_class"] == cls
            and r["present"]
            and short_name(r["model"]) in ms
            and not r["format_failure"]
            and r["answer"] in ("yes", "no")
        ]

    res["sweep_class"] = {}
    for cls in ("road", "water", "field"):
        for k in (1, 8, 32):
            for name, ms in (("proprietary", PROPRIETARY), ("open", OPEN_WEIGHT)):
                it = [
                    (r["site_id"], int(r["answer"] == "yes"), 1)
                    for r in committed_present(cls, ms)
                    if int(r["k"]) == k
                ]
                res["sweep_class"][f"{cls}|{k}|{name}"] = [
                    *cluster_ci(it, rng),
                    len(it),
                    float(np.median(weff[(cls, k)])) if weff[(cls, k)] else None,
                ]
    for k, v in res["sweep_class"].items():
        print(
            "sweep",
            k,
            [round(100 * x, 1) for x in v[:3]],
            v[3],
            None if v[4] is None else round(v[4], 2),
        )
    # By each site's estimated apparent width, pooled over k in {1, 8, 32} (the levels every
    # model ran).
    wsite = {(m["site_id"], m["k"]): m["w_app_eff_px"] for m in sm if m["present"]}
    res["sweep_width"] = {}
    for cls in ("road", "water", "field"):
        for name, ms in (("proprietary", PROPRIETARY), ("open", OPEN_WEIGHT)):
            for bn, lo_, hi_ in WIDTH_BINS:
                it = [
                    (r["site_id"], int(r["answer"] == "yes"), 1)
                    for r in committed_present(cls, ms)
                    if int(r["k"]) in (1, 8, 32) and lo_ <= wsite[(r["site_id"], int(r["k"]))] < hi_
                ]
                res["sweep_width"][f"{cls}|{name}|{bn}"] = [
                    *cluster_ci(it, rng),
                    len(it),
                    len({s for s, _, _ in it}),
                ]
    for k, v in res["sweep_width"].items():
        print("width", k, [round(100 * x, 1) for x in v[:3]], v[3:])

    # 3. Cell indexing.
    road_cells = RoadCells(layout.masks)
    truth = {sv: road_cells(*sv) for sv in orig}
    res["indexing"] = {}
    for m in PROPRIETARY + OPEN_WEIGHT:
        rs = [
            r
            for r in rows
            if r["set"] == "removal"
            and r["condition"] == "orig"
            and short_name(r["model"]) == m
            and not r["format_failure"]
        ]
        cal = [r for r in rs if alt(r["view_id"]) == "a3km" and r["answer"] == "yes"]
        p0 = np.mean(
            [
                precision(
                    parse_cells(r["evidence_cells"], False), truth[(r["site_id"], r["view_id"])]
                )
                for r in cal
            ]
        )
        p1 = np.mean(
            [
                precision(
                    parse_cells(r["evidence_cells"], True), truth[(r["site_id"], r["view_id"])]
                )
                for r in cal
            ]
        )
        conv = bool(p1 > p0)
        ev = [r for r in rs if alt(r["view_id"]) != "a3km"]

        def scored(sel: list[Row], one_based: bool) -> list[tuple[str, float]]:
            return [
                (
                    r["site_id"],
                    apf1(
                        parse_cells(r["evidence_cells"], one_based),
                        truth[(r["site_id"], r["view_id"])],
                    ),
                )
                for r in sel
            ]

        a0, a1, ac = scored(rs, False), scored(rs, True), scored(ev, conv)
        cen = [(r["site_id"], apf1(CENTRE, truth[(r["site_id"], r["view_id"])])) for r in ev]
        # Site bootstrap of the difference (chosen reading minus centre baseline) on 8-24 km.
        by: defaultdict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
        for (s, a), (_, c) in zip(ac, cen, strict=True):
            by[s][0] += a
            by[s][1] += c
            by[s][2] += 1
        arr = np.array(list(by.values()))
        idx = rng.integers(0, len(arr), (B, len(arr)))
        d = (arr[idx, 0].sum(1) - arr[idx, 1].sum(1)) / arr[idx, 2].sum(1)
        index6 = sum(
            any(x in ("6", "6,") for x in str(c).split(","))
            for r in rs
            for c in (r["evidence_cells"] or [])
        )
        res["indexing"][m] = {
            "n": len(rs),
            "cal_n": len(cal),
            "cal_prec_zero": float(p0),
            "cal_prec_one": float(p1),
            "convention": "one" if conv else "zero",
            "apf1_zero_all": float(np.mean([a for _, a in a0])),
            "apf1_one_all": float(np.mean([a for _, a in a1])),
            "apf1_chosen_8_24": float(np.mean([a for _, a in ac])),
            "centre_8_24": float(np.mean([c for _, c in cen])),
            "diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "cells_with_index_6": int(index6),
        }
        print(
            "index",
            m,
            {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in res["indexing"][m].items()
            },
        )

    # 4. Context on audit-clean road-free images.
    key, clean = audit_clean_images(layout)
    res["clean_counts"] = {
        g: sum(key[i]["group"] == g for i in clean) for g in (*AUDIT_REMOVED, AUDIT_ROADFREE)
    }
    print("clean:", res["clean_counts"], len(clean))
    ans = answers_on_audited(rows)
    recs = []
    for i in clean:
        k = key[i]
        sc = cell_scores(audit_image_path(layout, i))
        pct = (sc.argsort(axis=None).argsort().reshape(GRID, GRID) + 0.5) / GRID**2
        for m in PROPRIETARY:
            r = ans[audit_condition(k)].get(m)
            if r is None or r["format_failure"] or r["answer"] != "yes":
                continue
            cells = [tuple(int(x) for x in c.split(",")) for c in parse_cells(r["evidence_cells"])]
            if cells:
                recs.append(
                    {
                        "img": i,
                        "site": k["site_id"],
                        "model": m,
                        "group": k["group"],
                        "cells": cells,
                        "pct": pct,
                    }
                )
    # Position-matched null: each model's own citation frequency over cells, pooled over images.
    freq = {m: np.zeros((GRID, GRID)) for m in PROPRIETARY}
    for x in recs:
        for c in x["cells"]:
            freq[x["model"]][c] += 1
    obs_l, exp_l = [], []
    for x in recs:
        f = freq[x["model"]] / freq[x["model"]].sum()
        obs_l.append(np.mean([x["pct"][c] for c in x["cells"]]))
        exp_l.append(float((f * x["pct"]).sum()))
    obs, exp = np.array(obs_l), np.array(exp_l)
    sites = np.array([x["site"] for x in recs])
    us = sorted(set(sites))
    idx = rng.integers(0, len(us), (B, len(us)))
    per = {s: (obs[sites == s] - exp[sites == s]) for s in us}
    boot = [np.concatenate([per[us[j]] for j in row]).mean() for row in idx]
    res["context_lines"] = {
        "answers": len(recs),
        "images": len({x["img"] for x in recs}),
        "sites": len(us),
        "obs_pct": float(obs.mean()),
        "null_pct": float(exp.mean()),
        "diff": float((obs - exp).mean()),
        "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "share_above_null": float(np.mean(obs > exp)),
    }
    for g in (*AUDIT_REMOVED, AUDIT_ROADFREE):
        sel = np.array([x["group"] == g for x in recs])
        if sel.any():
            res["context_lines"][g] = {
                "n": int(sel.sum()),
                "obs": float(obs[sel].mean()),
                "null": float(exp[sel].mean()),
            }
    print("context:", res["context_lines"])
    write_json(out_path, res)


if __name__ == "__main__":
    main()
