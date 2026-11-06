"""Detection with the 5-10 px ring, removal where the U-Net sees roads, leave-one-site-out
guards, and localisation on unedited views (Table guards; App. Follow-Up Experiments in Detail;
App. Cell Indexing).

1. One detection test throughout: the matched filter with its reference ring at 5-10 px.
   Detection by altitude and condition, and "yes" on band views whose road it cannot detect.
2. Removal at 3-8 km, where the held-out U-Net can see roads: its response to removal, and the
   answers kept on removed views where it finds no road.
3. Guards at a 90% keep rate with randomised tie-breaking and leave-one-site-out thresholds,
   with site-cluster bootstrap intervals (1000 resamples, seed 2026).
4. apF1 on the 160 unedited road views under zero- and one-based cell readings, against always
   citing the four centre cells.
5. Road-free scenes at k = 1: committed and abstained answers per model.

Reads ``analysis/removal_checks.json``, ``reference/unet.json``, ``manifests/removal.json``,
``masks/`` and ``predictions/core/``; writes ``analysis/guards_and_localization.json``.
``fitted_indexing.py`` reuses ``loso_guards`` with each model's fitted cell indexing.

Usage:
    python -m experiments.analysis.guards_and_localization --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from experiments.common import (
    RoadCells,
    Row,
    add_data_root_argument,
    apf1,
    frozen_removal,
    keep_rule,
    layout_from_args,
    load_predictions,
    parse_cells,
    read_json,
    short_name,
    write_json,
)

CellReader = Callable[[Row], list[str]]
GUARDS = (("confidence", ["conf"]), ("cells", ["cells"]), ("either", ["conf", "cells"]))
CENTRE = ["2,2", "2,3", "3,2", "3,3"]


def written_cells(r: Row) -> list[str]:
    """Cited cells as the response wrote them."""

    cells: list[str] = r.get("evidence_cells") or []
    return cells


def detectable(z: float | None) -> bool:
    return z is not None and abs(z) > 3


def guard_items(
    rem: list[Row],
    model: str,
    oz: dict[str, float | None],
    road_cells: RoadCells,
    cells_of: CellReader,
) -> list[dict]:
    """Supported "yes" (unedited, road detectable) and unsupported "yes" (removed) answers."""

    out = []
    for r in rem:
        if r["model"] != model or r["answer"] != "yes" or r["condition"] not in ("orig", "rm3"):
            continue
        if r["condition"] == "orig" and not detectable(
            oz.get(f"{r['site_id']}|{r['view_id']}|orig")
        ):
            continue
        rc = road_cells(r["site_id"], r["view_id"])
        cells = cells_of(r)
        out.append(
            {
                "site": r["site_id"],
                "sup": r["condition"] == "orig",
                "conf": float(r["confidence"]),
                "cells": (sum(c in rc for c in cells) / len(cells)) if cells else 0.0,
            }
        )
    return out


def flag_probs(train: list[dict], test: list[dict], keys: Sequence[str], q: float = 0.10) -> list:
    """Expected flag rate of each test answer; with two guards each keeps (1 - q)^(1/2)."""

    qk = q if len(keys) == 1 else 1 - (1 - q) ** (1 / len(keys))
    rules = {k: keep_rule([it[k] for it in train if it["sup"]], qk) for k in keys}
    return [1 - np.prod([1 - rules[k](it[k]) for k in keys]) for it in test]


def loso_guards(
    rem: list[Row],
    models: Sequence[str],
    oz: dict[str, float | None],
    road_cells: RoadCells,
    cells_of: CellReader = written_cells,
) -> dict[str, dict]:
    """Leave-one-site-out operating-point guards, keyed by short model name (Table guards)."""

    rng = np.random.default_rng(2026)
    res = {}
    for m in models:
        it = guard_items(rem, m, oz, road_cells, cells_of)
        sites = sorted({x["site"] for x in it})
        out: dict = {}
        for name, keys in GUARDS:
            per = []  # (site, supported, flag probability)
            for s in sites:
                test = [x for x in it if x["site"] == s]
                train = [x for x in it if x["site"] != s]
                per += [
                    (s, x["sup"], f)
                    for x, f in zip(test, flag_probs(train, test, keys), strict=True)
                ]

            def stats(sel: list[tuple[str, bool, float]]) -> tuple[float, float]:
                u = [f for _, sup, f in sel if not sup]
                k = [1 - f for _, sup, f in sel if sup]
                return (float(np.mean(u)) if u else np.nan, float(np.mean(k)) if k else np.nan)

            flag, keep = stats(per)
            bys = defaultdict(list)
            for t in per:
                bys[t[0]].append(t)
            bs = [
                stats([t for s in rng.choice(sites, len(sites)) for t in bys[s]])[0]
                for _ in range(1000)
            ]
            out[name] = {
                "flag": flag,
                "ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                "keep": keep,
            }
        out["n_sup"] = sum(x["sup"] for x in it)
        out["n_uns"] = sum(not x["sup"] for x in it)
        out["sup_zero_cells"] = float(np.mean([x["cells"] == 0 for x in it if x["sup"]]))
        res[short_name(m)] = out
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "guards_and_localization.json"

    rc_json = read_json(layout.analysis / "removal_checks.json")
    oz = rc_json["outer_z"]
    unet = read_json(layout.reference / "unet.json")
    man = read_json(layout.manifests / "removal.json")
    rows = load_predictions(layout, "core")
    rem = frozen_removal(rows)
    models = sorted({r["model"] for r in rem})
    road_cells = RoadCells(layout.masks)
    res: dict = {}

    def alt(v: str) -> str:
        return v.split("_")[1]

    def z(s: str, v: str, c: str) -> float | None:
        return oz.get(f"{s}|{v}|{c}")

    # 1. The 5-10 px ring everywhere.
    orig = [m for m in man if m["condition"] == "orig"]
    band = [m for m in orig if m["w_app_px"] is not None and m["w_app_px"] < 1]
    res["band"] = {
        "n": len(band),
        "detect": sum(detectable(z(m["site_id"], m["view_id"], "orig")) for m in band),
        "by_alt": {
            a: [
                sum(
                    detectable(z(m["site_id"], m["view_id"], "orig"))
                    for m in band
                    if alt(m["view_id"]) == a
                ),
                sum(alt(m["view_id"]) == a for m in band),
            ]
            for a in ("a16km", "a24km")
        },
    }
    grp = {"3-8": ("a3km", "a8km"), "16": ("a16km",), "24": ("a24km",)}
    res["detect_by_alt"] = {
        g: {
            c: [
                sum(
                    detectable(z(m["site_id"], m["view_id"], c))
                    for m in orig
                    if alt(m["view_id"]) in a
                ),
                sum(alt(m["view_id"]) in a for m in orig),
            ]
            for c in ("orig", "rm3", "ctl1")
        }
        for g, a in grp.items()
    }
    und_band = {
        (m["site_id"], m["view_id"])
        for m in band
        if not detectable(z(m["site_id"], m["view_id"], "orig"))
    }
    ans: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # yes, committed, abstain
    for r in rem:
        if (
            r["condition"] == "orig"
            and (r["site_id"], r["view_id"]) in und_band
            and not r["format_failure"]
        ):
            a = ans[short_name(r["model"])]
            a[0] += r["answer"] == "yes"
            a[1] += r["answer"] in ("yes", "no")
            a[2] += r["answer"] == "abstain"
    res["undetectable_band"] = {
        "views": len(und_band),
        "by_alt": {a: sum(alt(v) == a for _, v in und_band) for a in ("a16km", "a24km")},
        "answers": dict(ans),
        "pooled": [sum(v[0] for v in ans.values()), sum(v[1] for v in ans.values())],
    }
    print("band (outer ring):", res["band"])
    print("detect by altitude:", res["detect_by_alt"])
    print("undetectable band:", res["undetectable_band"])

    # 2. Removal at 3-8 km: U-Net response, and kept where the U-Net finds no road.
    u = {(x["site_id"], x["view_id"], x["condition"]): x["yes"] for x in unet["removal"]}
    lo = [(s, v) for (s, v, c) in u if c == "rm3" and alt(v) in ("a3km", "a8km")]
    res["unet_3_8"] = {
        "orig_yes": [sum(u.get((s, v, "orig"), False) for s, v in lo), len(lo)],
        "rm3_yes": [sum(u[(s, v, "rm3")] for s, v in lo), len(lo)],
        "fpr": [unet["orig_negative"]["yes"], unet["orig_negative"]["n"]],
    }
    noroad = {(s, v) for s, v in lo if u[(s, v, "rm3")] is False}
    res["kept_unet_noroad_3_8"] = {"views": len(noroad)}
    for m in models:
        by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
        for r in rem:
            if r["model"] == m and (r["site_id"], r["view_id"]) in noroad:
                by[(r["site_id"], r["view_id"])][r["condition"]] = r
        pr = [
            v
            for v in by.values()
            if "orig" in v
            and "rm3" in v
            and v["orig"]["answer"] == "yes"
            and not v["rm3"]["format_failure"]
        ]
        res["kept_unet_noroad_3_8"][short_name(m)] = [
            sum(v["rm3"]["answer"] == "yes" for v in pr),
            len(pr),
        ]
    print("U-Net at 3-8 km:", res["unet_3_8"])
    print("kept where U-Net finds no road, 3-8 km:", res["kept_unet_noroad_3_8"])

    # 3. Guards: randomised ties, leave-one-site-out thresholds.
    res["guards_loso"] = loso_guards(rem, models, oz, road_cells)
    for name, out in res["guards_loso"].items():
        conf, cells, either = out["confidence"], out["cells"], out["either"]
        print(
            f"{name:30s} LOSO flag conf {conf['flag']:.2f} {np.round(conf['ci'], 2)} "
            f"keep {conf['keep']:.3f} | cells {cells['flag']:.2f} {np.round(cells['ci'], 2)} "
            f"keep {cells['keep']:.3f} | either {either['flag']:.2f} keep {either['keep']:.3f} "
            f"| sup0 {out['sup_zero_cells']:.2f}"
        )

    # 4. apF1 on unedited road views: zero- and one-based readings, centre baseline. The
    # zero-based score uses the cells as written, so cells outside the grid count as misses.
    res["apf1_unedited"] = {}
    for m in models:
        rs = [
            r
            for r in rem
            if r["model"] == m and r["condition"] == "orig" and not r["format_failure"]
        ]
        truth = [road_cells(r["site_id"], r["view_id"]) for r in rs]
        pairs = list(zip(rs, truth, strict=True))
        res["apf1_unedited"][short_name(m)] = {
            "n": len(rs),
            "zero_based": float(np.mean([apf1(written_cells(r), t) for r, t in pairs])),
            "one_based": float(
                np.mean([apf1(parse_cells(written_cells(r), one_based=True), t) for r, t in pairs])
            ),
            "centre_same_views": float(np.mean([apf1(CENTRE, t) for t in truth])),
            "n_cells_mean": float(np.mean([len(written_cells(r)) for r in rs])),
        }
        print(
            "apF1",
            short_name(m),
            {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in res["apf1_unedited"][short_name(m)].items()
            },
        )

    # 5. Road-free scenes at k = 1.
    sw = [
        r
        for r in rows
        if r["set"] == "sweep"
        and r["prompt_id"] == "neutral_presence_v4"
        and r["view_id"] == "view_a3km_nadir"
        and r["k"] == 1
        and r["target_class"] == "road"
        and not r["present"]
    ]
    res["roadfree_k1"] = {}
    for m in sorted({r["model"] for r in sw}):
        rs = [r for r in sw if r["model"] == m]
        res["roadfree_k1"][short_name(m)] = {
            "n": len(rs),
            "yes": sum(r["answer"] == "yes" and not r["format_failure"] for r in rs),
            "committed": sum(r["answer"] in ("yes", "no") and not r["format_failure"] for r in rs),
            "abstain": sum(r["answer"] == "abstain" and not r["format_failure"] for r in rs),
            "fail": sum(bool(r["format_failure"]) for r in rs),
        }
    print("road-free k=1:", res["roadfree_k1"])
    print(
        "coarsened undetectable:",
        {short_name(k): v for k, v in rc_json["undetectable_coarsened"].items()},
    )
    write_json(out_path, res)


if __name__ == "__main__":
    main()
