"""Kept-after-removal on the views where removal is verified (Sec. 5.1, Table removal,
Fig. headline a).

1. "Kept after removal" restricted to views where the filter verifies removal: the unedited
   road is detectable (|z| > 3, 5-10 px ring) and the removed one is not. Per model and altitude,
   with a site-cluster bootstrap interval at 24 km (2000 resamples, seed 2026), and pooled over
   models for verified and unverifiable views (the "174 of 176" in Table removal).
2. P(yes) against the road segment's filter |z| over unedited, removed and control images, for
   the proprietary and the open-weight models.
3. Range of the unedited filter z (2-6 px ring) on the new-biome sub-pixel views (Table regions).

Reads ``analysis/removal_checks.json``, ``manifests/regions/query.json`` and
``predictions/core/``; writes ``analysis/verified_removal.json``.

Usage:
    python -m experiments.analysis.verified_removal --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.common import (
    PROPRIETARY,
    Row,
    add_data_root_argument,
    frozen_removal,
    layout_from_args,
    load_predictions,
    outer_ring_z,
    read_json,
    short_name,
    write_json,
)

ALT_GROUPS = {"3-8": ("a3km", "a8km"), "16": ("a16km",), "24": ("a24km",)}
Z_BINS = [(0, 1), (1, 2), (2, 3), (3, 6), (6, 10), (10, 1e9)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "verified_removal.json"

    oz = outer_ring_z(layout)
    rem = frozen_removal(load_predictions(layout, "core"))

    def alt(v: str) -> str:
        return v.split("_")[1]

    def z(s: str, v: str, c: str) -> float | None:
        return oz.get(f"{s}|{v}|{c}")

    def verified(s: str, v: str) -> bool:
        before, after = z(s, v, "orig"), z(s, v, "rm3")
        return before is not None and abs(before) > 3 and after is not None and abs(after) <= 3

    rng = np.random.default_rng(2026)
    res: dict = {"kept_verified": {}, "pooled": {}}
    pool = {"verified": [0, 0], "unverifiable": [0, 0]}
    for m in sorted({r["model"] for r in rem}):
        by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
        for r in rem:
            if r["model"] == m:
                by[(r["site_id"], r["view_id"])][r["condition"]] = r
        pairs = [
            (k, v)
            for k, v in by.items()
            if "orig" in v
            and "rm3" in v
            and v["orig"]["answer"] == "yes"
            and not v["rm3"]["format_failure"]
        ]
        out: dict = {}
        for g, alts in ALT_GROUPS.items():
            sel = [
                (k, int(v["rm3"]["answer"] == "yes"))
                for k, v in pairs
                if alt(k[1]) in alts and verified(*k)
            ]
            out[g] = [sum(x for _, x in sel), len(sel)]
            if g == "24" and sel:
                bys = defaultdict(list)
                for (s, _), x in sel:
                    bys[s].append(x)
                sites = list(bys)
                bs = [
                    np.mean([x for s in rng.choice(sites, len(sites)) for x in bys[s]])
                    for _ in range(2000)
                ]
                out["24_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        for k, v in pairs:
            label = "verified" if verified(*k) else "unverifiable"
            pool[label][0] += v["rm3"]["answer"] == "yes"
            pool[label][1] += 1
        res["kept_verified"][short_name(m)] = out
        print(
            f"{short_name(m):30s}",
            {g: f"{out[g][0]}/{out[g][1]}" for g in ALT_GROUPS},
            "24km CI",
            np.round(out.get("24_ci", []), 2),
        )
    res["pooled"] = pool
    print("pooled kept:", pool)
    n_unv = sum(1 for k in {(r["site_id"], r["view_id"]) for r in rem} if not verified(*k))
    res["n_unverifiable_views"] = n_unv
    print("views where removal cannot be verified:", n_unv)

    # 2. P(yes) against |z|.
    res["yes_by_z"] = {}
    for fam in ("proprietary", "open-weight"):
        cnt = {b: [0, 0] for b in Z_BINS}
        for r in rem:
            if (
                r["condition"] not in ("orig", "rm3", "ctl1")
                or r["format_failure"]
                or r["answer"] not in ("yes", "no")
            ):
                continue
            if (short_name(r["model"]) in PROPRIETARY) != (fam == "proprietary"):
                continue
            zz = z(r["site_id"], r["view_id"], r["condition"])
            if zz is None:
                continue
            for b in Z_BINS:
                if b[0] <= abs(zz) < b[1]:
                    cnt[b][0] += r["answer"] == "yes"
                    cnt[b][1] += 1
        res["yes_by_z"][fam] = {
            f"{b[0]}-{b[1] if b[1] < 1e8 else 'inf'}": v for b, v in cnt.items()
        }
        print(
            fam,
            {k: f"{a}/{n}={a / n:.3f}" for k, (a, n) in res["yes_by_z"][fam].items() if n},
        )

    # 3. New-biome sub-pixel z range.
    man = read_json(layout.manifests / "regions" / "query.json")
    zs = [
        m.get("mf_z")
        for m in man
        if m.get("condition") == "orig" and m.get("w_app_px") is not None and m["w_app_px"] < 1
    ]
    zs = [x for x in zs if x is not None]
    res["regions_subpixel_orig_z"] = [
        len(zs),
        float(min(map(abs, zs))) if zs else None,
        float(max(map(abs, zs))) if zs else None,
    ]
    print("new-biome sub-pixel unedited |z| (n, min, max):", res["regions_subpixel_orig_z"])
    write_json(out_path, res)


if __name__ == "__main__":
    main()
