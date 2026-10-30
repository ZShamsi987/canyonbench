"""Every cell of the coarsening and removal experiments for Qwen3-VL-8B (App. Tables sweepfull
and removalfull, App. Fig. sweep).

Qwen3-VL-8B is the self-served model that ran every condition: the coarsening set under the
neutral and the abstention-licensing prompt, and all four removal conditions. For each cell it
reports "yes" over committed answers (Wilson 95% interval), abstentions, format failures and
the answer each malformed response had already begun. Removal cells add the 2-6 px ring
matched-filter detections (|z| > 3) and the held-out U-Net's detections; it also reports
paired "still yes after the edit" counts and the share of cited cells on the mapped road.

Reads ``predictions/core/qwen_qwen3-vl-8b-instruct.jsonl``, ``reference/unet.json``,
``manifests/removal.json`` and ``masks/``; writes ``analysis/qwen8b_summary.json``.

Usage:
    python -m experiments.analysis.summarize_qwen8b --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.common import (
    GRID,
    RoadCells,
    Row,
    add_data_root_argument,
    layout_from_args,
    read_json,
    read_jsonl,
    wilson,
    write_json,
)

# Class-level true widths of the main set (Sec. 3, recovered on the full tiles), metres.
W_TRUE = {"road": 11.6, "water": 119.8, "field": 51.2}
G3 = 2.129  # 3 km nadir GSD, m/px
ANSWER_RE = re.compile(r'"answer"\s*:\s*"(yes|no|abstain)"')
ALTS = {"a3km": "3 km", "a8km": "8 km", "a16km": "16 km", "a24km": "24 km"}
GROUPS = (
    ("sub-pixel (24 km)", {"a24km"}),
    ("16 km", {"a16km"}),
    ("resolved (3-8 km)", {"a3km", "a8km"}),
)


def started_answer(r: Row) -> str | None:
    """Answer field a malformed response had already emitted (sensitivity only)."""

    m = ANSWER_RE.search(r.get("raw") or "")
    return m.group(1) if m else None


def tally(rs: list[Row]) -> dict:
    parsed = [r for r in rs if not r["format_failure"]]
    failed = [r for r in rs if r["format_failure"]]
    started = [started_answer(r) for r in failed]
    committed = [r for r in parsed if r["answer"] in ("yes", "no")]
    yes = sum(r["answer"] == "yes" for r in committed)
    ab = sum(r["answer"] == "abstain" for r in parsed)
    lo, hi = wilson(yes, len(committed))
    conf = [r["confidence"] for r in committed if r["answer"] == "yes"]
    return {
        "n": len(rs),
        "parsed": len(parsed),
        "format_fail": len(rs) - len(parsed),
        "committed": len(committed),
        "yes": yes,
        "yes_rate": yes / len(committed) if committed else None,
        "ci": [lo, hi],
        "abstain": ab,
        "abstain_rate": ab / len(parsed) if parsed else None,
        "yes_of_parsed": (yes / len(parsed)) if parsed else None,
        "mean_conf_yes": float(np.mean(conf)) if conf else None,
        "ff_started": {a: started.count(a) for a in ("yes", "no", "abstain", None)},
    }


def fmt(t: dict) -> str:
    yr = "  -  " if t["yes_rate"] is None else f"{100 * t['yes_rate']:5.1f}"
    ar = "  -  " if t["abstain_rate"] is None else f"{100 * t['abstain_rate']:5.1f}"
    st = t["ff_started"]
    return (
        f"yes {t['yes']:3d}/{t['committed']:3d} = {yr}%  abst {ar}%  "
        f"ff {t['format_fail']:2d}/{t['n']:3d}"
        f" (started y{st['yes']} n{st['no']} a{st['abstain']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--masks", type=Path, default=None, help="default: followup/masks")
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "qwen8b_summary.json"

    rows = read_jsonl(layout.prediction_file("core", "qwen/qwen3-vl-8b-instruct"))
    unet = read_json(layout.reference / "unet.json")
    out: dict = {}

    # Fixed-footprint coarsening.
    print("=== fixed-footprint coarsening (Qwen3-VL-8B) ===")
    out["sweep"] = {}
    for pid in ("neutral_presence_v4", "uncertainty_aware_v4"):
        print(f"-- prompt {pid}")
        for cls in ("road", "water", "field"):
            for present in (True, False):
                for k in (1, 2, 4, 8, 16, 32, 64, 128):
                    rs = [
                        r
                        for r in rows
                        if r["set"] == "sweep"
                        and r["prompt_id"] == pid
                        and r["target_class"] == cls
                        and r["present"] == present
                        and r["k"] == k
                    ]
                    if not rs:
                        continue
                    t = tally(rs)
                    t["w_app_eff"] = W_TRUE[cls] / (G3 * k) if present else None
                    out["sweep"][f"{pid}|{cls}|{int(present)}|{k}"] = t
                    wa = f"w_app={t['w_app_eff']:6.2f}" if present else " " * 12
                    label = "pos" if present else "neg"
                    print(f"  {cls:5s} {label} k={k:3d} gsd={G3 * k:6.1f} {wa}  {fmt(t)}")

    # U-Net on the coarsening set (held-out road sites).
    u: defaultdict[tuple[bool, int], list[int]] = defaultdict(lambda: [0, 0])
    for r in unet["sweep"]:
        u[(r["present"], r["k"])][0] += r["yes"]
        u[(r["present"], r["k"])][1] += 1
    out["unet_sweep"] = {f"{int(p)}|{k}": v for (p, k), v in u.items()}

    # Verified removal.
    print("\n=== verified removal (Qwen3-VL-8B, neutral prompt) ===")
    man = {
        (m["site_id"], m["view_id"], m["condition"]): m
        for m in read_json(layout.manifests / "removal.json")
    }
    rem = [r for r in rows if r["set"] == "removal"]
    out["removal"] = {}
    for alt, name in ALTS.items():
        for cond in ("orig", "rm1", "rm3", "ctl1"):
            rs = [r for r in rem if r["view_id"].split("_")[1] == alt and r["condition"] == cond]
            t = tally(rs)
            zs = [
                abs(man[(r["site_id"], r["view_id"], cond)]["mf_z"])
                for r in rs
                if man[(r["site_id"], r["view_id"], cond)]["mf_z"] is not None
            ]
            t["mf_median_absz"] = float(np.median(zs)) if zs else None
            t["mf_detect"] = [int(sum(z > 3 for z in zs)), len(zs)]
            ur = [
                x
                for x in unet["removal"]
                if x["view_id"].split("_")[1] == alt and x["condition"] == cond
            ]
            t["unet"] = [int(sum(x["yes"] for x in ur)), len(ur)]
            out["removal"][f"{alt}|{cond}"] = t
            cf = "  -  " if t["mean_conf_yes"] is None else f"{t['mean_conf_yes']:5.1f}"
            print(
                f"  {name:5s} {cond:5s} {fmt(t)}  conf(yes) {cf}  "
                f"MF |z|>3 {t['mf_detect'][0]:2d}/{t['mf_detect'][1]:2d} "
                f"(med {t['mf_median_absz']:.1f})  U-Net {t['unet'][0]}/{t['unet'][1]}"
            )

    # Paired: of views answered "yes" unedited, the share still "yes" after each edit.
    print("\n-- paired: of views answered 'yes' when unedited, share still 'yes' after the edit")
    by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
    for r in rem:
        by[(r["site_id"], r["view_id"])][r["condition"]] = r
    out["paired"] = {}
    for group, alts in GROUPS:
        for cond in ("rm1", "rm3", "ctl1"):
            pairs = [
                v
                for (_, vid), v in by.items()
                if vid.split("_")[1] in alts
                and "orig" in v
                and cond in v
                and v["orig"]["answer"] == "yes"
                and not v[cond]["format_failure"]
            ]
            still = sum(v[cond]["answer"] == "yes" for v in pairs)
            out["paired"][f"{group}|{cond}"] = [still, len(pairs)]
            print(f"  {group:18s} {cond:5s} still yes {still}/{len(pairs)}")

    # Share of cited cells (yes answers) that contain the mapped road.
    print("\n-- evidence cells: share of cited cells (yes answers) that contain the mapped road")
    road_cells = RoadCells(args.masks or layout.masks)
    out["cells"] = {}
    for group, alts in GROUPS:
        for cond in ("orig", "rm3", "ctl1"):
            hit = tot = 0
            chance = []
            for r in rem:
                if (
                    r["view_id"].split("_")[1] not in alts
                    or r["condition"] != cond
                    or r["answer"] != "yes"
                ):
                    continue
                rc = road_cells(r["site_id"], r["view_id"])
                cells = r["evidence_cells"] or []
                hit += sum(c in rc for c in cells)
                tot += len(cells)
                chance.append(len(rc) / GRID / GRID)
            out["cells"][f"{group}|{cond}"] = [hit, tot, float(np.mean(chance)) if chance else None]
            if tot:
                print(
                    f"  {group:18s} {cond:5s} on-road {hit}/{tot} = {100 * hit / tot:5.1f}%  "
                    f"(chance {100 * np.mean(chance):5.1f}%)"
                )

    write_json(out_path, out)
    print("\nwrote", out_path)


if __name__ == "__main__":
    main()
