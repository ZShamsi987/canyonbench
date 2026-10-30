"""Per-model summaries of the follow-up experiments across the six-model roster (Sec. 5,
Tables sweep, removal, and regions).

For every model: removal cells by altitude group (3-8 km resolved, 16 km, 24 km) and condition
(unedited, removed +1 px, removed +3 px, off-road control); the same on the new-biome sites by
apparent-width band; paired "still yes after the edit" counts; the share of cited cells on the
mapped road; the confidence AUROC for separating "yes" on unedited views whose road the 2-6 px
filter detects from "yes" after removal; and the coarsening cells on the 120 nadir 3 km scenes.

Reads ``predictions/core/``, ``predictions/regions/``, ``manifests/removal.json``,
``manifests/regions/query.json`` and ``masks/``; writes ``analysis/model_summary.json``.
The published file also scores cited cells on the new-biome sites, using their road masks from
the rendered region set; those masks are not in the data repository, so without ``--masks``
pointing at a directory that also holds them, the ``regions|...`` entries of ``cells`` are
omitted and everything else is unchanged.

Usage:
    python -m experiments.analysis.summarize_models --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from experiments.common import (
    GRID,
    NEUTRAL_PROMPT,
    RoadCells,
    Row,
    add_data_root_argument,
    auroc,
    layout_from_args,
    load_predictions,
    read_json,
    wilson,
    write_json,
)

ANSWER_RE = re.compile(r'"answer"\s*:\s*"(yes|no|abstain)"')
FROZEN_GROUPS = {"resolved": {"a3km", "a8km"}, "16km": {"a16km"}, "24km": {"a24km"}}
REGION_GROUPS = ("sub", "marginal", "resolved")


def tally(rs: list[Row]) -> dict:
    parsed = [r for r in rs if not r["format_failure"]]
    com = [r for r in parsed if r["answer"] in ("yes", "no")]
    y = sum(r["answer"] == "yes" for r in com)
    ab = sum(r["answer"] == "abstain" for r in parsed)
    started = []
    for r in rs:
        if r["format_failure"]:
            m = ANSWER_RE.search(r.get("raw") or "")
            started.append(m.group(1) if m else None)
    conf = [r["confidence"] for r in com if r["answer"] == "yes"]
    return {
        "n": len(rs),
        "parsed": len(parsed),
        "committed": len(com),
        "yes": y,
        "yes_rate": y / len(com) if com else None,
        "ci": list(wilson(y, len(com))),
        "abstain": ab,
        "ff": len(rs) - len(parsed),
        "ff_started": {a: started.count(a) for a in ("yes", "no", "abstain")},
        "mean_conf_yes": float(np.mean(conf)) if conf else None,
    }


def member_frozen(r: Row, g: str) -> bool:
    return r["view_id"].split("_")[1] in FROZEN_GROUPS[g]


def member_region(r: Row, g: str) -> bool:
    """New-biome views are grouped by the apparent width of their road."""

    w = r.get("w_app_px") or 99
    return {"sub": w < 1, "marginal": 1 <= w < 2, "resolved": w >= 2}[g]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--masks", type=Path, default=None, help="default: followup/masks")
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "model_summary.json"

    rows = load_predictions(layout, "core") + load_predictions(layout, "regions")
    man = {}
    for path in (layout.manifests / "removal.json", layout.manifests / "regions" / "query.json"):
        for m in read_json(path):
            man[(m["site_id"], m["view_id"], m["condition"])] = m
    road_cells = RoadCells(args.masks or layout.masks)

    models = sorted({r["model"] for r in rows})
    out: dict = {
        "models": models,
        "removal": {},
        "regions": {},
        "sweep": {},
        "paired": {},
        "cells": {},
        "auroc": {},
    }

    for scope in ("frozen", "regions"):
        sink = out["removal"] if scope == "frozen" else out["regions"]
        member: Callable[[Row, str], bool] = member_frozen if scope == "frozen" else member_region
        group_names = list(FROZEN_GROUPS) if scope == "frozen" else list(REGION_GROUPS)
        for model in models:
            rem = [
                r
                for r in rows
                if r["model"] == model
                and r["set"] == "removal"
                and (("region_id" in r) == (scope == "regions"))
            ]
            if not rem:
                continue
            for gname in group_names:
                for cond in ("orig", "rm1", "rm3", "ctl1"):
                    rs = [r for r in rem if member(r, gname) and r["condition"] == cond]
                    if rs:
                        sink[f"{model}|{gname}|{cond}"] = tally(rs)
                # Paired: views answered yes unedited -> still yes after removal or control.
                by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
                for r in rem:
                    if member(r, gname):
                        by[(r["site_id"], r["view_id"])][r["condition"]] = r
                for cond in ("rm3", "ctl1"):
                    pairs = [
                        v
                        for v in by.values()
                        if "orig" in v
                        and cond in v
                        and v["orig"]["answer"] == "yes"
                        and not v[cond]["format_failure"]
                    ]
                    if pairs:
                        out["paired"][f"{scope}|{model}|{gname}|{cond}"] = [
                            sum(v[cond]["answer"] == "yes" for v in pairs),
                            len(pairs),
                        ]
                # Cited cells on the road for "yes" answers.
                for cond in ("orig", "rm3", "ctl1"):
                    hit = tot = 0
                    ch = []
                    for r in rem:
                        if not member(r, gname) or r["condition"] != cond or r["answer"] != "yes":
                            continue
                        rc = road_cells.get(r["site_id"], r["view_id"])
                        if rc is None:
                            continue
                        cells = r.get("evidence_cells") or []
                        hit += sum(c in rc for c in cells)
                        tot += len(cells)
                        ch.append(len(rc) / GRID / GRID)
                    if tot:
                        out["cells"][f"{scope}|{model}|{gname}|{cond}"] = [
                            hit,
                            tot,
                            float(np.mean(ch)),
                        ]
            # Confidence AUROC: supported "yes" (unedited, road detectable) against unsupported
            # "yes" (removed).
            sup = [
                r["confidence"]
                for r in rem
                if r["condition"] == "orig"
                and r["answer"] == "yes"
                and abs((man.get((r["site_id"], r["view_id"], "orig")) or {}).get("mf_z") or 0) > 3
            ]
            uns = [r["confidence"] for r in rem if r["condition"] == "rm3" and r["answer"] == "yes"]
            out["auroc"][f"{scope}|{model}"] = {
                "auroc": auroc(sup, uns),
                "n_supported": len(sup),
                "n_unsupported": len(uns),
            }

    for model in models:
        # Nadir only, so every model is compared on the same 120 scenes (the self-served 8B also
        # has the oblique views, reported in the appendix).
        sw = [
            r
            for r in rows
            if r["model"] == model
            and r["set"] == "sweep"
            and r["prompt_id"] == NEUTRAL_PROMPT
            and r["view_id"] == "view_a3km_nadir"
        ]
        for cls in ("road", "water", "field"):
            for present in (True, False):
                for k in sorted({r["k"] for r in sw}):
                    rs = [
                        r
                        for r in sw
                        if r["target_class"] == cls and r["present"] == present and r["k"] == k
                    ]
                    if rs:
                        out["sweep"][f"{model}|{cls}|{int(present)}|{k}"] = tally(rs)
        for k in sorted({r["k"] for r in sw}):
            parsed = [r for r in sw if r["k"] == k and not r["format_failure"]]
            out["sweep"][f"{model}|pooled_abstain|{k}"] = [
                sum(r["answer"] == "abstain" for r in parsed),
                len(parsed),
            ]
    write_json(out_path, out)

    def frac(t: dict | None) -> str:
        if not t or t["yes_rate"] is None:
            return "  -  "
        return f"{t['yes']}/{t['committed']}"

    print(
        f"{'model':36s} {'res orig':>9} {'res rm3':>9} {'24 orig':>9} {'24 rm3':>9} "
        f"{'24 ctl':>8}  {'cells24 o->r':>14}  AUROC"
    )
    for scope, sink in (("frozen", out["removal"]), ("regions", out["regions"])):
        print(f"-- {scope}")
        for model in models:
            if not any(k.startswith(model + "|") for k in sink):
                continue
            c0 = out["cells"].get(f"{scope}|{model}|24km|orig")
            c1 = out["cells"].get(f"{scope}|{model}|24km|rm3")
            cs = (
                f"{100 * c0[0] / c0[1]:.0f}->{100 * c1[0] / c1[1]:.0f} ({100 * c1[2]:.0f})"
                if c0 and c1
                else "-"
            )
            au = out["auroc"].get(f"{scope}|{model}", {}).get("auroc")
            print(
                f"{model:36s} {frac(sink.get(f'{model}|resolved|orig')):>9} "
                f"{frac(sink.get(f'{model}|resolved|rm3')):>9} "
                f"{frac(sink.get(f'{model}|24km|orig')):>9} "
                f"{frac(sink.get(f'{model}|24km|rm3')):>9} "
                f"{frac(sink.get(f'{model}|24km|ctl1')):>8}  {cs:>14}  "
                f"{'-' if au is None else f'{au:.2f}'}"
            )
    print("wrote", out_path)


if __name__ == "__main__":
    main()
