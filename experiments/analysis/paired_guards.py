"""Paired guard evaluation: do the guards detect removal? (Sec. 6, Table guardpairs; App.
Table guardpairsfull; Sec. 5.1 "Road-free images".)

For each view, a guard's flag on the unedited "yes" answer is compared with its flag on the
"yes" answer after removal: a guard detects removal only if it flags the second more often than
the first. Thresholds are fit leave-one-site-out on filter-supported unedited "yes" answers to
keep 90% (ties broken at random, so entries are expected flag rates). Two view sets: the 128
views where the filter verifies removal, and the 22 removed views both auditors judge
road-free; results are split by altitude (3-8, 16, 24 km). Also reports "yes" over parsed
answers on the 41 audit-clean images.

Reads ``analysis/removal_checks.json``, ``audit/key.csv``, ``audit/responses.csv``,
``masks/`` and ``predictions/core/``; writes ``analysis/paired_guards.json``.
``fitted_indexing.py`` reuses ``paired_guard_rates`` with each model's fitted cell indexing.

Usage:
    python -m experiments.analysis.paired_guards --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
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
    short_name,
    write_json,
)

CellReader = Callable[[Row], list[str]]
View = tuple[str, str]


def written_cells(r: Row) -> list[str]:
    cells: list[str] = r.get("evidence_cells") or []
    return cells


def detectable(z: float | None) -> bool:
    return z is not None and abs(z) > 3


def alt_group(view: str) -> str:
    return "24" if "a24km" in view else ("16" if "a16km" in view else "3-8")


def removal_by_view(rem: list[Row]) -> defaultdict[tuple[str, str, str], dict[str, Row]]:
    """(site, view, condition) -> short model name -> row."""

    rm: defaultdict[tuple[str, str, str], dict[str, Row]] = defaultdict(dict)
    for r in rem:
        rm[(r["site_id"], r["view_id"], r["condition"])][short_name(r["model"])] = r
    return rm


def verified_views(
    rm: dict[tuple[str, str, str], dict[str, Row]], oz: dict[str, float | None]
) -> tuple[list[View], list[View]]:
    """All removal views, and those where the filter verifies removal."""

    def z(s: str, v: str, c: str) -> float | None:
        return oz.get(f"{s}|{v}|{c}")

    views = sorted({(s, v) for (s, v, _) in rm})
    verified = [
        (s, v)
        for s, v in views
        if detectable(z(s, v, "orig"))
        and z(s, v, "rm3") is not None
        and not detectable(z(s, v, "rm3"))
    ]
    return views, verified


def paired_guard_rates(
    rm: defaultdict[tuple[str, str, str], dict[str, Row]],
    models: Sequence[str],
    views: list[View],
    view_sets: Sequence[tuple[str, list[View]]],
    oz: dict[str, float | None],
    road_cells: RoadCells,
    cells_of: CellReader = written_cells,
) -> dict[str, dict]:
    """Per model and guard: expected flags [sum, n] before and after removal, by altitude."""

    def score(r: Row, kind: str) -> float:
        if kind == "conf":
            return float(r["confidence"])
        cells = cells_of(r)
        rc = road_cells(r["site_id"], r["view_id"])
        return (sum(c in rc for c in cells) / len(cells)) if cells else 0.0

    paired = {}
    for m in models:
        sup = [
            (s, v, rm[(s, v, "orig")][m])
            for s, v in views
            if m in rm[(s, v, "orig")]
            and rm[(s, v, "orig")][m]["answer"] == "yes"
            and detectable(oz.get(f"{s}|{v}|orig"))
        ]
        out = {}
        for kind in ("conf", "cells"):
            for setname, vs in view_sets:
                acc: defaultdict[str, dict[str, list[float]]] = defaultdict(
                    lambda: {"before": [], "after": []}
                )
                for s, v in vs:
                    rule = keep_rule([score(r, kind) for ss, _, r in sup if ss != s])
                    for cond, slot in (("orig", "before"), ("rm3", "after")):
                        r = rm[(s, v, cond)].get(m)
                        if r and not r["format_failure"] and r["answer"] == "yes":
                            acc[alt_group(v)][slot].append(rule(score(r, kind)))
                out[f"{kind}|{setname}"] = {
                    a: {k: [float(np.sum(x)), len(x)] for k, x in d.items()} for a, d in acc.items()
                }
        paired[m] = out
    return paired


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "paired_guards.json"

    oz = outer_ring_z(layout)
    rows = load_predictions(layout, "core")
    rem = frozen_removal(rows)
    models = sorted({short_name(r["model"]) for r in rem})
    rm = removal_by_view(rem)
    views, verified = verified_views(rm, oz)
    key = load_audit_key(layout)
    aud = [{i: q1 for i, (q1, _) in a.items()} for a in load_audit_answers(layout)]
    clean = [
        (key[i]["site_id"], key[i]["view_id"])
        for i in key
        if key[i]["group"] in AUDIT_REMOVED and aud[0][i] == "no" and aud[1][i] == "no"
    ]
    res: dict = {"n_verified": len(verified), "n_clean": len(clean)}
    res["paired"] = paired_guard_rates(
        rm,
        models,
        views,
        (("verified", verified), ("clean", clean)),
        oz,
        RoadCells(layout.masks),
    )

    def pct(x: list | None) -> str:
        return "--" if not x or x[1] == 0 else f"{100 * x[0] / x[1]:.0f}%({x[1]})"

    for m in models:
        o = res["paired"][m]
        print(
            f"{m:28s}",
            " | ".join(
                f"{k}: "
                + " ".join(
                    f"{a} {pct(o[k].get(a, {}).get('before'))}->{pct(o[k].get(a, {}).get('after'))}"
                    for a in ("3-8", "16", "24")
                    if a in o[k]
                )
                for k in o
            ),
        )

    # "Yes" over parsed answers on the 41 audit-clean images.
    sw = {}
    for r in rows:
        if (
            r["set"] == "sweep"
            and r["prompt_id"] == NEUTRAL_PROMPT
            and r["view_id"] == "view_a3km_nadir"
            and r["k"] == 1
            and r["target_class"] == "road"
            and not r["present"]
        ):
            sw[(r["site_id"], short_name(r["model"]))] = r
    clean_roadfree = [
        key[i]["site_id"]
        for i in key
        if key[i]["group"] == AUDIT_ROADFREE and aud[0][i] == "no" and aud[1][i] == "no"
    ]
    res["yes_over_parsed_41"] = {}
    for m in models:
        rs = [rm[(s, v, "rm3")].get(m) for s, v in clean] + [sw.get((s, m)) for s in clean_roadfree]
        parsed = [r for r in rs if r and not r["format_failure"]]
        res["yes_over_parsed_41"][m] = [
            sum(r["answer"] == "yes" for r in parsed),
            len(parsed),
            sum(r["answer"] == "abstain" for r in parsed),
        ]
    print("yes / parsed / abstain on 41 clean images:", res["yes_over_parsed_41"])
    write_json(out_path, res)


if __name__ == "__main__":
    main()
