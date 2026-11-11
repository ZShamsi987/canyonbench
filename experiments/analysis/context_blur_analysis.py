"""Blur test on the 41 audit-clean road-free images (Sec. 7; App. What the Models Cite on
Road-Free Images, Table blurtest).

Each image was queried three times (``followup/build_context_blur_sets.py``): unedited, with
the cells the proprietary models cited blurred, and with as many position-matched uncited cells
blurred. For each model, and for the four proprietary models pooled, this reports "yes" over
committed answers on the images whose three versions all drew a committed answer, the
cited-minus-control difference with a site-level 95% interval (cluster bootstrap, 4000
resamples, seed 5), yes-to-no flips, and format failures; separately for all 41 images, the 19
road-free scenes, and the 22 removed views.

Reads ``predictions/context_blur/``; writes ``analysis/context_blur.json``.

Usage:
    python -m experiments.analysis.context_blur_analysis --data-root ../canyonbench-data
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
    layout_from_args,
    load_predictions,
    short_name,
    write_json,
)

GROUPS = {"all": None, "roadfree_scenes": "D_roadfree_3km", "removed_views": "removed"}


def committed_yes(r: Row | None) -> int | None:
    """1 for a committed "yes", 0 for a committed "no", None otherwise."""

    if r is None or r["format_failure"] or r["answer"] not in ("yes", "no"):
        return None
    return int(r["answer"] == "yes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "context_blur.json"

    rng = np.random.default_rng(5)
    rows = load_predictions(layout, "context_blur")
    by: defaultdict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
    for r in rows:
        by[(short_name(r["model"]), r["image_id"])][r["condition"]] = r

    res = {}
    roster = [
        (m, (m,)) for m in (*PROPRIETARY, "qwen3-vl-235b-a22b-instruct", "qwen3-vl-8b-instruct")
    ]
    for model_name, ms in [*roster, ("proprietary", PROPRIETARY)]:
        for group_name, group_sel in GROUPS.items():
            name = f"{model_name}|{group_name}"
            trip = []  # (site, as is, cited blurred, control blurred) with all three committed
            asis_all = []
            for (m, _), c in by.items():
                if m not in ms:
                    continue
                grp = next(iter(c.values()))["group"]
                if group_sel == "D_roadfree_3km" and grp != group_sel:
                    continue
                if group_sel == "removed" and grp == "D_roadfree_3km":
                    continue
                a = committed_yes(c.get("asis"))
                if a is not None:
                    asis_all.append(a)
                if "erase_cited" in c:
                    y = (
                        a,
                        committed_yes(c.get("erase_cited")),
                        committed_yes(c.get("erase_control")),
                    )
                    if None not in y:
                        trip.append((c["asis"]["site_id"], *y))
            if not trip:
                res[name] = {
                    "n_all": len(asis_all),
                    "asis_all": float(np.mean(asis_all)) if asis_all else None,
                    "n_paired": 0,
                    "abstain_all": sum(
                        1
                        for (m, _), c in by.items()
                        if m in ms and c.get("asis") and c["asis"]["answer"] == "abstain"
                    ),
                }
                print(name, res[name])
                continue
            t = np.array([x[1:] for x in trip], float)
            sites = np.array([x[0] for x in trip])
            us = sorted(set(sites))
            idx = rng.integers(0, len(us), (4000, len(us)))
            per = {s: t[sites == s] for s in us}
            boot = []
            for row in idx:
                x = np.concatenate([per[us[j]] for j in row])
                boot.append(x[:, 1].mean() - x[:, 2].mean())
            res[name] = {
                "n_all": len(asis_all),
                "asis_all": float(np.mean(asis_all)),
                "n_paired": len(trip),
                "asis": float(t[:, 0].mean()),
                "erase_cited": float(t[:, 1].mean()),
                "erase_control": float(t[:, 2].mean()),
                "cited_minus_control": float(t[:, 1].mean() - t[:, 2].mean()),
                "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "flips_yes_to_no": {
                    "cited": int(((t[:, 0] == 1) & (t[:, 1] == 0)).sum()),
                    "control": int(((t[:, 0] == 1) & (t[:, 2] == 0)).sum()),
                },
                "format_fail": sum(
                    1
                    for (m, _), c in by.items()
                    if m in ms
                    for r in c.values()
                    if r["format_failure"]
                ),
            }
            print(
                name,
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items()},
            )
    write_json(out_path, res)


if __name__ == "__main__":
    main()
