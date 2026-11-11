"""Camera-like optical blur against block averaging (App. Roads Only, by Class, and at the
Site Level: "Camera-like blur", Table psf).

Compares the answers on the optically blurred coarsening (``followup/build_optical_blur_sets.py``:
a Gaussian point spread with MTF 0.3 at the coarse grid's Nyquist frequency, then block
averaging) with the registered block coarsening on the same 80 road and water scenes at
k = 8 and 32. For each model and for the four proprietary models pooled, and for each
(class, present, k), it counts "yes", committed, abstained and parsed answers under both
operators. The filter row of Table psf comes from ``reference/optical_blur_matched_filter.json``
(blur) and ``analysis/removal_checks.json`` (``sweep_mf``, block).

Reads ``predictions/optical_blur/`` and ``predictions/core/``; writes
``analysis/optical_blur.json``.

Usage:
    python -m experiments.analysis.optical_blur_analysis --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from experiments.common import (
    NEUTRAL_PROMPT,
    PROPRIETARY,
    Row,
    add_data_root_argument,
    layout_from_args,
    load_predictions,
    short_name,
    write_json,
)

Key = tuple[str, bool, int]


def tally(rows: list[Row], models: Sequence[str]) -> dict[Key, list[int]]:
    """(class, present, k) -> [yes, committed, abstain, parsed]."""

    by: defaultdict[Key, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        if short_name(r["model"]) not in models or r["format_failure"]:
            continue
        key = (r["target_class"], bool(r["present"]), int(r["k"]))
        by[key][3] += 1
        if r["answer"] == "abstain":
            by[key][2] += 1
        if r["answer"] in ("yes", "no"):
            by[key][1] += 1
            by[key][0] += r["answer"] == "yes"
    return by


def fmt(t: list[int]) -> str:
    if t[1]:
        return f"{t[0]}/{t[1]} ({100 * t[0] / t[1]:.0f}%) abst {t[2]}/{t[3]}"
    return f"--/0 abst {t[2]}/{t[3]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "optical_blur.json"

    psf = load_predictions(layout, "optical_blur")
    sites = {r["site_id"] for r in psf}
    blk = [
        r
        for r in load_predictions(layout, "core")
        if r["set"] == "sweep"
        and r["prompt_id"] == NEUTRAL_PROMPT
        and int(r["k"]) in (8, 32)
        and r["site_id"] in sites
    ]
    res: dict = {}
    roster = [
        (m, (m,)) for m in (*PROPRIETARY, "qwen3-vl-235b-a22b-instruct", "qwen3-vl-8b-instruct")
    ]
    for name, ms in [("proprietary", PROPRIETARY), *roster]:
        a, b = tally(psf, ms), tally(blk, ms)
        res[name] = {}
        for key in sorted(set(a) | set(b)):
            res[name]["|".join(map(str, key))] = {"psf": a.get(key), "block": b.get(key)}
        if name == "proprietary" or name.startswith("qwen3-vl"):
            for key in sorted(set(a) | set(b)):
                pa, pb = a.get(key, [0, 0, 0, 0]), b.get(key, [0, 0, 0, 0])
                print(f"{name:28s} {key}  PSF {fmt(pa):28s} block {fmt(pb)}")
    write_json(out_path, res)


if __name__ == "__main__":
    main()
