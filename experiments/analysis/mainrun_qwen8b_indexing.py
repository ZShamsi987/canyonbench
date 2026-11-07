"""Main-run Qwen3-VL-8B localisation under both cell readings (App. Cell Indexing).

Of the main run, only the self-served Qwen3-VL-8B predictions are available to us. This joins
its prediction shards, scores them with the harness's own ``predictions_frame`` (Tier A,
screening sequence, clean views, present targets: the main-table apF1), and repeats the scoring
with every cited cell read from one (row - 1, column - 1; cells that leave the grid are
dropped, as in ``bands_indexing_context.py``). The paper quotes the change in apF1 (0.148 to
0.170).

Needs the main-run dataset (``--dataset-dir``) and the directory holding the main-run shards
``qwen8b_s24_*/predictions.jsonl`` (``--results-dir``); neither is part of the follow-up data.
Writes ``analysis/mainrun_qwen8b_indexing.json``.

Usage:
    python -m experiments.analysis.mainrun_qwen8b_indexing --dataset-dir DATASET_DIR \
        --results-dir MAIN_RESULTS_DIR --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from canyonbench.trace.metrics import localization_metrics, performance_metrics, predictions_frame
from experiments.common import GRID, Row, add_data_root_argument, layout_from_args, write_json


def one_based(cells: list[str]) -> list[str]:
    out = []
    for c in cells:
        i, j = (int(x) for x in c.split(","))
        if 1 <= i <= GRID and 1 <= j <= GRID:
            out.append(f"{i - 1},{j - 1}")
    return out


def shift(r: Row) -> Row:
    """Copy of a prediction record with its cited and ranked cells read from one."""

    r = json.loads(json.dumps(r))
    resp = r.get("response")
    if resp:
        resp["evidence_cells"] = one_based(resp["evidence_cells"])
        resp["cell_ranking"] = one_based(resp["cell_ranking"])
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="main-run dataset")
    parser.add_argument(
        "--results-dir", type=Path, required=True, help="holds qwen8b_s24_*/predictions.jsonl"
    )
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    out_path = args.out or layout_from_args(args).analysis / "mainrun_qwen8b_indexing.json"

    rows, seen = [], set()
    for p in sorted(args.results_dir.glob("qwen8b_s24_*/predictions.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r["request"]["request_id"]
            if rid in seen:
                continue
            seen.add(rid)
            rows.append(r)

    res: dict = {"n_predictions": len(rows)}
    for name, data in (("zero", rows), ("one", [shift(r) for r in rows])):
        with tempfile.TemporaryDirectory() as td:
            pp = Path(td) / "predictions.jsonl"
            pp.write_text("\n".join(json.dumps(r) for r in data) + "\n")
            f = predictions_frame(args.dataset_dir, pp)
        scr = f.loc[(f["tier"] == "A") & (f["sequence"] == "screening") & (f["variant"] == "clean")]
        loc = localization_metrics(scr.loc[scr["true_positive"]])
        res[name] = {
            "apf1": loc["area_penalized_f1"],
            "cell_precision": loc["cell_precision"],
            "n_screen": len(scr),
            "n_present": int(scr["true_positive"].sum()),
            "balanced_accuracy": performance_metrics(scr).get("balanced_accuracy"),
        }
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()})
    write_json(out_path, res)


if __name__ == "__main__":
    main()
