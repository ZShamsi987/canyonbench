"""Answers under the cell-free prompt (Sec. 5.1 "The pointing moves"; App. Follow-Up
Experiments, "A cell-free prompt").

The pre-specified prompts ask for evidence cells, which could nudge a model towards "present".
Three conditions were asked again with ``plain_presence_v1``, which requests only an answer and
a confidence: the 40 unedited 24 km road views, the same views after removal (+3 px), and the
24 road-free 3 km scenes. For each model this reports "yes" over committed answers, abstentions
and format failures per condition. Qwen3.8-Max was not run with this prompt.

Reads ``predictions/plain_prompt/``; writes ``analysis/plain_prompt.json``.

Usage:
    python -m experiments.analysis.plain_prompt_summary --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from experiments.common import (
    Row,
    add_data_root_argument,
    layout_from_args,
    load_predictions,
    short_name,
    write_json,
)

CONDITIONS: dict[str, Callable[[Row], bool]] = {
    "unedited_24km": lambda r: r["set"] == "removal" and r["condition"] == "orig",
    "removed_24km": lambda r: r["set"] == "removal" and r["condition"] == "rm3",
    "roadfree_3km": lambda r: r["set"] == "sweep",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.analysis / "plain_prompt.json"

    rows = load_predictions(layout, "plain_prompt")
    res: dict = {}
    for m in sorted({short_name(r["model"]) for r in rows}):
        res[m] = {}
        for name, sel in CONDITIONS.items():
            rs = [r for r in rows if short_name(r["model"]) == m and sel(r)]
            parsed = [r for r in rs if not r["format_failure"]]
            committed = [r for r in parsed if r["answer"] in ("yes", "no")]
            res[m][name] = {
                "n": len(rs),
                "yes": sum(r["answer"] == "yes" for r in committed),
                "committed": len(committed),
                "abstain": sum(r["answer"] == "abstain" for r in parsed),
                "format_fail": len(rs) - len(parsed),
            }
        print(
            f"{m:30s}",
            "  ".join(f"{k} {v['yes']}/{v['committed']}" for k, v in res[m].items()),
        )
    write_json(out_path, res)


if __name__ == "__main__":
    main()
