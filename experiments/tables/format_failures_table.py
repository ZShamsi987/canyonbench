"""LaTeX table of queries, format failures, and cost per model (App. Follow-Up Experiments in
Detail, Table ff).

For every model and experiment (coarsening, coarsening under the abstention-licensing prompt,
removal, new biomes, cell-free prompt): queries, format failures, the answer each malformed
response had already begun (yes/no/abstain), and the API cost reported by the provider. The
camera-ready table adds, by hand, a block for the blur test and the optically blurred
coarsening (from ``predictions/context_blur/`` and ``predictions/optical_blur/``) and edits the
caption.

Reads ``predictions/core/``, ``predictions/plain_prompt/`` and ``predictions/regions/``; writes
``tab_ff.tex``.

Usage:
    python -m experiments.tables.format_failures_table --data-root ../canyonbench-data \
        --out-dir TABLE_DIR
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from experiments.common import add_data_root_argument, layout_from_args, load_predictions

ANSWER_RE = re.compile(r'"answer"\s*:\s*"(yes|no|abstain)"')
NAMES = {
    "openai/gpt-5.6-sol": "GPT-5.6-sol",
    "anthropic/claude-opus-5": "Claude-Opus-5",
    "google/gemini-3.1-pro-preview": "Gemini-3.1-Pro",
    "qwen/qwen3.8-max-0902": "Qwen3.8-Max",
    "qwen/qwen3-vl-235b-a22b-instruct": "Qwen3-VL-235B",
    "qwen/qwen3-vl-8b-instruct": "Qwen3-VL-8B",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    layout = layout_from_args(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "tab_ff.tex"
    rows = []
    for experiment in ("core", "plain_prompt", "regions"):
        rows += load_predictions(layout, experiment)
    agg = defaultdict(lambda: {"n": 0, "ff": 0, "y": 0, "no": 0, "a": 0, "cost": 0.0})
    for r in rows:
        if r.get("prompt_id") == "plain_presence_v1":
            scope = "cell-free prompt"
        elif r.get("prompt_id") != "neutral_presence_v4":
            scope = "coarsening, abstain prompt"
        else:
            scope = (
                "new biomes"
                if "region_id" in r
                else ("removal" if r["set"] == "removal" else "coarsening")
            )
        a = agg[(r["model"], scope)]
        a["n"] += 1
        a["cost"] += float(r.get("cost_usd") or 0)
        if r["format_failure"]:
            a["ff"] += 1
            m = ANSWER_RE.search(r.get("raw") or "")
            if m:
                a[{"yes": "y", "no": "no", "abstain": "a"}[m.group(1)]] += 1
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Additional queries per model}: queries, format failures, the answer "
        r"each malformed response had already begun (yes/no/abstain), and API cost. All rows use "
        r"the neutral prompt except the two labelled otherwise.}",
        r"\label{tab:ff}",
        r"\begin{tabular}{llrrcr}",
        r"\toprule",
        r"model & experiment & queries & failures & begun y/n/a & cost (USD) \\",
        r"\midrule",
    ]
    total = 0.0
    for mid, name in NAMES.items():
        for scope in (
            "coarsening",
            "coarsening, abstain prompt",
            "removal",
            "new biomes",
            "cell-free prompt",
        ):
            a = agg.get((mid, scope))
            if not a:
                continue
            total += a["cost"]
            cost = "self-served" if mid.endswith("8b-instruct") else f"{a['cost']:.2f}"
            lines.append(
                f"{name} & {scope} & {a['n']} & {a['ff']} & "
                f"{a['y']}/{a['no']}/{a['a']} & {cost} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[8:-3]))
    print("total API cost", round(total, 2))
    print("total queries", sum(a["n"] for a in agg.values()))


if __name__ == "__main__":
    main()
