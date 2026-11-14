"""LaTeX tables of the paired guard evaluation (Sec. 6, Table guardpairs; App. Table
guardpairsfull).

Each entry is the share of "yes" answers a guard flags on the same views before -> after
removal; a guard detects removal only where the second number exceeds the first. The main
table covers the 128 filter-verified views at 3-8 and 24 km; the appendix table adds 16 km and
the 22 audit-clean removed views. The camera-ready tables were typeset from these files by
hand: the caption says "signals" and the Qwen3-VL cell entries use the fitted indexing of
``analysis/fitted_indexing.json``.

Reads ``analysis/paired_guards.json``; writes ``tab_guard_pairs.tex`` and
``tab_guard_pairs_full.tex``.

Usage:
    python -m experiments.tables.guard_pairs_tables --data-root ../canyonbench-data \
        --out-dir TABLE_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.common import add_data_root_argument, layout_from_args, read_json

ORDER = [
    ("gpt-5.6-sol", "GPT-5.6-sol"),
    ("claude-opus-5", "Claude-Opus-5"),
    ("gemini-3.1-pro-preview", "Gemini-3.1-Pro"),
    ("qwen3.8-max-0902", "Qwen3.8-Max"),
    ("qwen3-vl-235b-a22b-instruct", "Qwen3-VL-235B"),
    ("qwen3-vl-8b-instruct", "Qwen3-VL-8B"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    layout = layout_from_args(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paired = read_json(layout.analysis / "paired_guards.json")

    def pair(m: str, key: str, a: str) -> str:
        d = paired["paired"][m][key].get(a)
        if not d or not d["before"][1] or not d["after"][1]:
            return "--"
        before = round(100 * d["before"][0] / d["before"][1])
        after = round(100 * d["after"][0] / d["after"][1])
        return f"{before}$\\to${after}"

    nv, nc = paired["n_verified"], paired["n_clean"]
    cap_common = (
        r"Thresholds are set leave-one-site-out to keep \SI{90}{\percent} of filter-supported "
        r"unedited ``yes''"
        r" answers (ties broken at random). A guard detects removal only where the second number "
        r"exceeds the first."
    )
    main_rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{Do the guards detect removal?} \% of ``yes'' answers flagged on the "
        r"same views",
        rf"before$\to$after removal, on the {nv} views where the filter verifies removal. "
        + cap_common
        + r" \SI{16}{\kilo\metre} and the human-audited views are in "
        r"App.~Table~\ref{tab:guardpairsfull}.}",
        r"\label{tab:guardpairs}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{confidence} & \multicolumn{2}{c}{cells${}\cap{}$map} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"model & 3--8\,km & 24\,km & 3--8\,km & 24\,km \\",
        r"\midrule",
    ]
    full_rows = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{Paired guard evaluation, all altitudes.} \% of ``yes'' answers flagged "
        r"on the same views",
        rf"before$\to$after removal: on the {nv} views where the filter verifies removal, and on "
        rf"the {nc} removed views",
        r"both auditors judge road-free (15 at \SI{24}{\kilo\metre}, 7 at "
        r"\SIrange{3}{8}{\kilo\metre}; small samples). " + cap_common + "}",
        r"\label{tab:guardpairsfull}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{confidence, verified} & \multicolumn{3}{c}{cells${}\cap{}$map, "
        r"verified} & \multicolumn{2}{c}{confidence, audited} & "
        r"\multicolumn{2}{c}{cells${}\cap{}$map, audited} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"model & 3--8\,km & 16\,km & 24\,km & 3--8\,km & 16\,km & 24\,km & 3--8\,km & 24\,km & "
        r"3--8\,km & 24\,km \\",
        r"\midrule",
    ]
    for k, name in ORDER:
        main_rows.append(
            f"{name} & {pair(k, 'conf|verified', '3-8')} & {pair(k, 'conf|verified', '24')} & "
            f"{pair(k, 'cells|verified', '3-8')} & {pair(k, 'cells|verified', '24')} \\\\"
        )
        full_rows.append(
            f"{name} & "
            + " & ".join(
                [pair(k, "conf|verified", a) for a in ("3-8", "16", "24")]
                + [pair(k, "cells|verified", a) for a in ("3-8", "16", "24")]
                + [pair(k, "conf|clean", a) for a in ("3-8", "24")]
                + [pair(k, "cells|clean", a) for a in ("3-8", "24")]
            )
            + r" \\"
        )
        if name == "Qwen3.8-Max":
            main_rows.append(r"\midrule")
            full_rows.append(r"\midrule")
    for L in (main_rows, full_rows):
        L += [r"\bottomrule", r"\end{tabular}"]
    main_rows.append(r"\end{table}")
    full_rows.append(r"\end{table*}")
    (args.out_dir / "tab_guard_pairs.tex").write_text("\n".join(main_rows) + "\n")
    (args.out_dir / "tab_guard_pairs_full.tex").write_text("\n".join(full_rows) + "\n")
    print("\n".join(main_rows[-11:]))


if __name__ == "__main__":
    main()
