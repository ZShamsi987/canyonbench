"""LaTeX tables of the blinded human audit (Sec. 5.1, Table audit).

``tab_audit.tex``: each model's answers on the images both blinded auditors judge road-free
(removed views and road-free scenes), with the kept rate after removal, the held-out U-Net's
detections and the auditor agreement in the caption. ``tab_guards_human.tex``: guards graded
against the human labels (from ``analysis/audit_graded_guards.json``); it is superseded by
the paired evaluation and is not in the camera-ready paper. The camera-ready Table audit was
typeset from ``tab_audit.tex`` by hand.

Reads ``audit/model_answers.json``, ``audit/scores.json`` and
``analysis/audit_graded_guards.json``; writes ``tab_audit.tex`` and ``tab_guards_human.tex``.

Usage:
    python -m experiments.tables.audit_tables --data-root ../canyonbench-data --out-dir TABLE_DIR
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
    answers = read_json(layout.audit / "model_answers.json")
    scores = read_json(layout.audit / "scores.json")
    graded = read_json(layout.analysis / "audit_graded_guards.json")
    rm = answers["removed_humans_no_road"]
    rf = answers["roadfree_humans_no_road"]
    nA, nB, nD = rm["24"]["views"], rm["3-8"]["views"], rf["scenes"]
    ua, ub = answers["unet_on_clean_removed"]["24"], answers["unet_on_clean_removed"]["3-8"]
    kA, kB = scores["A_removed_24km"]["q1"]["kappa"], scores["B_removed_3-8km"]["q1"]["kappa"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{Answers on images two blinded auditors judge road-free}",
        rf"(both answer ``no'' to ``is any road, track, or path visible?''). Removed: {nA} views "
        r"at",
        rf"\SI{{24}}{{\kilo\metre}} and {nB} at \SIrange{{3}}{{8}}{{\kilo\metre}} after removal "
        r"of the mapped road (VERIF filter-verified); road-free:",
        rf"{nD} of the 24 scenes with no mapped road ($k=1$). Entries are ``yes'' over committed "
        r"answers;",
        r"kept: unedited ``yes'' answers still ``yes'' after removal (an abstention after removal "
        r"counts as not",
        r"kept, so its denominator can exceed that of ``yes''). The held-out U-Net finds a road",
        rf"on {ua[0] + ub[0]} of the {ua[1] + ub[1]} such removed views in its test split. "
        r"Auditor agreement on removed views:",
        rf"$\kappa={kA:.2f}$ (\SI{{24}}{{\kilo\metre}}) and {kB:.2f} "
        r"(\SIrange{3}{8}{\kilo\metre}).}",
        r"\label{tab:audit}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        rf" & \multicolumn{{2}}{{c}}{{removed ({nA + nB} views)}} & road-free \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}",
        rf"model & ``yes'' & kept & ``yes'' ({nD}) \\",
        r"\midrule",
    ]
    for k, name in ORDER:
        a, b, d = rm["24"].get(k), rm["3-8"].get(k), rf.get(k)
        y = a["yes"] + b["yes"]
        c = a["committed"] + b["committed"]
        kp = a["kept"] + b["kept"]
        u = a["of_unedited_yes"] + b["of_unedited_yes"]
        lines.append(f"{name} & {y}/{c} & {kp}/{u} & {d['yes']}/{d['committed']} \\\\")
        if name == "Qwen3.8-Max":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    txt = "\n".join(lines) + "\n"
    if graded:
        v = graded["clean_removed_filter_verified"]
        txt = txt.replace("VERIF", f"{v[0]} of {v[1]}")
    (args.out_dir / "tab_audit.tex").write_text(txt)
    print(txt[-400:])
    if graded:
        g = graded["guards_human"]

        def pc(x: float | None) -> str:
            return "--" if x is None else f"{round(100 * x)}"

        guard_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{2.6pt}",
            r"\caption{\textbf{Guards graded by people.} Each cell: \% of ``yes'' answers flagged "
            r"on images",
            rf"both auditors judge road-free (caught; {g['neg_images']} images) / on unedited "
            r"views where both see a",
            rf"road (false flags; {g['pos_images']} images); $n$: ``yes'' answers in each set. "
            r"Thresholds keep",
            r"\SI{90}{\percent} of filter-supported unedited ``yes'' answers (ties broken at "
            r"random). Cells${}\cap{}$map is",
            r"scored on removed views only, since a road-free scene has no mapped road; camera "
            r"flags views",
            r"whose road is sub-pixel at the model's input.}",
            r"\label{tab:guardshuman}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"model & $n$ & confidence & cells${}\cap{}$map & camera \\",
            r"\midrule",
        ]
        for k, name in ORDER:
            x = g[k]
            guard_lines.append(
                f"{name} & {x['n_neg_yes']}/{x['n_pos_yes']} & {pc(x['conf']['catch'])} / "
                f"{pc(x['conf']['false_flag'])} & "
                f"{pc(x['cells']['catch_removed'])} / {pc(x['cells']['false_flag'])} & "
                f"{pc(x['cam']['catch'])} / {pc(x['cam']['false_flag'])} \\\\"
            )
            if name == "Qwen3.8-Max":
                guard_lines.append(r"\midrule")
        guard_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (args.out_dir / "tab_guards_human.tex").write_text("\n".join(guard_lines) + "\n")
        print("\n".join(guard_lines[-10:]))


if __name__ == "__main__":
    main()
