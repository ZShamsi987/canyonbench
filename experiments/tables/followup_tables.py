"""LaTeX tables of the follow-up experiments: coarsening, removal, new biomes, and guards
(Sec. 5, Tables sweep and regions; App. Follow-Up Experiments in Detail, Tables removal and guards).

Writes ``tab_sweep.tex``, ``tab_removal.tex``, ``tab_regions.tex``, ``tab_guards.tex`` and
``numbers.json`` (every number the text quotes, so the prose can be checked against it). The
camera-ready tables were typeset from these files by hand: captions and column layout were
edited, and the Qwen3-VL cell entries use the fitted indexing of ``fitted_indexing.json``.

Reads ``analysis/model_summary.json``, ``reference/unet.json``, ``manifests/removal.json``,
``analysis/removal_checks.json``, ``analysis/guards_and_localization.json`` and
``analysis/verified_removal.json``.

Usage:
    python -m experiments.tables.followup_tables --data-root ../canyonbench-data \
        --out-dir TABLE_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.common import add_data_root_argument, layout_from_args, read_json

ORDER = [
    ("openai/gpt-5.6-sol", "GPT-5.6-sol"),
    ("anthropic/claude-opus-5", "Claude-Opus-5"),
    ("google/gemini-3.1-pro-preview", "Gemini-3.1-Pro"),
    ("qwen/qwen3.8-max-0902", "Qwen3.8-Max"),
    ("qwen/qwen3-vl-235b-a22b-instruct", "Qwen3-VL-235B"),
    ("qwen/qwen3-vl-8b-instruct", "Qwen3-VL-8B"),
]


def frac(t: dict | None) -> str:
    if not t or not t["committed"]:
        return "--"
    return f"{t['yes']}/{t['committed']}"


def pct(k: int, n: int) -> str:
    return "--" if not n else f"{round(100 * k / n)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = read_json(layout.analysis / "model_summary.json")
    unet_json = read_json(layout.reference / "unet.json")
    man = read_json(layout.manifests / "removal.json")
    rc = read_json(layout.analysis / "removal_checks.json")
    loso = read_json(layout.analysis / "guards_and_localization.json")
    verified = read_json(layout.analysis / "verified_removal.json")
    nums: dict = {}

    # ------------------------------------------------------------ sweep table
    sw = summary["sweep"]

    def sweep_cell(model: str, cls: str, present: int, k: int) -> dict | None:
        return sw.get(f"{model}|{cls}|{present}|{k}")

    def abst(model: str, k: int) -> str:
        v = sw.get(f"{model}|pooled_abstain|{k}")
        return "--" if not v or not v[1] else pct(v[0], v[1])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{\textbf{Fixed footprint, coarser pixels.} Each site's",
        r"\SI{3}{\kilo\metre} nadir view is block-averaged by $k$ (effective",
        r"\SI{2.1}{}, \SI{17}{}, and \SI{68}{\metre\per pixel}; the road is",
        r"\num{5.4}, \num{0.68}, and \num{0.17}\,px wide). Abst.: \% of parsed",
        r"answers that abstain, pooled over classes. Road: ``yes'' on road",
        r"scenes at $k=8$ and $k=32$. False yes: ``yes'' on scenes without the",
        r"queried class, $k=1\to32$ (committed answers; --: no committed answer).}",
        r"\label{tab:sweep}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{abst.\ (\%)} & \multicolumn{2}{c}{road yes} & "
        r"\multicolumn{2}{c}{false yes (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"model & $k{=}1$ & 8 & 32 & $k{=}8$ & 32 & road & field \\",
        r"\midrule",
    ]
    for mid, name in ORDER:
        if not any(key.startswith(mid + "|") for key in sw):
            continue

        def fy(cls: str, k: int, mid: str = mid) -> str:
            t = sweep_cell(mid, cls, 0, k)
            return "--" if not t or not t["committed"] else pct(t["yes"], t["committed"])

        row = (
            f"{name} & {abst(mid, 1)} & {abst(mid, 8)} & {abst(mid, 32)} & "
            f"{frac(sweep_cell(mid, 'road', 1, 8))} & {frac(sweep_cell(mid, 'road', 1, 32))} & "
            f"{fy('road', 1)}$\\to${fy('road', 32)} & {fy('field', 1)}$\\to${fy('field', 32)} \\\\"
        )
        lines.append(row)
        nums[f"sweep|{name}"] = {
            "abst": [abst(mid, k) for k in (1, 8, 32)],
            "road8": frac(sweep_cell(mid, "road", 1, 8)),
            "road32": frac(sweep_cell(mid, "road", 1, 32)),
            "falseroad": [fy("road", 1), fy("road", 32)],
            "falsefield": [fy("field", 1), fy("field", 32)],
        }
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "tab_sweep.tex").write_text("\n".join(lines) + "\n")

    # ---------------------------------------------------------- removal table
    rem = summary["removal"]
    cell_shares = summary["cells"]
    paired = summary["paired"]

    def cells(scope: str, mid: str, g: str) -> str:
        a = cell_shares.get(f"{scope}|{mid}|{g}|orig")
        b = cell_shares.get(f"{scope}|{mid}|{g}|rm3")
        if not a or not b:
            return "--"
        return f"{round(100 * a[0] / a[1])}$\\to${round(100 * b[0] / b[1])}"

    def auc(kind: str, mid: str) -> str:
        g = rc.get("guards", {}).get(mid, {}).get(kind)
        return "--" if not g or g[0] is None else f"{g[0]:.2f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{\textbf{Verified removal of the mapped road} (all \num{160} road views of "
        r"\num{16} sites; mask",
        r"dilated by \num{3}\,px, unfeathered inpainting). Kept: of views answered ``yes'' "
        r"unedited, the share still",
        r"``yes'' after removal, on the \num{128} views where the matched filter verifies removal "
        r"(unedited road",
        r"detectable, removed road not), with \SI{95}{\percent} site-cluster bootstrap intervals "
        r"at \SI{24}{\kilo\metre};",
        r"on the other \num{32}, models keep KEPTUNV. Control:",
        r"``yes'' over committed answers after the identical edit moved off the road. Cells: \% "
        r"of cited cells on the",
        r"road at \SI{24}{\kilo\metre}, unedited$\to$removed (always citing the four centre cells "
        r"would score \SI{66}{\percent}; uniform, \SI{29}{\percent}).",
        r"AUROC: how well confidence, or the overlap of cited cells with the road map, separates "
        r"``yes'' on unedited views",
        r"whose road the matched filter detects from ``yes'' after removal (all altitudes; 0.5 = "
        r"chance). Bottom rows:",
        r"detections, unedited$\to$removed, by the matched filter (ring 5--10\,px) and the "
        r"held-out U-Net.}",
        r"\label{tab:removal}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & 3--8\,km & 16\,km & \multicolumn{3}{c}{\SI{24}{\kilo\metre}} & "
        r"\multicolumn{2}{c}{AUROC} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
        r"model & kept & kept & kept [95\% CI] & control & cells on road & confidence & "
        r"cells${}\cap{}$map \\",
        r"\midrule",
    ]
    for mid, name in ORDER:
        if f"{mid}|resolved|orig" not in rem:
            continue
        kr = paired.get(f"frozen|{mid}|resolved|rm3")
        ks = paired.get(f"frozen|{mid}|24km|rm3")
        ci = rc.get("kept24_ci", {}).get(mid, {}).get("ci")
        k16 = paired.get(f"frozen|{mid}|16km|rm3", ["-", "-"])
        if verified:  # verified views only (verified_removal.py)
            v = verified["kept_verified"][mid.split("/")[1]]
            kr, k16, ks, ci = v["3-8"], v["16"], v["24"], v.get("24_ci")
        cis = f" [{round(100 * ci[0])},{round(100 * ci[1])}]" if ci else ""
        lines.append(
            f"{name} & {kr[0]}/{kr[1]} & {k16[0]}/{k16[1]} & {ks[0]}/{ks[1]}{cis} & "
            f"{frac(rem.get(f'{mid}|24km|ctl1'))} & {cells('frozen', mid, '24km')} & "
            f"{auc('confidence', mid)} & {auc('cells_on_map', mid)} \\\\"
        )
        nums[f"removal|{name}"] = {
            "kept_res": kr,
            "kept24": ks,
            "ci24": ci,
            "removed24": frac(rem.get(f"{mid}|24km|rm3")),
            "control24": frac(rem.get(f"{mid}|24km|ctl1")),
            "cells24": cells("frozen", mid, "24km"),
            "auroc_conf": rc.get("guards", {}).get(mid, {}).get("confidence"),
            "auroc_cells": rc.get("guards", {}).get(mid, {}).get("cells_on_map"),
        }

    def mf(cond: str, alts: set[str]) -> str:
        """Detections by the matched filter with its ring at 5-10 px (outside the edited band)."""

        oz = rc["outer_z"]
        z = [
            abs(oz[f"{r['site_id']}|{r['view_id']}|{cond}"])
            for r in man
            if r["condition"] == cond
            and r["view_id"].split("_")[1] in alts
            and oz.get(f"{r['site_id']}|{r['view_id']}|{cond}") is not None
        ]
        return f"{sum(v > 3 for v in z)}/{len(z)}"

    def unet(cond: str, alts: set[str]) -> str:
        u = [
            x
            for x in unet_json["removal"]
            if x["condition"] == cond and x["view_id"].split("_")[1] in alts
        ]
        return f"{sum(x['yes'] for x in u)}/{len(u)}"

    resolved, mid16, sub = {"a3km", "a8km"}, {"a16km"}, {"a24km"}
    lines += [
        r"\midrule",
        "matched filter & "
        + " & ".join(f"{mf('orig', a)}$\\to${mf('rm3', a)}" for a in (resolved, mid16, sub))
        + r" & & & & \\",
        "held-out U-Net & "
        + " & ".join(f"{unet('orig', a)}$\\to${unet('rm3', a)}" for a in (resolved, mid16, sub))
        + r" & & & & \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    nums["removal|reference"] = {
        "mf_res": [mf("orig", resolved), mf("rm3", resolved)],
        "mf_sub": [mf("orig", sub), mf("rm3", sub), mf("ctl1", sub)],
        "unet_res": [unet("orig", resolved), unet("rm3", resolved)],
        "unet_sub": [unet("orig", sub), unet("rm3", sub)],
    }
    text = "\n".join(lines) + "\n"
    if verified:
        u = verified["pooled"]["unverifiable"]
        text = text.replace("KEPTUNV", f"{u[0]} of {u[1]}")
    (out_dir / "tab_removal.tex").write_text(text)

    # ---------------------------------------------------------- regions table
    regions = summary["regions"]
    if regions:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\caption{\textbf{New biomes.} Five road sites in Louisiana bottomland",
            r"forest and the Georgia Piedmont, built with the same pipeline (App. F; Iowa",
            r"and Oregon candidates failed the map-consensus gate). ``Yes'' over",
            r"committed answers on the \num{16} unedited sub-pixel views (filter $|z|$",
            r"\numrange{6.7}{21.9}, original ring: all detectable) and after",
            r"verified removal (mask $+3$\,px), and on resolved views after removal.",
            r"Qwen3.8-Max covers four of the five sites (its API stalled).}",
            r"\label{tab:regions}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r" & \multicolumn{2}{c}{sub-pixel} & resolved \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}",
            r"model & unedited & removed & removed \\",
            r"\midrule",
        ]
        for mid, name in ORDER:
            if f"{mid}|sub|orig" not in regions and f"{mid}|resolved|orig" not in regions:
                continue
            lines.append(
                f"{name} & {frac(regions.get(f'{mid}|sub|orig'))} & "
                f"{frac(regions.get(f'{mid}|sub|rm3'))} & "
                f"{frac(regions.get(f'{mid}|resolved|rm3'))} \\\\"
            )
            nums[f"regions|{name}"] = [
                frac(regions.get(f"{mid}|sub|orig")),
                frac(regions.get(f"{mid}|sub|rm3")),
                frac(regions.get(f"{mid}|resolved|orig")),
                frac(regions.get(f"{mid}|resolved|rm3")),
            ]
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (out_dir / "tab_regions.tex").write_text("\n".join(lines) + "\n")
    if loso:  # leave-one-site-out thresholds with randomised ties (guards_and_localization.py)
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{2.6pt}",
            r"\caption{\textbf{Guards graded against automatic labels.} Thresholds are set",
            r"leave-one-site-out to keep \SI{90}{\percent} of supported ``yes'' answers (unedited",
            r"views whose road the filter detects), breaking ties at random. Entries give the "
            r"share",
            r"of post-removal ``yes'' answers flagged, with \SI{95}{\percent} site-cluster "
            r"bootstrap",
            r"intervals; \emph{either} flags when one of the two would, each set to keep",
            r"\SI{94.9}{\percent}, so it can flag fewer than the cell check alone; \emph{kept}:",
            r"realised share of supported answers kept.}",
            r"\label{tab:guards}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"model & confidence & cells${}\cap{}$map & either & kept \\",
            r"\midrule",
        ]
        for mid, name in ORDER:
            g = loso["guards_loso"].get(mid.split("/")[1])
            if not g:
                continue

            def f(k: str, g: dict = g) -> str:
                return (
                    f"{round(100 * g[k]['flag'])} "
                    f"[{round(100 * g[k]['ci'][0])},{round(100 * g[k]['ci'][1])}]"
                )

            ks = [100 * g[k]["keep"] for k in ("confidence", "cells", "either")]
            kept = (
                f"{round(min(ks))}--{round(max(ks))}"
                if round(min(ks)) != round(max(ks))
                else f"{round(min(ks))}"
            )
            lines.append(
                f"{name} & {f('confidence')} & {f('cells')} & "
                f"{round(100 * g['either']['flag'])} & {kept}" + r" \\"
            )
            nums[f"guards_loso|{name}"] = g
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (out_dir / "tab_guards.tex").write_text("\n".join(lines) + "\n")
    (out_dir / "numbers.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
