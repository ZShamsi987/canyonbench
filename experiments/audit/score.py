"""Score the blinded human audit against the key (App. Blinded Audit of the Follow-Up Images, Table
auditfull).

For each audit group and each question (Q1: any road, track, or path visible; Q2: a strip or
scar where a road seems to have been), reports the "yes" count per auditor, the "unsure" count
per auditor, the pooled "yes" rate with a 95% site-cluster bootstrap interval (2000 resamples,
seed 2026), and Cohen's kappa between the two auditors on yes against not-yes.

Reads ``audit/key.csv`` and ``audit/responses.csv``; writes ``audit/scores.json``.

Usage:
    python -m experiments.audit.score --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from experiments.common import (
    add_data_root_argument,
    layout_from_args,
    load_audit_answers,
    load_audit_key,
    write_json,
)

QUESTIONS = ("q1", "q2")


def kappa(x: Sequence[bool], y: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters (NaN when chance agreement is 1)."""

    a, b = np.array(x), np.array(y)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: audit/scores.json")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.audit / "scores.json"

    key = load_audit_key(layout)
    ans = []
    for auditor, answers in enumerate(load_audit_answers(layout), 1):
        a = {i: dict(zip(QUESTIONS, v, strict=True)) for i, v in answers.items() if i in key}
        missing = [i for i in key if not a.get(i, {}).get("q1") or not a.get(i, {}).get("q2")]
        print(f"auditor {auditor}: {len(a)} rows, {len(missing)} incomplete")
        ans.append(a)

    rng = np.random.default_rng(2026)
    res: dict = {}
    for g in sorted({k["group"] for k in key.values()}):
        ids = [i for i in key if key[i]["group"] == g]
        res[g] = {"n": len(ids)}
        for q in QUESTIONS:
            per = [[a[i][q] for i in ids if i in a] for a in ans]
            pooled = [(key[i]["site_id"], a[i][q] == "yes") for a in ans for i in ids if i in a]
            by = defaultdict(list)
            for s, v in pooled:
                by[s].append(v)
            sites = list(by)
            boots = [
                np.mean([v for s in rng.choice(sites, len(sites)) for v in by[s]])
                for _ in range(2000)
            ]
            res[g][q] = {
                "yes_per_auditor": [sum(v == "yes" for v in p) for p in per],
                "unsure_per_auditor": [sum(v == "unsure" for v in p) for p in per],
                "pooled_yes_rate": float(np.mean([v for _, v in pooled])),
                "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "kappa": kappa(
                    [ans[0][i][q] == "yes" for i in ids], [ans[1][i][q] == "yes" for i in ids]
                ),
            }
        q1, q2 = res[g]["q1"], res[g]["q2"]
        print(
            f"{g:32s} n={len(ids):3d} Q1 yes {q1['yes_per_auditor']} "
            f"rate {q1['pooled_yes_rate']:.2f} {np.round(q1['ci95'], 2)} k={q1['kappa']:.2f} | "
            f"Q2 yes {q2['yes_per_auditor']} rate {q2['pooled_yes_rate']:.2f} k={q2['kappa']:.2f}"
        )
    write_json(out_path, res)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
