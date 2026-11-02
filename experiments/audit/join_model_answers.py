"""Join the blinded human audit with the models' answers (Sec. 5.1, Table audit).

Keeps the removed views and road-free scenes that both auditors judge to show no road, track,
or path (Q1 = "no"). For each model it reports "yes" over committed answers on those images
and, for removed views, how many unedited "yes" answers stay "yes" after removal. Also reports
raw auditor agreement on Q1 per group, and how often the held-out U-Net finds a road on the
audit-clean removed views.

Reads ``audit/key.csv``, ``audit/responses.csv``, ``followup/predictions/core/*.jsonl`` and
``followup/reference/unet.json``; writes ``audit/model_answers.json``.

Usage:
    python -m experiments.audit.join_model_answers --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiments.common import (
    NEUTRAL_PROMPT,
    Row,
    add_data_root_argument,
    layout_from_args,
    load_audit_answers,
    load_audit_key,
    load_predictions,
    read_json,
    short_name,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--out", type=Path, default=None, help="default: audit/model_answers.json")
    args = parser.parse_args()
    layout = layout_from_args(args)
    out_path = args.out or layout.audit / "model_answers.json"

    key = load_audit_key(layout)
    aud = [{i: q1 for i, (q1, _) in a.items()} for a in load_audit_answers(layout)]
    rows = load_predictions(layout, "core")

    rem: defaultdict[tuple[str, str], dict[str, dict[str, Row]]] = defaultdict(dict)
    sw: defaultdict[str, dict[str, Row]] = defaultdict(dict)
    for r in rows:
        if r["prompt_id"] != NEUTRAL_PROMPT:
            continue
        if r["set"] == "removal" and "region_id" not in r:
            rem[(r["site_id"], r["view_id"])].setdefault(short_name(r["model"]), {})[
                r["condition"]
            ] = r
        if (
            r["set"] == "sweep"
            and r["view_id"] == "view_a3km_nadir"
            and r["k"] == 1
            and r["target_class"] == "road"
            and not r["present"]
        ):
            sw[r["site_id"]][short_name(r["model"])] = r

    res: dict = {"agreement_q1": {}, "removed_humans_no_road": {}, "roadfree_humans_no_road": {}}
    for g in sorted({k["group"] for k in key.values()}):
        ids = [i for i in key if key[i]["group"] == g]
        res["agreement_q1"][g] = {
            "n": len(ids),
            "agree": sum(aud[0][i] == aud[1][i] for i in ids),
            "both_no": sum(aud[0][i] == aud[1][i] == "no" for i in ids),
        }
    clean = {i for i in key if aud[0][i] == "no" and aud[1][i] == "no"}
    for grp, label in (("A_removed_24km", "24"), ("B_removed_3-8km", "3-8")):
        views = [(key[i]["site_id"], key[i]["view_id"]) for i in clean if key[i]["group"] == grp]
        out: dict = {"views": len(views)}
        for m in sorted({mm for v in views for mm in rem[v]}):
            yes = com = kept = base = 0
            for v in views:
                d = rem[v].get(m, {})
                r3, r0 = d.get("rm3"), d.get("orig")
                if r3 and not r3["format_failure"] and r3["answer"] in ("yes", "no"):
                    com += 1
                    yes += r3["answer"] == "yes"
                if r0 and r3 and r0["answer"] == "yes" and not r3["format_failure"]:
                    base += 1
                    kept += r3["answer"] == "yes"
            out[m] = {"yes": yes, "committed": com, "kept": kept, "of_unedited_yes": base}
        res["removed_humans_no_road"][label] = out

    sites = [key[i]["site_id"] for i in clean if key[i]["group"] == "D_roadfree_3km"]
    out = {"scenes": len(sites)}
    for m in sorted({mm for s in sites for mm in sw[s]}):
        rs = [sw[s][m] for s in sites if m in sw[s]]
        com_rows = [r for r in rs if not r["format_failure"] and r["answer"] in ("yes", "no")]
        out[m] = {
            "yes": sum(r["answer"] == "yes" for r in com_rows),
            "committed": len(com_rows),
            "abstain": sum(1 for r in rs if not r["format_failure"] and r["answer"] == "abstain"),
        }
    res["roadfree_humans_no_road"] = out

    unet = read_json(layout.reference / "unet.json")
    u = {(x["site_id"], x["view_id"], x["condition"]): x["yes"] for x in unet["removal"]}
    res["unet_on_clean_removed"] = {
        label: [
            sum(
                bool(u.get((key[i]["site_id"], key[i]["view_id"], "rm3")))
                for i in clean
                if key[i]["group"] == g
            ),
            sum(
                1
                for i in clean
                if key[i]["group"] == g and (key[i]["site_id"], key[i]["view_id"], "rm3") in u
            ),
        ]
        for g, label in (("A_removed_24km", "24"), ("B_removed_3-8km", "3-8"))
    }
    print(json.dumps(res, indent=1))
    write_json(out_path, res)


if __name__ == "__main__":
    main()
