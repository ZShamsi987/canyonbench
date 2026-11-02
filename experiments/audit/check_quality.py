"""Check each auditor against the quality criteria fixed before scoring (App. Blinded Audit of the
Follow-Up Images, "Quality criteria"; audit/QUALITY_CRITERIA.md).

An auditor's sheet is used only if all four hold:
  1. completion: both questions answered (yes / no / unsure) on at least 95% of the 128 rows;
  2. decoys: Q1 = "yes" on at least 8 of the 10 group-E decoys;
  3. not degenerate: neither question has one answer on more than 95% of rows;
  4. integrity: the image order in the returned sheet equals the issued order, which
     ``build_workbooks.py`` draws by shuffling the key with seed 11 (auditor 1) or 22 (auditor 2).

Reads ``audit/key.csv`` and ``audit/responses.csv``; prints one line per auditor and exits with
status 1 if an auditor fails.

Usage:
    python -m experiments.audit.check_quality --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter

from experiments.audit.build_workbooks import SEEDS
from experiments.common import add_data_root_argument, layout_from_args, load_audit_key

ANSWERS = ("yes", "no", "unsure")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    args = parser.parse_args()
    layout = layout_from_args(args)

    key = load_audit_key(layout)
    with (layout.audit / "responses.csv").open(newline="") as f:
        responses = list(csv.DictReader(f))
    decoys = [i for i in key if key[i]["group"] == "E_decoy_unedited_road"]
    all_pass = True
    for auditor, seed in SEEDS.items():
        rows = sorted(
            (r for r in responses if int(r["auditor"]) == auditor), key=lambda r: int(r["position"])
        )
        q1 = {r["image_id"]: r["q1"].strip().lower() for r in rows}
        q2 = {r["image_id"]: r["q2"].strip().lower() for r in rows}
        complete = sum(q1.get(i) in ANSWERS and q2.get(i) in ANSWERS for i in key)
        decoy_yes = sum(q1.get(i) == "yes" for i in decoys)
        largest = max(max(Counter(q.get(i) for i in key).values()) / len(key) for q in (q1, q2))
        issued = list(key)
        random.Random(seed).shuffle(issued)
        order_intact = [r["image_id"] for r in rows] == issued
        passed = complete >= 0.95 * len(key) and decoy_yes >= 8 and largest <= 0.95 and order_intact
        all_pass &= passed
        print(
            f"auditor {auditor}: complete {complete}/{len(key)}, decoys {decoy_yes}/{len(decoys)}, "
            f"largest single-answer share {100 * largest:.0f}%, order intact {order_intact} "
            f"-> {'pass' if passed else 'FAIL'}"
        )
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
