#!/usr/bin/env python3
"""Write target-class gate outcomes for every prepared CanyonBench site.

Evaluates G1-G4 on each site in the prepared-candidate manifest and writes one
row per site plus pass and rejection-reason counts per (group, class, case)
stratum to ``reports/gate-diagnostic.json`` under the data root. It changes no
manifest; ``scripts/cluster/advance_pipeline.sh`` submits it before the cohort
freeze so a short stratum can be diagnosed without rerunning selection.

    python scripts/cluster/gate_diagnostic.py --data-root "$CANYONBENCH_DATA"
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from canyonbench.trace.config import load_project_config, load_sites
from canyonbench.trace.render import evaluate_site


def _evaluate_target(site: object, project: object) -> dict[str, object]:
    """Evaluate one source site; raster I/O and OpenCV release the GIL."""

    results = evaluate_site(site, project.dataset)  # type: ignore[attr-defined]
    target = next(result for result in results if result.feature == site.target_class)  # type: ignore[attr-defined]
    return target.model_dump(mode="json") | {  # type: ignore[no-any-return]
        "group": site.group,  # type: ignore[attr-defined]
        "target_class": site.target_class,  # type: ignore[attr-defined]
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.environ.get("CANYONBENCH_DATA"),
        help="Data root holding manifests/ and reports/ (default: $CANYONBENCH_DATA).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/trace.yaml"),
        help="Project config with the gate thresholds (default: configs/trace.yaml).",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Concurrent site evaluations (default: 4)."
    )
    arguments = parser.parse_args()
    if arguments.data_root is None:
        parser.error("set CANYONBENCH_DATA or pass --data-root")

    root = Path(arguments.data_root)
    project = load_project_config(arguments.config)
    sites = load_sites(root / "manifests/trace_prepared_candidates.yaml")
    rows: list[dict[str, object]] = []
    ordered = sorted(sites, key=lambda item: item.site_id)
    with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
        futures = {
            executor.submit(_evaluate_target, site, project): site.site_id for site in ordered
        }
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            reasons = ",".join(str(reason) for reason in row["reasons"]) or "PASS"
            print(
                f"[{index}/{len(ordered)}] {row['site_id']} {row['accepted']} {reasons}", flush=True
            )

    summary: defaultdict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = (str(row["group"]), str(row["target_class"]), str(row["case_type"]))
        summary[key]["total"] += 1
        summary[key]["accepted"] += int(bool(row["accepted"]))
        for reason in row["reasons"]:  # type: ignore[index]
            summary[key][str(reason)] += 1
    output = {
        "rows": rows,
        "summary": {"/".join(key): dict(value) for key, value in summary.items()},
    }
    path = root / "reports/gate-diagnostic.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"WROTE {path}", flush=True)


if __name__ == "__main__":
    main()
