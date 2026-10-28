"""Merge the per-region outputs of build_regions.py into one query manifest (App. New-Biome
Sites).

Deduplicates by (site, view, condition) and keeps, for every rendered view with the road
present, the unedited and the removed (+3 px) image, plus the off-road control for sub-pixel
views.

Writes REGIONS_DIR/query.json and REGIONS_DIR/index.json (all rendered views); published as
followup/manifests/regions/query.json and index.json.

Usage:
    python -m experiments.followup.collect_regions REGIONS_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("regions_dir", type=Path, help="output root of build_regions.py")
    args = parser.parse_args()
    d: Path = args.regions_dir

    rem, idx = [], []
    for f in sorted(d.glob("*_removal.json")):
        rem += json.loads(f.read_text())
    for f in sorted(d.glob("*_index.json")):
        idx += json.loads(f.read_text())
    seen, out = set(), []
    for r in rem:
        k = (r["site_id"], r["view_id"], r["condition"])
        if k in seen:
            continue
        seen.add(k)
        if r["condition"] in ("orig", "rm3") or (
            r["condition"] == "ctl1" and (r.get("w_app_px") or 99) < 1
        ):
            out.append(r)
    seen_v, idx_u = set(), []
    for r in idx:
        k = (r["site_id"], r["view_id"])
        if k not in seen_v:
            seen_v.add(k)
            idx_u.append(r)
    (d / "query.json").write_text(json.dumps(out))
    (d / "index.json").write_text(json.dumps(idx_u))
    sites = sorted({r["site_id"] for r in idx_u})
    n_sub = sum(1 for r in idx_u if (r.get("analytic_width_px") or 99) < 1)
    print(f"sites {len(sites)}: {sites}")
    print(f"views {len(idx_u)}; query items {len(out)}; sub-pixel views {n_sub}")
    by: dict[str, set[str]] = {}
    for r in idx_u:
        by.setdefault(r["region_id"], set()).add(r["site_id"])
    print({k: len(v) for k, v in by.items()})


if __name__ == "__main__":
    main()
