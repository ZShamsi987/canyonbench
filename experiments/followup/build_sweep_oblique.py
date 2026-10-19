"""Second base view for the fixed-footprint coarsening: the clean 3 km oblique render of every
site, coarsened exactly as in build_sets.py (App. Follow-Up Experiments in Detail, Table sweepfull).

This doubles the coarsening sample for the self-served Qwen3-VL-8B without new sites. Uses the
per-site true widths that build_sets.py wrote to ``analytic_width.json``.

Writes SETS_DIR/sweep/<site>/oblique/kNNN.png and SETS_DIR/sweep_oblique_manifest.json
(published as followup/manifests/sweep_oblique.json).

Usage:
    python -m experiments.followup.build_sweep_oblique DATASET_DIR SETS_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from experiments.followup.build_sets import KS, coarsen, read_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="rendered benchmark dataset (with index.json)")
    parser.add_argument("sets", type=Path, help="output directory of build_sets.py")
    args = parser.parse_args()
    dataset, sets = args.dataset, args.sets

    index = json.loads((dataset / "index.json").read_text())
    widths = {
        (w["site_id"], w["view_id"]): w["true_width_m"]
        for w in json.loads((sets / "analytic_width.json").read_text())
    }
    rows = []
    for r in index:
        if r["variant"] != "clean" or r["view_id"] != "view_a3km_oblique":
            continue
        site, view, cls = r["site_id"], r["view_id"], r["target_class"]
        vdir = dataset / site / view
        man = json.loads((vdir / "view_manifest.json").read_text())
        gsd = float(man["camera"]["gsd_m_per_px"])
        present = bool(((man.get("features") or {}).get(cls) or {}).get("present"))
        rgb = read_rgb(vdir / "rgb.png")
        wt = widths.get((site, view))
        for k in KS:
            rel = Path("sweep") / site / "oblique" / f"k{k:03d}.png"
            (sets / rel).parent.mkdir(parents=True, exist_ok=True)
            if not (sets / rel).exists():
                Image.fromarray(coarsen(rgb, k)).save(sets / rel, optimize=True)
            rows.append(
                {
                    "set": "sweep",
                    "site_id": site,
                    "view_id": view,
                    "group": r.get("group"),
                    "split": r.get("split"),
                    "target_class": cls,
                    "present": present,
                    "k": k,
                    "gsd_eff_m": gsd * k,
                    "true_width_m": wt,
                    "w_app_eff_px": (wt / (gsd * k)) if (present and wt) else None,
                    "image": str(rel),
                }
            )
    (sets / "sweep_oblique_manifest.json").write_text(json.dumps(rows))
    positives = sum(r["present"] for r in rows) // len(KS)
    print(f"oblique sweep: {len(rows)} images; positives {positives} sites")


if __name__ == "__main__":
    main()
