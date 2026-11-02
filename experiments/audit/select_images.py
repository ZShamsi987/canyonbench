"""Select and render the 128 images of the blinded human audit (App. Blinded Audit of the Follow-Up
Images).

Groups (seed 2026):
  A  all 40 removed 24 km views;
  B  40 removed views at 3 and 8 km (20 of each, sampled at random);
  C  the unedited 24 km views whose road the matched filter cannot detect (|z| < 3 with either
     the 2-6 px or the 5-10 px reference ring; 14 views);
  D  the 24 road-free 3 km scenes of the coarsening set at k = 1;
  E  10 unedited clean 3 or 8 km views with a clearly detectable road (|z| > 5), as decoys.
Image IDs (IMG-101 ...) are assigned in a random order. Each image is rendered exactly as the
models received it: a 768 px LANCZOS thumbnail saved as JPEG at quality 90.

Reads the rendered sets (``--sets-dir``, from ``followup/build_sets.py``) with their manifests
and the 5-10 px ring z of ``followup/analysis/removal_checks.json``. Writes
``OUT_DIR/images/<image id>.jpg`` and the full key ``OUT_DIR/key_full.csv`` (group, site, view,
condition, source image, 2-6 px ring z). The published ``audit/key.csv`` keeps the columns
needed for scoring: image_id, group, site_id, view_id.

Usage:
    python -m experiments.audit.select_images --sets-dir SETS_DIR --out-dir AUDIT_WORK_DIR \
        --data-root ../canyonbench-data
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image

from experiments.common import Row, add_data_root_argument, layout_from_args, outer_ring_z


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_root_argument(parser)
    parser.add_argument("--sets-dir", type=Path, required=True, help="rendered follow-up sets")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    layout = layout_from_args(args)
    sets: Path = args.sets_dir
    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)

    rem = json.loads((sets / "removal_manifest.json").read_text())
    sw = json.loads((sets / "sweep_manifest.json").read_text())
    rc = outer_ring_z(layout)
    rng = random.Random(2026)

    def alt(r: Row) -> str:
        return str(r["view_id"].split("_")[1])

    def undetectable(r: Row) -> bool:
        z = rc.get(f"{r['site_id']}|{r['view_id']}|orig")
        return (r["mf_z"] is not None and abs(r["mf_z"]) < 3) or (z is not None and abs(z) < 3)

    items = [("A_removed_24km", r) for r in rem if r["condition"] == "rm3" and alt(r) == "a24km"]
    b3 = [r for r in rem if r["condition"] == "rm3" and alt(r) == "a3km"]
    b8 = [r for r in rem if r["condition"] == "rm3" and alt(r) == "a8km"]
    items += [("B_removed_3-8km", r) for r in rng.sample(b3, 20) + rng.sample(b8, 20)]
    items += [
        ("C_unedited_undetectable_24km", r)
        for r in rem
        if r["condition"] == "orig" and alt(r) == "a24km" and undetectable(r)
    ]
    items += [
        ("D_roadfree_3km", r)
        for r in sw
        if r["k"] == 1 and r["target_class"] == "road" and not r["present"]
    ]
    decoys = [
        r
        for r in rem
        if r["condition"] == "orig"
        and alt(r) in ("a3km", "a8km")
        and r.get("variant") == "clean"
        and r["mf_z"] is not None
        and abs(r["mf_z"]) > 5
    ]
    items += [("E_decoy_unedited_road", r) for r in rng.sample(decoys, 10)]

    ids = list(range(len(items)))
    rng.shuffle(ids)
    key = []
    for (group, r), n in zip(items, ids, strict=True):
        image_id = f"IMG-{n + 101:03d}"
        im = Image.open(sets / r["image"]).convert("RGB")
        im.thumbnail((768, 768), Image.Resampling.LANCZOS)
        im.save(
            args.out_dir / "images" / f"{image_id}.jpg", format="JPEG", quality=90, optimize=True
        )
        key.append(
            {
                "image_id": image_id,
                "group": group,
                "site_id": r["site_id"],
                "view_id": r["view_id"],
                "condition": r.get("condition", "sweep_k1"),
                "source_image": r["image"],
                "mf_z_inner": r.get("mf_z"),
            }
        )
    key.sort(key=lambda x: x["image_id"])
    with (args.out_dir / "key_full.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    print(len(key), "images")


if __name__ == "__main__":
    main()
