"""Fixed-footprint coarsening with a camera-like point spread (App. Roads Only, by Class, and
at the Site Level: "Camera-like blur", Table psf).

The registered coarsening (``build_sets.coarsen``) averages k x k blocks: an ideal detector
with no optical blur. Real imagers blur before they sample. Here each clean 3 km nadir view is
first convolved with a Gaussian point spread whose MTF is 0.3 at the coarse grid's Nyquist
frequency (sigma = k * sqrt(-2 ln 0.3) / pi = 0.494 k fine pixels), then block-averaged
(detector integration; together about 0.19 MTF at Nyquist), rounded to 8 bits, and shown at the
original size by pixel replication, exactly as in the registered coarsening. The matched-filter
z (5-10 px ring) of every present road is recorded at each level.

Reads SRC_DIR/<site>/rgb.png (and road_mask.png for road sites) and the registered coarsening
manifest. Writes SETS_DIR/psf/<site>/kNNN.png, SETS_DIR/psf_manifest.json and
SETS_DIR/psf_mf.json (published as followup/manifests/optical_blur.json and
followup/reference/optical_blur_matched_filter.json). The published set used k = 1, 8, 32.

Usage:
    python -m experiments.followup.build_optical_blur_sets SRC_DIR SWEEP_MANIFEST SETS_DIR \
        [k ...]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from experiments.followup.matched_filter import mf_z

MTF_NYQ = 0.3


def psf_coarsen(rgb: np.ndarray, k: int) -> np.ndarray:
    """Gaussian optical blur (MTF ``MTF_NYQ`` at the coarse Nyquist), then k x k averaging."""

    sigma = k * math.sqrt(-2 * math.log(MTF_NYQ)) / math.pi
    bl = np.stack(
        [gaussian_filter(rgb[..., c].astype(np.float64), sigma, mode="reflect") for c in range(3)],
        -1,
    )
    h, w, c = bl.shape
    small = np.round(bl.reshape(h // k, k, w // k, k, c).mean(axis=(1, 3))).clip(0, 255)
    small = small.astype(np.uint8)
    return np.repeat(np.repeat(small, k, axis=0), k, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path, help="directory of <site>/rgb.png 3 km nadir views")
    parser.add_argument("manifest", type=Path, help="registered coarsening manifest")
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("ks", type=int, nargs="*", default=[8, 32], help="levels (default 8 32)")
    args = parser.parse_args()
    src, out, ks = args.src, args.out, args.ks

    sweep = json.loads(args.manifest.read_text())
    rows, mf = [], {}
    sites = sorted({p.name for p in src.iterdir() if (p / "rgb.png").exists()})
    for s in sites:
        base = {m["k"]: m for m in sweep if m["site_id"] == s}
        if not base:
            continue
        rgb = np.asarray(Image.open(src / s / "rgb.png").convert("RGB"))
        mpath = src / s / "road_mask.png"
        mask = (np.asarray(Image.open(mpath).convert("L")) > 127) if mpath.exists() else None
        for k in ks:
            rel = Path("psf") / s / f"k{k:03d}.png"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            img = psf_coarsen(rgb, k)
            Image.fromarray(img).save(out / rel, optimize=True)
            m = dict(base[k])
            m.update({"set": "psf", "image": str(rel)})
            rows.append(m)
            if m["target_class"] == "road" and m["present"] and mask is not None:
                g = np.asarray(Image.fromarray(img).convert("L")).astype(float)
                mf[f"{s}|{k}"] = mf_z(g, mask)
    (out / "psf_manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "psf_mf.json").write_text(json.dumps(mf, indent=1))
    det = {
        k: sum(1 for kk, v in mf.items() if kk.endswith(f"|{k}") and v is not None and abs(v) > 3)
        for k in ks
    }
    print(
        len(rows),
        "images;",
        "filter detects road (|z|>3):",
        {k: f"{det[k]}/{sum(kk.endswith(f'|{k}') for kk in mf)}" for k in ks},
    )


if __name__ == "__main__":
    main()
