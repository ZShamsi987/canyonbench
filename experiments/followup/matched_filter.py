"""The paper's location-informed matched filter with a configurable reference ring (Sec. 3,
App. The Sub-Pixel Band in Detail, App. Follow-Up Experiments in Detail).

The statistic compares the mean grey level under the mapped road segment nearest the image
centre (350 px window, mask dilated by ``core`` px) with the mean over a reference ring around
it, and standardises that contrast against the same statistic for the segment translated to 200
random positions that avoid the road. The default ring (5-10 px) lies outside the 3 px band any
removal edit touches, so a removal cannot pass the test by construction; the original ring of
the paper (2-6 px) is ``followup.build_sets.matched_filter_z``.

Used as a module by the analysis scripts; run directly it scores one image.

Usage:
    python -m experiments.followup.matched_filter IMAGE.png ROAD_MASK.png [--ring 5 10]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.followup.build_sets import _dilate4


def mf_z(
    g: np.ndarray,
    mask: np.ndarray,
    ring: tuple[int, int] = (5, 10),
    core: int = 1,
    seed: int = 2026,
) -> float | None:
    """Matched-filter z of the road segment nearest the centre (None if it cannot be scored).

    ``g`` is the grey image as floats, ``mask`` the boolean road mask of the same size.
    """

    w2 = 175
    h, w = g.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    k = np.argmin((ys - h // 2) ** 2 + (xs - w // 2) ** 2)
    y0 = int(np.clip(ys[k] - w2, 0, h - 2 * w2))
    x0 = int(np.clip(xs[k] - w2, 0, w - 2 * w2))
    seg = np.zeros_like(mask)
    seg[y0 : y0 + 2 * w2, x0 : x0 + 2 * w2] = mask[y0 : y0 + 2 * w2, x0 : x0 + 2 * w2]
    if seg.sum() < 100:
        return None
    sy, sx = np.where(seg)
    sy -= y0
    sx -= x0
    pad = ring[1] + 2
    tpl = np.zeros((2 * w2 + 2 * pad, 2 * w2 + 2 * pad), bool)
    tpl[sy + pad, sx + pad] = True
    cy_, cx_ = np.where(_dilate4(tpl, core))
    ry_, rx_ = np.where(_dilate4(tpl, ring[1]) & ~_dilate4(tpl, ring[0]))

    def stat(oy: int, ox: int) -> float | None:
        a, b = cy_ + oy - pad, cx_ + ox - pad
        c, d = ry_ + oy - pad, rx_ + ox - pad
        ka = (a >= 0) & (a < h) & (b >= 0) & (b < w)
        kc = (c >= 0) & (c < h) & (d >= 0) & (d < w)
        if ka.sum() < 50 or kc.sum() < 50:
            return None
        return float(g[a[ka], b[ka]].mean() - g[c[kc], d[kc]].mean())

    t = stat(y0, x0)
    md = _dilate4(mask, ring[1])
    r2 = np.random.default_rng(seed)
    null: list[float] = []
    tries = 0
    while len(null) < 200 and tries < 6000:
        tries += 1
        oy = int(r2.integers(0, h - 2 * w2))
        ox = int(r2.integers(0, w - 2 * w2))
        if md[sy + oy, sx + ox].sum() > 0.2 * len(sy):
            continue
        s = stat(oy, ox)
        if s is not None:
            null.append(s)
    if t is None or len(null) < 50:
        return None
    return float((t - np.mean(null)) / np.std(null))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("mask", type=Path, help="road mask (white = road)")
    parser.add_argument("--ring", type=int, nargs=2, default=(5, 10), metavar=("INNER", "OUTER"))
    args = parser.parse_args()
    g = np.asarray(Image.open(args.image).convert("L")).astype(float)
    mask = np.asarray(Image.open(args.mask).convert("L")) > 127
    print(mf_z(g, mask, ring=tuple(args.ring)))


if __name__ == "__main__":
    main()
