"""Build the coarsening and removal image sets of the follow-up experiments (Sec. 4,
App. Follow-Up Experiments in Detail).

Both sets are derived from the rendered benchmark views; nothing new is acquired.

Fixed-footprint coarsening. Each site's clean 3 km nadir view is averaged over k x k pixel
blocks, k in {1, 2, 4, ..., 128}, rounded to 8 bits, and redisplayed at the original 1024 px by
pixel replication: the image a coarser sensor would record of the same ground footprint. This
separates the two effects that altitude couples (resolution and scene content), and pushes water
and fields below one pixel as well as roads.

Verified removal. Every road-target view with the road present is edited four ways: unchanged,
the road removed with its mask dilated by 1 px and by 3 px, and a control that applies the same
edit to the same-shaped region translated off the road. Removal is a hard (unfeathered) Telea
inpaint with texture restored from a nearby off-road donor, and every edit is checked with the
location-informed matched filter of the paper (2-6 px ring).

Per-site true widths come from the paper's estimator (median of twice the distance transform,
in metres) applied to the 3 km nadir mask mapped back onto the 2 m working grid; on the one site
whose source raster is held locally this reproduces the full-tile value (12.0 m). The script
prints the recovered sub-pixel band so it can be checked against the main set (40 views at
24 km and 23 at 16 km, 16 sites).

Writes OUT_DIR/sweep/<site>/kNNN.png, OUT_DIR/removal/<site>/<view>/<condition>.png,
OUT_DIR/sweep_manifest.json, OUT_DIR/removal_manifest.json and OUT_DIR/analytic_width.json
(published as followup/manifests/sweep.json, manifests/removal.json and
reference/analytic_width.json).

Usage:
    python -m experiments.followup.build_sets DATASET_DIR OUT_DIR [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WORKING_GRID_M = 2.0
KS = (1, 2, 4, 8, 16, 32, 64, 128)
SEED = 2026


# --------------------------------------------------------------------- widths
def estimator_m(mask: np.ndarray, res_m: float) -> float | None:
    """The paper's width estimator: median(2 * EDT) over mask pixels, in metres."""

    m = np.pad(mask.astype(np.uint8), 1)  # frame edge counts as boundary
    if not m.any():
        return None
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return float(np.median(d[m > 0] * 2)) * res_m


def recovered_width_m(view_mask: np.ndarray, gsd: float) -> float | None:
    """Map a view mask back onto the 2 m working grid, then apply the estimator."""

    n = round(view_mask.shape[0] * gsd / WORKING_GRID_M)
    idx = np.minimum((np.arange(n) * view_mask.shape[0] / n).astype(int), view_mask.shape[0] - 1)
    back = view_mask[np.ix_(idx, idx)]
    return estimator_m(back, WORKING_GRID_M)


# ------------------------------------------------------------- matched filter
def _dilate(m: np.ndarray, it: int) -> np.ndarray:
    if it <= 0:
        return m.copy()
    return cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=it).astype(bool)


def _dilate4(m: np.ndarray, it: int) -> np.ndarray:
    """4-connected dilation, identical to the paper's matched-filter code."""

    for _ in range(it):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = n
    return m


def matched_filter_z(gray: np.ndarray, mask: np.ndarray, seed: int) -> float | None:
    """Location-informed matched filter of the paper (App. The Sub-Pixel Band in Detail).

    350 px road segment nearest the image centre; signal = mean grey under the
    1-px-dilated segment minus a 2-6 px ring; null = the same statistic for the
    segment translated to 200 random positions that avoid the true road.
    """

    w2 = 175
    h, w = gray.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    k = np.argmin((ys - h // 2) ** 2 + (xs - w // 2) ** 2)
    cy, cx = int(ys[k]), int(xs[k])
    y0 = int(np.clip(cy - w2, 0, h - 2 * w2))
    x0 = int(np.clip(cx - w2, 0, w - 2 * w2))
    seg = np.zeros_like(mask)
    seg[y0 : y0 + 2 * w2, x0 : x0 + 2 * w2] = mask[y0 : y0 + 2 * w2, x0 : x0 + 2 * w2]
    if seg.sum() < 100:
        return None
    sy, sx = np.where(seg)
    sy = sy - y0
    sx = sx - x0
    # Template geometry is translation-invariant: build core/ring once.
    tpl = np.zeros((2 * w2 + 16, 2 * w2 + 16), bool)
    tpl[sy + 8, sx + 8] = True
    core_t = _dilate4(tpl, 1)
    ring_t = _dilate4(tpl, 6) & ~_dilate4(tpl, 2)
    cy_, cx_ = np.where(core_t)
    ry_, rx_ = np.where(ring_t)

    def stat(oy: int, ox: int) -> float | None:
        a, b = cy_ + oy - 8, cx_ + ox - 8
        c, d = ry_ + oy - 8, rx_ + ox - 8
        ka = (a >= 0) & (a < h) & (b >= 0) & (b < w)
        kc = (c >= 0) & (c < h) & (d >= 0) & (d < w)
        if ka.sum() < 50 or kc.sum() < 50:
            return None
        return float(gray[a[ka], b[ka]].mean() - gray[c[kc], d[kc]].mean())

    t = stat(y0, x0)
    md4 = _dilate4(mask, 4)
    rng = np.random.default_rng(seed)
    null: list[float] = []
    tries = 0
    while len(null) < 200 and tries < 6000:
        tries += 1
        oy = int(rng.integers(0, h - 2 * w2))
        ox = int(rng.integers(0, w - 2 * w2))
        if md4[sy + oy, sx + ox].sum() > 0.2 * len(sy):
            continue
        s = stat(oy, ox)
        if s is not None:
            null.append(s)
    if t is None or len(null) < 50:
        return None
    arr = np.asarray(null)
    return float((t - arr.mean()) / arr.std())


# -------------------------------------------------------------------- removal
DONOR_OFFSETS = [
    (dy * r, dx * r)
    for r in (10, 16, 24, 36, 52)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
]


def remove_region(
    rgb: np.ndarray, region: np.ndarray, avoid: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Hard inpaint of ``region`` with texture restored from an off-road donor.

    Telea inpainting sets the low-frequency fill from the region boundary; the
    high-frequency residual (sigma 1.5 px) is copied from the same region
    translated to whichever nearby offset overlaps ``avoid`` (all mapped
    roads, dilated) least. Every region pixel is replaced: no feathering, so no
    fraction of the original feature can survive inside the region.
    """

    reg = region.astype(np.uint8)
    fill = cv2.inpaint(rgb, reg * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
    src = rgb.astype(np.float32)
    hf = src - cv2.GaussianBlur(src, (0, 0), 1.5)
    ys, xs = np.where(reg > 0)
    h, w = reg.shape
    best = None
    for dy, dx in DONOR_OFFSETS:
        y2 = np.clip(ys + dy, 0, h - 1)
        x2 = np.clip(xs + dx, 0, w - 1)
        bad = float(avoid[y2, x2].mean()) if len(ys) else 0.0
        if best is None or bad < best[0]:
            best = (bad, dy, dx)
    assert best is not None
    _, dy, dx = best
    out = src.copy()
    y2 = np.clip(ys + dy, 0, h - 1)
    x2 = np.clip(xs + dx, 0, w - 1)
    out[ys, xs] = fill[ys, xs] + hf[y2, x2]
    return np.clip(out, 0, 255).astype(np.uint8), {
        "donor_offset": [int(dy), int(dx)],
        "donor_on_road_fraction": round(best[0], 4),
        "region_fraction": round(float(reg.mean()), 5),
    }


def control_region(region: np.ndarray, avoid: np.ndarray, seed: int) -> tuple[np.ndarray, float]:
    """Same-shaped region translated (with wrap) to the offset touching roads least."""

    rng = np.random.default_rng(seed)
    h, w = region.shape
    best = None
    area = max(int(region.sum()), 1)
    for _ in range(400):
        dy = int(rng.integers(h // 8, h - h // 8))
        dx = int(rng.integers(w // 8, w - w // 8))
        moved = np.roll(region, (dy, dx), axis=(0, 1))
        overlap = float((moved & avoid).sum()) / area
        if best is None or overlap < best[0]:
            best = (overlap, moved)
            if overlap == 0:
                break
    assert best is not None
    return best[1], best[0]


# --------------------------------------------------------------------- helpers
def read_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def read_mask(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L")) > 127


def gray_of(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb).convert("L")).astype(float)


def coarsen(rgb: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return rgb.copy()
    h, w, c = rgb.shape
    small = rgb.reshape(h // k, k, w // k, k, c).astype(np.float64).mean(axis=(1, 3))
    small = np.round(small).astype(np.uint8)
    return np.repeat(np.repeat(small, k, axis=0), k, axis=1)


# ----------------------------------------------------------------------- jobs
def job_sweep(args: tuple) -> list[dict]:
    dataset, out, row, width_m = args
    site, view, cls = row["site_id"], row["view_id"], row["target_class"]
    vdir = dataset / site / view
    rgb = read_rgb(vdir / "rgb.png")
    man = json.loads((vdir / "view_manifest.json").read_text())
    gsd = float(man["camera"]["gsd_m_per_px"])
    present = bool(((man.get("features") or {}).get(cls) or {}).get("present"))
    rows = []
    for k in KS:
        rel = Path("sweep") / site / f"k{k:03d}.png"
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            Image.fromarray(coarsen(rgb, k)).save(dst, optimize=True)
        eff = gsd * k
        rows.append(
            {
                "set": "sweep",
                "site_id": site,
                "view_id": view,
                "group": row.get("group"),
                "split": row.get("split"),
                "target_class": cls,
                "present": present,
                "k": k,
                "gsd_eff_m": eff,
                "true_width_m": width_m,
                "w_app_eff_px": (width_m / eff) if (present and width_m) else None,
                "image": str(rel),
            }
        )
    return rows


def job_removal(args: tuple) -> list[dict]:
    dataset, out, row, width_m = args
    site, view = row["site_id"], row["view_id"]
    clean_view = view.replace("_degraded", "")
    rgb = read_rgb(dataset / row["image_path"])
    mask = read_mask(dataset / site / clean_view / "road_mask.png")
    man = json.loads((dataset / site / clean_view / "view_manifest.json").read_text())
    gsd = float(man["camera"]["gsd_m_per_px"])
    avoid = _dilate(mask, 6)
    seed = SEED + (zlib.crc32(f"{site}/{view}".encode()) & 0xFFFF)
    conds: dict[str, tuple[np.ndarray, dict]] = {"orig": (rgb, {})}
    for r in (1, 3):
        region = _dilate(mask, r)
        img, info = remove_region(rgb, region, _dilate(mask, r + 2))
        conds[f"rm{r}"] = (img, info)
    ctl, overlap = control_region(_dilate(mask, 1), avoid, seed)
    img, info = remove_region(rgb, ctl, avoid)
    info["control_road_overlap"] = round(overlap, 4)
    conds["ctl1"] = (img, info)
    rows = []
    for name, (img, info) in conds.items():
        rel = Path("removal") / site / view / f"{name}.png"
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            Image.fromarray(img).save(dst, optimize=True)
        z = matched_filter_z(gray_of(img), mask, seed=SEED)
        rows.append(
            {
                "set": "removal",
                "site_id": site,
                "view_id": view,
                "group": row.get("group"),
                "split": row.get("split"),
                "variant": row.get("variant"),
                "target_class": "road",
                "present": True,
                "condition": name,
                "gsd_m": gsd,
                "true_width_m": width_m,
                "w_app_px": (width_m / gsd) if width_m else None,
                "mf_z": z,
                "image": str(rel),
                **info,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path, help="rendered benchmark dataset (with index.json)")
    ap.add_argument("out", type=Path, help="output directory for the image sets")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N jobs per set")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = json.loads((a.dataset / "index.json").read_text())

    # 1) per-site true widths from the clean 3 km nadir view, every class
    nadir3 = {
        r["site_id"]: r
        for r in index
        if r["variant"] == "clean" and r["view_id"].startswith("view_a3km_nadir")
    }
    widths: dict[tuple[str, str], float | None] = {}
    for site, r in sorted(nadir3.items()):
        vdir = a.dataset / site / r["view_id"]
        gsd = float(json.loads((vdir / "view_manifest.json").read_text())["camera"]["gsd_m_per_px"])
        for cls in ("road", "water", "field"):
            p = vdir / f"{cls}_mask.png"
            widths[(site, cls)] = recovered_width_m(read_mask(p), gsd) if p.exists() else None

    by_cls = defaultdict(list)
    for (site, cls), w in widths.items():
        if w and nadir3[site]["target_class"] == cls and nadir3[site]["case_type"] != "negative":
            by_cls[cls].append(w)
    print("median recovered width by target class (paper: road 11.6, water 119.8, field 51.2):")
    for cls, v in sorted(by_cls.items()):
        print(f"  {cls:6s} n={len(v):3d} median={np.median(v):7.2f} m")

    # 2) analytic widths for every view, and the recovered sub-pixel band
    width_rows = []
    for r in index:
        clean_view = r["view_id"].replace("_degraded", "")
        man = json.loads((a.dataset / r["site_id"] / clean_view / "view_manifest.json").read_text())
        gsd = float(man["camera"]["gsd_m_per_px"])
        cls = r["target_class"]
        present = bool(((man.get("features") or {}).get(cls) or {}).get("present"))
        wt = widths.get((r["site_id"], cls))
        width_rows.append(
            {
                "site_id": r["site_id"],
                "view_id": r["view_id"],
                "variant": r["variant"],
                "group": r.get("group"),
                "split": r.get("split"),
                "target_class": cls,
                "case_type": r.get("case_type"),
                "present": present,
                "gsd_m_per_px": gsd,
                "true_width_m": wt,
                "analytic_width_px": (wt / gsd) if (present and wt) else None,
            }
        )
    (a.out / "analytic_width.json").write_text(json.dumps(width_rows))
    sub = [
        w for w in width_rows if w["analytic_width_px"] is not None and w["analytic_width_px"] < 1
    ]
    alt = Counter(w["view_id"].split("_")[1] for w in sub)
    cls = Counter(w["target_class"] for w in sub)
    print(
        f"recovered sub-pixel band: {len(sub)} views, {len({w['site_id'] for w in sub})} sites; "
        f"by altitude {dict(alt)}; by class {dict(cls)}  "
        "(main set: 63 = 40@24km + 23@16km, 16 sites)"
    )

    # 3) jobs
    sweep_jobs = [
        (a.dataset, a.out, r, widths.get((r["site_id"], r["target_class"])))
        for r in nadir3.values()
    ]
    removal_rows = [
        r
        for r in index
        if r["target_class"] == "road"
        and any(
            w["site_id"] == r["site_id"] and w["view_id"] == r["view_id"] and w["present"]
            for w in width_rows
        )
    ]
    removal_jobs = [(a.dataset, a.out, r, widths.get((r["site_id"], "road"))) for r in removal_rows]
    if a.limit:
        sweep_jobs, removal_jobs = sweep_jobs[: a.limit], removal_jobs[: a.limit]
    print(
        f"jobs: sweep {len(sweep_jobs)} views x {len(KS)} k; removal {len(removal_jobs)} views x 4",
        flush=True,
    )
    with Pool(a.workers) as pool:
        sweep = [
            row for rows in pool.imap_unordered(job_sweep, sweep_jobs, chunksize=2) for row in rows
        ]
        removal = []
        for i, rows in enumerate(pool.imap_unordered(job_removal, removal_jobs, chunksize=1)):
            removal.extend(rows)
            if (i + 1) % 25 == 0:
                print(f"  removal {i + 1}/{len(removal_jobs)}", flush=True)
    (a.out / "sweep_manifest.json").write_text(json.dumps(sweep))
    (a.out / "removal_manifest.json").write_text(json.dumps(removal))

    # 4) removal verification summary
    def summarize(rows: list[dict], label: str) -> None:
        for cond in ("orig", "rm1", "rm3", "ctl1"):
            z = [abs(r["mf_z"]) for r in rows if r["condition"] == cond and r["mf_z"] is not None]
            if z:
                print(
                    f"  {label:9s} {cond:5s} n={len(z):3d} median|z|={np.median(z):6.2f} "
                    f"|z|>3: {sum(v > 3 for v in z)}/{len(z)}"
                )

    sub_keys = {(w["site_id"], w["view_id"]) for w in sub}
    summarize([r for r in removal if (r["site_id"], r["view_id"]) in sub_keys], "sub-pixel")
    summarize([r for r in removal if (r["site_id"], r["view_id"]) not in sub_keys], "other")
    print("BUILD OK")


if __name__ == "__main__":
    main()
