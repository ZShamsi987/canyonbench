"""Poster figure "Roads fall below one pixel": one stretch of road rendered at 3, 8, 16 and 24 km.

Each tile is the road nearest a fixed ground point, one square per rendered pixel, with the
rasterised road mask (yellow outlines) and the estimated road edges (dashed). Above each tile:
altitude and ground sample distance; below: apparent width and band. With ROWS = "both" a row of
full renders with the projected road mask is added on top.
Poster version of panels (b) and (d) of the paper's appendix overview figure: same site,
ground point and widths.

Usage: python fig_ladder.py FIGDATA_SITE_DIR OUT_PDF [both|pixels]
  (default: both, as on the poster)
  FIGDATA_SITE_DIR = <canyonbench-data>/followup/figure_inputs/site_0115
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterstyle as S

FD, OUT = Path(sys.argv[1]), sys.argv[2]
ROWS = sys.argv[3] if len(sys.argv) > 3 else "both"
ALTS = [3, 8, 16, 24]
WTRUE = 12.0  # this site's recovered road width (m), as in the paper's overview figure
S.apply()


def load(alt):
    d = FD / f"view_a{alt}km_nadir"
    rgb = np.asarray(Image.open(d / "rgb.png").convert("RGB"))
    m = np.asarray(Image.open(d / "road_mask.png").convert("L")) > 127
    cam = json.loads((d / "camera.json").read_text())
    return rgb, m, cam


views = {a: load(a) for a in ALTS}

W = S.COLW
gap = 0.24
tile = (W - 3 * gap) / 4
lab = 0.50  # height of a text line above or below a tile
row_gap = 0.20
H = lab + tile + lab + (tile + row_gap if ROWS == "both" else 0)
fig = plt.figure(figsize=(W, H), dpi=300)


def ax_of(left, b, w, h):
    return fig.add_axes([left / W, b / H, w / W, h / H])


def frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)
        sp.set_color(S.RULE)


def centred_pair(xc, y, bold, regular, va):
    """Bold + regular text set as one unit centred at xc (inches)."""
    t1 = fig.text(0, y / H, bold, ha="left", va=va, fontsize=S.FS, weight="bold")
    t2 = fig.text(0, y / H, regular, ha="left", va=va, fontsize=S.FS)
    w1, w2 = S.text_w(fig, t1), S.text_w(fig, t2)
    t1.set_x((xc - (w1 + w2) / 2) / W)
    t2.set_x((xc - (w1 + w2) / 2 + w1) / W)


pix_bot = lab
pix_top = pix_bot + tile

# ---- optional top row: full renders with the mapped road mask
if ROWS == "both":
    r_bot = pix_top + row_gap
    n = 1024
    for i, a in enumerate(ALTS):
        rgb, m, cam = views[a]
        ax = ax_of(i * (tile + gap), r_bot, tile, tile)
        ax.imshow(np.asarray(Image.fromarray(rgb).resize((n, n), Image.Resampling.LANCZOS)))
        ms = (
            np.asarray(
                Image.fromarray((m * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.BOX)
            )
            > 20
        )
        rgba = np.zeros((*ms.shape, 4))
        rgba[ms] = (*tuple(int(S.MASK[k : k + 2], 16) / 255 for k in (1, 3, 5)), 0.8)
        ax.imshow(rgba, interpolation="nearest", extent=(0, n, n, 0))
        frame(ax)
    title_y = r_bot + tile + 0.10
else:
    title_y = pix_top + 0.10

# ---- pixel row: one stretch of road, one square per rendered pixel
N = 12
m3_ = views[3][1]
g3 = views[3][2]["gsd_m_per_px"]
hh3 = m3_.shape[0]
py3, px3 = 380, 410  # ground point 0.35 km NW of the view centre
dxm, dym = (px3 - hh3 / 2) * g3, (py3 - hh3 / 2) * g3
for i, a in enumerate(ALTS):
    rgb, m, cam = views[a]
    hh, ww = m.shape
    ys, xs = np.where(m)
    gx = hh / 2 + dxm / cam["gsd_m_per_px"]
    gy = hh / 2 + dym / cam["gsd_m_per_px"]
    k = np.argmin((ys - gy) ** 2 + (xs - gx) ** 2)
    yc, xc = ys[k], xs[k]
    y0, x0 = yc - N // 2, xc - N // 2
    crop = rgb[y0 : y0 + N, x0 : x0 + N]
    mc = m[y0 : y0 + N, x0 : x0 + N]
    ax = ax_of(i * (tile + gap), pix_bot, tile, tile)
    ax.imshow(crop, interpolation="nearest", extent=(0, N, N, 0))
    for t in range(1, N):
        ax.axhline(t, color="white", lw=0.8, alpha=0.45)
        ax.axvline(t, color="white", lw=0.8, alpha=0.45)
    for yy, xx in zip(*np.where(mc), strict=False):
        ax.add_patch(Rectangle((xx, yy), 1, 1, fill=False, ec=S.MASK, lw=2.0, alpha=0.95))
    # estimated road edges: parallel to the local mask direction, w_app apart,
    # through the mask centroid
    sel = (np.abs(ys - yc) < 15) & (np.abs(xs - xc) < 15)
    P = np.c_[xs[sel] - x0 + 0.5, ys[sel] - y0 + 0.5]
    c0 = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov(P.T))
    d = evec[:, 1]
    nrm = np.array([-d[1], d[0]])
    wap = WTRUE / cam["gsd_m_per_px"]
    for sgn in (-1, 1):
        p = c0 + sgn * nrm * wap / 2
        ax.plot(
            [p[0] - d[0] * 20, p[0] + d[0] * 20],
            [p[1] - d[1] * 20, p[1] + d[1] * 20],
            color="white",
            lw=3.0,
            ls=(0, (2.4, 1.5)),
        )
    ax.set_xlim(0, N)
    ax.set_ylim(N, 0)
    frame(ax)
    xc_in = i * (tile + gap) + tile / 2
    centred_pair(xc_in, title_y, f"{a} km", f" · {cam['gsd_m_per_px']:.1f} m/px", "bottom")
    band = "resolved" if wap >= 2 else ("marginal" if wap >= 1 else "sub-pixel")
    if band == "sub-pixel":
        centred_pair(xc_in, pix_bot - 0.10, f"{wap:.2f} px · {band}", "", "top")
    else:
        centred_pair(xc_in, pix_bot - 0.10, "", f"{wap:.2f} px · {band}", "top")
    print(a, "km", f"gsd {cam['gsd_m_per_px']:.2f} m/px", f"w_app {wap:.2f} px", band)

S.check_bounds(fig)
fig.savefig(OUT)
print("wrote", OUT)
