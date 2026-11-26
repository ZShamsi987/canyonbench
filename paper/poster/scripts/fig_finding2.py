"""Poster figure, Finding 2: road answers barely track resolvability; U-Net and water answers do.

Poster layout of the paper's Fig. 3, with the same data and site-level 95 % intervals
(cluster bootstrap over sites):
(a) the 160 unedited follow-up road views by resolvability band: the six VLMs, the held-out
    U-Net, and matched-filter detection (|z| > 3);
(b) fixed-footprint coarsening (k = 1, 8, 32): "yes" on scenes containing the queried class, by
    each site's estimated apparent width, four proprietary VLMs pooled; bins with fewer than
    three sites are omitted.

Usage: python fig_finding2.py ANALYSIS_JSON OUT_PDF
  ANALYSIS_JSON = <canyonbench-data>/followup/analysis/bands_indexing_context.json
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterstyle as S

D = json.loads(Path(sys.argv[1]).read_text())
OUT = sys.argv[2]
S.apply()

W = S.COLW
top, bot = 0.62, 1.06
ph = 3.40
H = top + ph + bot
fig = plt.figure(figsize=(W, H), dpi=300)
la, wa = 1.42, 5.55
lb, wb = 8.42, 5.0
ax = fig.add_axes([la / W, bot / H, wa / W, ph / H])
bx = fig.add_axes([lb / W, bot / H, wb / W, ph / H])

LWD, ELW, CAP, MSZ = 4.0, 2.4, 7, 15
for a in (ax, bx):
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.set_ylim(0, 108)
    a.set_yticks([0, 25, 50, 75, 100])
    a.grid(axis="y", color=S.GRID, lw=1.4, zorder=0.5)
    a.set_axisbelow(True)
    a.tick_params(axis="x", length=0, pad=10)

# ---- (a) roads only, same views
BANDS = ("resolved", "marginal", "subpixel")
XL = ["resolved\n≥ 2 px", "marginal\n1–2 px", "sub-pixel\n< 1 px"]
x0 = np.arange(3.0)
ax.axvspan(1.55, 2.45, color=S.BAND, lw=0, zorder=0)
br = D["bands_roads"]
series = [("filter", S.MUTED, "^", -0.12, (0, (4, 2.5))), ("unet", S.UNET, "s", 0.12, "-")]
for key, col, mk, dx, ls in series:
    v = np.array([br[key][b][:3] for b in BANDS]) * 100
    xs = x0 + dx
    ax.plot(xs, v[:, 0], color=col, lw=LWD if key == "unet" else 3.0, ls=ls, zorder=3)
    ax.errorbar(
        xs,
        v[:, 0],
        yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
        fmt="none",
        ecolor=col,
        elinewidth=ELW,
        capsize=CAP,
        capthick=ELW,
        zorder=3.1,
    )
    ax.plot(
        xs,
        v[:, 0],
        ls="none",
        marker=mk,
        ms=MSZ,
        mfc=col if mk != "^" else "white",
        mec=col,
        mew=2.6,
        zorder=3.2,
    )
    print(key, np.round(v, 1).tolist())
vl = np.array([br["proprietary"][b][0] for b in BANDS]) * 100
vo = np.array([br["open"][b][0] for b in BANDS]) * 100
assert (vl == 100).all() and (vo == 100).all()  # every VLM: 100 % in every band
ax.plot(x0, vl, color=S.VLM, lw=LWD + 0.5, zorder=4)
ax.plot(x0, vl, ls="none", marker="o", ms=MSZ + 1, mfc=S.VLM, mec=S.VLM, zorder=4.1)
ax.text(
    1.0,
    103.5,
    "all six VLMs: 100%",
    ha="center",
    va="bottom",
    fontsize=S.TICK,
    color=S.VLM,
    weight="bold",
)
ax.text(1.26, 27, "U-Net", ha="left", va="center", fontsize=S.TICK, color=S.UNET, weight="bold")
ax.text(
    -0.38,
    51,
    "matched\nfilter",
    ha="left",
    va="center",
    fontsize=S.TICK,
    color=S.MUTED,
    linespacing=1.05,
)
ax.set_xlim(-0.45, 2.45)
ax.set_xticks(x0)
ax.set_xticklabels(XL, linespacing=1.15)
ax.set_ylabel("“yes”, detected (%)", labelpad=8, fontsize=S.TICK)

# ---- (b) fixed footprint by class
WB = ("ge5", "2to5", "1to2", "lt1")
XB = ["≥ 5", "2–5", "1–2", "< 1"]
xb = np.arange(4.0)
bx.axvspan(2.55, 3.45, color=S.BAND, lw=0, zorder=0)
sw = D["sweep_width"]
cls_style = [
    ("road", "-", "o", "full", 0.0),
    ("field", (0, (1.2, 1.6)), "D", "white", -0.1),
    ("water", (0, (4, 2.5)), "o", "white", 0.1),
]
ends = {}
for cls, ls, mk, fill, dx in cls_style:
    pts = [
        (i, sw[f"{cls}|proprietary|{b}"])
        for i, b in enumerate(WB)
        if sw[f"{cls}|proprietary|{b}"][4] >= 3
    ]
    xs = np.array([xb[i] + dx for i, _ in pts])
    v = np.array([p[:3] for _, p in pts]) * 100
    bx.plot(xs, v[:, 0], color=S.VLM, lw=LWD if cls == "road" else 3.4, ls=ls, zorder=3)
    bx.errorbar(
        xs,
        v[:, 0],
        yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
        fmt="none",
        ecolor=S.VLM,
        elinewidth=ELW,
        capsize=CAP,
        capthick=ELW,
        zorder=3.1,
    )
    bx.plot(
        xs,
        v[:, 0],
        ls="none",
        marker=mk,
        ms=MSZ if mk != "D" else MSZ - 2,
        mfc=S.VLM if fill == "full" else "white",
        mec=S.VLM,
        mew=2.6,
        zorder=3.2,
    )
    ends[cls] = (xs[-1], v[-1, 0])
    print(cls, [(int(i), round(float(a), 1)) for (i, _), a in zip(pts, v[:, 0], strict=False)])
xlab = 3.30
bx.text(xlab, ends["road"][1] + 3, "road", ha="left", va="center", fontsize=S.TICK, weight="bold")
bx.text(xlab, ends["field"][1] - 4, "field", ha="left", va="center", fontsize=S.TICK)
bx.text(xlab, ends["water"][1], "water", ha="left", va="center", fontsize=S.TICK)
bx.text(3.0, 50, "sub-pixel", ha="center", va="center", fontsize=S.TICK, color=S.MUTED)
bx.set_xlim(-0.45, 3.95)
bx.set_xticks(xb)
bx.set_xticklabels(XB)
bx.set_xlabel("apparent width (px)", labelpad=8)
bx.set_ylabel("“yes” if present (%)", labelpad=8, fontsize=S.TICK)


def panel_title(a, text):
    x = a.get_position().x0 * W - 1.30
    fig.text(x / W, (H - 0.08) / H, text, fontsize=S.FS, weight="bold", ha="left", va="top")


panel_title(ax, "Road views by band")
panel_title(bx, "Same scene, coarser pixels")

S.check_bounds(fig)
fig.savefig(OUT)
print("wrote", OUT)
