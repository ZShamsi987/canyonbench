"""Poster figure, Finding 1: the answer survives removal of the mapped road; the pointing moves.

Poster layout of the paper's headline figure (Fig. 2). Every value is a count printed in the
camera-ready paper; nothing is recomputed from raw runs.
  (a) tab_removal.tex "kept" columns on the 128 filter-verified views: 3-8 km | 16 km | 24 km.
  (b) tab_audit.tex, images both blinded auditors judge road-free: removed (22 views) "yes" |
      road-free "yes" (19 scenes).
  (c) tab_removal.tex "cells on road" at 24 km, unedited -> removed; reference lines from its
      caption: always citing the four centre cells 66 %, uniform citing 29 %.
  U-Net: (a) main text, "loses 11 of its 26 detections at 3-8 km" -> 15/26 kept;
         (b) tab_audit.tex caption, "a road on 0 of the 9 such removed views in its test split".

Usage: python fig_finding1.py OUT_PDF
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterstyle as S

RAMP = ["#F0A06F", S.VLM, "#8A3000"]  # 3-8 km, 16 km, 24 km (light -> dark), as in the paper
LINK = S.VLM_LIGHT

# name, kept (3-8, 16, 24 km), audit "yes" (removed, road-free),
# cells on the road at 24 km (unedited, removed)
VLMS = [
    ("GPT-5.6-sol", [(63, 63), (37, 39), (24, 26)], [(20, 22), (11, 19)], (84, 51)),
    ("Claude-Opus-5", [(62, 63), (35, 39), (21, 26)], [(15, 22), (8, 19)], (81, 52)),
    ("Gemini-3.1-Pro", [(63, 63), (37, 39), (23, 26)], [(19, 22), (8, 19)], (91, 45)),
    ("Qwen3.8-Max", [(63, 63), (36, 39), (23, 26)], [(19, 22), (12, 17)], (74, 48)),
    ("Qwen3-VL-235B", [(59, 61), (36, 39), (18, 25)], [(13, 14), (7, 8)], (57, 44)),
    ("Qwen3-VL-8B", [(29, 29), (23, 25), (16, 21)], [(11, 16), (6, 10)], (48, 43)),
]
UNET_KEPT_38 = (15, 26)
UNET_AUDIT_RM = (0, 9)
CENTRE4, UNIFORM = 66, 29

ROW_Y = [0, 1, 2, 3, 4.45, 5.45, 6.9]  # 4 proprietary | 2 open-weight | U-Net
NAMES = [v[0] for v in VLMS] + ["U-Net (in-domain)"]
YMIN, YMAX = -0.6, 7.5
MS = 15  # marker size (pt)
MEW = 2.6

S.apply()
W = S.COLW
lab_w, pgap, rmargin = 2.95, 0.72, 0.30
pw = (W - lab_w - 2 * pgap - rmargin) / 3
bot, top_pad = 1.08, 1.02
ph = 3.8
H = bot + ph + top_pad
fig = plt.figure(figsize=(W, H), dpi=300)
axes = [fig.add_axes([(lab_w + i * (pw + pgap)) / W, bot / H, pw / W, ph / H]) for i in range(3)]


def pct(f):
    return 100 * f[0] / f[1]


def dotp(ax, x, y, fc, ec, marker="o", ms=MS, z=4):
    ax.plot(
        [x], [y], ls="none", marker=marker, ms=ms, mfc=fc, mec=ec, mew=MEW, zorder=z, clip_on=False
    )


def setup_panel(ax, lo=0, hi=100, ticks=(0, 50, 100), minor=(25, 75)):
    ax.set_xlim(lo, hi)
    ax.set_ylim(YMAX, YMIN)
    ax.set_xticks(ticks)
    ax.set_xticks(minor, minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="x", which="both", color=S.GRID, lw=1.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    for y in ROW_Y:  # faint row guides carry the eye across the panel gaps
        ax.axhline(y, color=S.GRID, lw=1.1, zorder=0.4)
    for ysep in (3.72, 6.17):
        ax.axhline(ysep, color=S.RULE, lw=1.4, zorder=0.6)


def link(ax, x0, x1, y):
    ax.plot([min(x0, x1), max(x0, x1)], [y, y], color=LINK, lw=3.0, zorder=2, solid_capstyle="butt")


# ---- row labels
for y, n in zip(ROW_Y, NAMES, strict=False):
    fig.text(
        (lab_w - 0.16) / W,
        (bot + ph * (YMAX - y) / (YMAX - YMIN)) / H,
        n,
        ha="right",
        va="center",
        fontsize=S.TICK,
        color=S.UNET if n.startswith("U-Net") else S.INK,
    )

# ---- (a) "yes" kept after verified removal, by altitude
ax = axes[0]
setup_panel(ax, 50, 100, (50, 75, 100), (62.5, 87.5))
for y, v in zip(ROW_Y, VLMS, strict=False):
    xs = [pct(k) for k in v[1]]
    link(ax, min(xs), max(xs), y)
    for x, c, zz in zip(xs, RAMP, (4, 4.1, 4.2), strict=False):  # darkest (24 km) on top
        dotp(ax, x, y, c, "white", z=zz)
dotp(ax, pct(UNET_KEPT_38), ROW_Y[-1], S.UNET, "white", marker="s", ms=MS - 1)
ax.text(
    pct(UNET_KEPT_38) + 3.0,
    ROW_Y[-1],
    "3–8 km",
    ha="left",
    va="center",
    fontsize=S.TICK,
    color=S.UNET,
)
ax.set_xlabel("“yes” kept (%)", labelpad=8)

# ---- (b) "yes" on images both auditors judge road-free
ax = axes[1]
setup_panel(ax)
for y, v in zip(ROW_Y, VLMS, strict=False):
    rm, rf = pct(v[2][0]), pct(v[2][1])
    link(ax, rm, rf, y)
    dotp(ax, rf, y, "white", S.VLM, z=4)
    dotp(ax, rm, y, S.VLM, "white", z=5)
dotp(ax, pct(UNET_AUDIT_RM), ROW_Y[-1], S.UNET, "white", marker="s", ms=MS - 1)
ax.text(
    pct(UNET_AUDIT_RM) + 7,
    ROW_Y[-1],
    "0 of 9",
    ha="left",
    va="center",
    fontsize=S.TICK,
    color=S.UNET,
)
ax.set_xlabel("“yes” (%)", labelpad=8)

# ---- (c) cited cells on the road at 24 km, unedited -> removed
ax = axes[2]
setup_panel(ax, 25, 100, (25, 50, 75, 100), ())
for xref, lab in ((UNIFORM, "uniform"), (CENTRE4, "centre 4")):
    ax.axvline(xref, color="#7A7A7A", lw=2.0, ls=(0, (3, 2)), zorder=1)
    ax.text(
        xref + 2.0, ROW_Y[-1], lab, ha="left", va="center", fontsize=S.TICK, color=S.MUTED, zorder=6
    )
for y, v in zip(ROW_Y, VLMS, strict=False):
    before, after = v[3]
    if before - after > 6:
        ax.add_patch(
            FancyArrowPatch(
                (before, y),
                (after, y),
                arrowstyle="-|>,head_length=9,head_width=5",
                mutation_scale=1,
                color=LINK,
                lw=3.0,
                shrinkA=MS / 2 + 1.5,
                shrinkB=MS / 2 + 1.0,
                zorder=2,
                joinstyle="miter",
            )
        )
    else:
        link(ax, after, before, y)
    dotp(ax, before, y, "white", S.VLM, z=4)
    dotp(ax, after, y, S.VLM, "white", z=5)
ax.set_xlabel("cells on the road (%)", labelpad=8)


# ---- panel titles and keys
def header(ax, title, items):
    x0 = ax.get_position().x0 * W
    fig.text(x0 / W, (H - 0.10) / H, title, ha="left", va="top", fontsize=S.FS, weight="bold")
    x = x0 + 0.10
    yk = H - 0.75
    for fc, ec, lab in items:
        fig.add_artist(
            mpl.lines.Line2D(
                [x / W], [yk / H], ls="none", marker="o", ms=MS, mfc=fc, mec=ec, mew=MEW
            )
        )
        t = fig.text((x + 0.17) / W, yk / H, lab, ha="left", va="center", fontsize=S.TICK)
        x += 0.17 + S.text_w(fig, t) + 0.34


header(
    axes[0],
    "Road removed",
    [(RAMP[0], "white", "3–8"), (RAMP[1], "white", "16"), (RAMP[2], "white", "24 km")],
)
header(axes[1], "No road visible", [(S.VLM, "white", "removed"), ("white", S.VLM, "road-free")])
header(axes[2], "Pointing, 24 km", [("white", S.VLM, "unedited"), (S.VLM, "white", "removed")])

S.check_bounds(fig)
fig.savefig(sys.argv[1])
print("wrote", sys.argv[1], f"panel width {pw:.2f} in")
for n, kept, aud, cells in VLMS:
    print(
        f"{n:15s} kept "
        + " ".join(f"{pct(k):5.1f}" for k in kept)
        + " | audit "
        + " ".join(f"{pct(a):5.1f}" for a in aud)
        + f" | cells {cells[0]}->{cells[1]}"
    )
