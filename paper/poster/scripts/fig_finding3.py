"""Poster figure, Finding 3: pointing separates models that accuracy does not.

Values from the paper's accuracy-and-localisation table (main_body.tex, Table "tab:main"):
(a) balanced accuracy with 95 % hierarchical-bootstrap intervals (main run);
(b) road apF1 on the 122 unedited follow-up road views at 8-24 km, with the cell offset each model
    fits on its 3 km answers (Qwen3-VL: shifted back by one cell), against always citing the four
    centre cells (0.34). Qwen3-VL-32B was not in the follow-up set, so it has no road apF1.

Usage: python fig_finding3.py OUT_PDF
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterstyle as S

# name, balanced accuracy, 95 % CI, road apF1 (None: not in the follow-up set), shifted by one cell
ROWS = [
    ("GPT-5.6-sol", 0.778, (0.709, 0.867), 0.51, False),
    ("Claude-Opus-5", 0.850, (0.797, 0.903), 0.51, False),
    ("Gemini-3.1-Pro", 0.830, (0.765, 0.910), 0.54, False),
    ("Qwen3.8-Max", 0.820, (0.764, 0.884), 0.48, False),
    ("Qwen3-VL-235B", 0.703, (0.565, 0.823), 0.36, True),
    ("Qwen3-VL-32B", 0.852, (0.788, 0.922), None, False),
    ("Qwen3-VL-8B", 0.849, (0.784, 0.920), 0.31, True),
]
CENTRE4 = 0.34
ROW_Y = [0, 1, 2, 3, 4.45, 5.45, 6.45]
YMIN, YMAX = -0.6, 7.05
MS, MEW = 15, 2.6

S.apply()
W = S.COLW
lab_w, pgap, rmargin = 2.95, 0.72, 0.30
pa = 5.0
pb = W - lab_w - pgap - rmargin - pa
bot, top = 1.05, 0.62
ph = 3.0
H = bot + ph + top
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([lab_w / W, bot / H, pa / W, ph / H])
bx = fig.add_axes([(lab_w + pa + pgap) / W, bot / H, pb / W, ph / H])

for a in (ax, bx):
    a.set_ylim(YMAX, YMIN)
    a.set_yticks([])
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    for y in ROW_Y:
        a.axhline(y, color=S.GRID, lw=1.1, zorder=0.4)
    a.axhline(3.72, color=S.RULE, lw=1.4, zorder=0.6)
    a.grid(axis="x", color=S.GRID, lw=1.4, zorder=0)
    a.set_axisbelow(True)

for y, (n, *_) in zip(ROW_Y, ROWS, strict=False):
    fig.text(
        (lab_w - 0.16) / W,
        (bot + ph * (YMAX - y) / (YMAX - YMIN)) / H,
        n,
        ha="right",
        va="center",
        fontsize=S.TICK,
    )

# ---- (a) balanced accuracy, 95 % intervals
for y, (_name, acc, (lo, hi), *_) in zip(ROW_Y, ROWS, strict=False):
    ax.plot([lo, hi], [y, y], color=S.VLM_LIGHT, lw=5.0, solid_capstyle="round", zorder=2)
    ax.plot([acc], [y], ls="none", marker="o", ms=MS, mfc=S.VLM, mec="white", mew=MEW, zorder=4)
ax.set_xlim(0.5, 1.0)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xticklabels(["0.5", "", "0.7", "", "0.9", ""])
ax.set_xlabel("balanced accuracy [95% CI]", labelpad=8)

# ---- (b) road apF1 against the centre-cell baseline
bx.axvline(CENTRE4, color="#7A7A7A", lw=2.0, ls=(0, (3, 2)), zorder=1)
bx.text(
    CENTRE4 + 0.015,
    ROW_Y[5],
    "centre 4 cells",
    ha="left",
    va="center",
    fontsize=S.TICK,
    color=S.MUTED,
)
for y, (_name, _acc, _ci, ap, shifted) in zip(ROW_Y, ROWS, strict=False):
    if ap is None:
        bx.text(0.0, y, "no follow-up", ha="left", va="center", fontsize=S.TICK, color=S.MUTED)
        continue
    bx.plot([0, ap], [y, y], color=S.VLM_LIGHT, lw=3.0, zorder=2, solid_capstyle="butt")
    bx.plot([ap], [y], ls="none", marker="o", ms=MS, mfc=S.VLM, mec="white", mew=MEW, zorder=4)
    bx.text(
        ap + 0.022,
        y,
        f"{ap:.2f}" + ("†" if shifted else ""),
        ha="left",
        va="center",
        fontsize=S.TICK,
        bbox=dict(fc="white", ec="none", pad=1.0),
        zorder=5,
    )
bx.set_xlim(0, 0.62)
bx.set_xticks([0, 0.2, 0.4, 0.6])
bx.set_xticklabels(["0", "0.2", "0.4", "0.6"])
bx.set_xlabel("road apF1", labelpad=8)


def panel_title(a, text):
    fig.text(
        a.get_position().x0, (H - 0.08) / H, text, fontsize=S.FS, weight="bold", ha="left", va="top"
    )


panel_title(ax, "Accuracy")
panel_title(bx, "Pointing at the road")

S.check_bounds(fig)
fig.savefig(sys.argv[1])
print("wrote", sys.argv[1], f"panel widths {pa:.2f} / {pb:.2f} in")
