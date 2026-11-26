"""Poster figure, "What the answers rest on": road-free images and the blur test.

Left: three of the audited road-free scenes (both blinded auditors: no road, track or path), as
the models received them, with the cells the four proprietary VLMs cite when they answer "yes"
(outline width = number of models citing the cell). Same images, selection order and drawing as
the paper's appendix figure; the poster shows the first, third and fourth of its tiles.
Right: the blur test, values printed in the paper (Sec. "What the Answers Rest On"): proprietary
"yes" on the 35 audited images with cited cells is 79 % unblurred, 49 % with the cited cells
blurred, and 88 % with as many uncited cells blurred.

Usage: python fig_restson.py DATA_ROOT OUT_PDF
  DATA_ROOT = a canyonbench-data checkout (audit images, key, answers, follow-up predictions).
  The audit helpers come from this repository's experiments/ package.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterstyle as S

DATA, OUT = Path(sys.argv[1]), sys.argv[2]
PICK = (0, 2, 3)  # tiles of the paper's figure shown here
BLUR = [("no blur", 79), ("cited\nblurred", 49), ("uncited\nblurred", 88)]

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the code repository root
from experiments.analysis.bands_indexing_context import (  # noqa: E402
    answers_on_audited,
    audit_clean_images,
    audit_image_path,
)
from experiments.common import PROPRIETARY, Layout, load_predictions, parse_cells  # noqa: E402

layout = Layout(DATA)
key, clean = audit_clean_images(layout)
ans = answers_on_audited(load_predictions(layout, "core"))
PROP, parse = PROPRIETARY, parse_cells

tiles = []
for i in clean:
    k = key[i]
    if k["group"] != "D_roadfree_3km":
        continue
    a = ans[(k["site_id"], "view_a3km_nadir", "k1")]
    cnt = np.zeros((6, 6))
    yes = 0
    for m in PROP:
        r = a.get(m)
        if r and not r["format_failure"] and r["answer"] == "yes":
            yes += 1
            for c in parse(r["evidence_cells"], False):
                ii, jj = map(int, c.split(","))
                cnt[ii, jj] += 1
    tiles.append((yes, k["site_id"], i, cnt))
tiles.sort(key=lambda t: (-t[0], t[1]))
paper_tiles = [t for t in tiles if t[0] > 0][:8] + [t for t in tiles if t[0] == 0][:2]
pick = [paper_tiles[p] for p in PICK]

S.apply()
W = S.COLW
side, gapx = 2.85, 0.16
bot_lab = 0.86  # room under the bars for their two-line labels
title_h = 0.55
H = side + title_h
fig = plt.figure(figsize=(W, H), dpi=300)
img_bot = 0.0
for n, (yes, site, iid, cnt) in enumerate(pick):
    ax = fig.add_axes([(n * (side + gapx)) / W, img_bot / H, side / W, side / H])
    im = Image.open(audit_image_path(layout, iid)).convert("RGB")
    im = np.asarray(im.resize((768, 768), Image.Resampling.LANCZOS))
    h, w = im.shape[:2]
    ax.imshow(im, interpolation="none")
    px_per_pt = w / (side * 72)
    for a_ in range(6):
        for b_ in range(6):
            if cnt[a_, b_] > 0:
                lw = 1.0 + 0.9 * cnt[a_, b_]  # 1.9-4.6 pt for 1-4 models
                ins = (lw / 2 + 0.6) * px_per_pt
                xy, cw = (b_ * w / 6 + ins, a_ * h / 6 + ins), w / 6 - 2 * ins
                ax.add_patch(
                    Rectangle(xy, cw, cw, fill=False, ec=(0, 0, 0, 0.4), lw=lw + 1.2, zorder=3)
                )
                ax.add_patch(Rectangle(xy, cw, cw, fill=False, ec=S.VLM, lw=lw, zorder=3.1))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)
        sp.set_color(S.RULE)
    fig.text(
        (n * (side + gapx) + side / 2) / W,
        (img_bot + side + 0.10) / H,
        f"{yes} of 4 say yes",
        ha="center",
        va="bottom",
        fontsize=S.TICK,
    )
    print("tile", PICK[n], site, iid, "yes", yes, "cells", int((cnt > 0).sum()))

# ---- blur test bars
bx0 = 3 * side + 2 * gapx + 0.55
bw = W - bx0 - 0.05
bx = fig.add_axes([bx0 / W, bot_lab / H, bw / W, (side - bot_lab) / H])
xs = np.arange(3)
cols = [S.VLM_LIGHT, S.VLM, S.VLM_LIGHT]
bx.bar(xs, [v for _, v in BLUR], width=0.66, color=cols, zorder=2)
for x, (_, v) in zip(xs, BLUR, strict=False):
    bx.text(
        x,
        v + 3,
        f"{v}%",
        ha="center",
        va="bottom",
        fontsize=S.TICK,
        weight="bold" if x == 1 else "normal",
    )
bx.set_ylim(0, 112)
bx.set_xlim(-0.5, 2.5)
bx.set_yticks([])
for sp in ("top", "right", "left"):
    bx.spines[sp].set_visible(False)
bx.set_xticks(xs)
bx.set_xticklabels([lab for lab, _ in BLUR], linespacing=1.05, fontsize=S.TICK)
bx.tick_params(axis="x", length=0, pad=8)
fig.text(
    bx0 / W,
    (img_bot + side + 0.10) / H,
    "Blur test",
    ha="left",
    va="bottom",
    fontsize=S.TICK,
    weight="bold",
)

S.check_bounds(fig)
fig.savefig(OUT)
print("wrote", OUT)
