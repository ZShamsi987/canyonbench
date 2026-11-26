"""Poster figure: removing the mapped road leaves the answer in place (24 km view of paper Fig. 1).

One view from the paper's Fig. 1 (site_0110, 24 km, road below one pixel), at poster size:
the model input with the crop marked, the unedited crop, and the crop after verified removal
of the mapped road. Under each crop: how many of the six VLMs answer "yes", over committed
answers. The matched-filter |z| (15.6 unedited, 0.5 removed, as printed in the paper's Fig. 1)
is given in the poster caption, not on the images.

The answers are read from the follow-up logs and checked against the counts printed in the
paper's Fig. 1.

Usage: python fig_removal.py DATA_ROOT OUT_PDF
  DATA_ROOT = a canyonbench-data checkout (follow-up figure inputs, masks and predictions)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterstyle as S

DATA, OUT = Path(sys.argv[1]), sys.argv[2]
SETS, MASKS = DATA / "followup" / "figure_inputs", DATA / "followup" / "masks"
S.apply()

SITE, VIEW, CROP = "site_0110", "view_a24km_nadir", 120  # crop size in px of the 1024 px render
PANELS = [("full", "model input, 24 km"), ("orig", "unedited"), ("rm3", "road removed")]
YES_PAPER = {"orig": (5, 5), "rm3": (4, 5)}  # paper Fig. 1, panel (b)

# ---- answers: same selection as the paper figure
rows = []
for p in sorted((DATA / "followup" / "predictions" / "core").glob("*.jsonl")):
    rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
answers = defaultdict(dict)
for r in rows:
    if r["set"] == "removal" and "region_id" not in r and r["prompt_id"] == "neutral_presence_v4":
        a = r["answer"] if (not r["format_failure"] and r["answer"] in ("yes", "no")) else None
        answers[(r["site_id"], r["view_id"], r["condition"])][r["model"]] = a

# ---- layout (inches): three equal tiles across the column, one label above and below each
W = S.COLW
gap = 0.30
tile = (W - 2 * gap) / 3
lab = 0.50
H = lab + tile + lab
fig = plt.figure(figsize=(W, H), dpi=300)

m = np.asarray(Image.open(MASKS / SITE / VIEW / "road_mask.png").convert("L")) > 127
ys, xs = np.where(m)
c = np.argmin((ys - 512) ** 2 + (xs - 512) ** 2)
a0 = int(np.clip(ys[c] - CROP // 2, 0, 1024 - CROP))
b0 = int(np.clip(xs[c] - CROP // 2, 0, 1024 - CROP))

for j, (cond, title) in enumerate(PANELS):
    x = j * (tile + gap)
    ax = fig.add_axes([x / W, lab / H, tile / W, tile / H])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)
        sp.set_color(S.RULE)
    fig.text((x + tile / 2) / W, (lab + tile + 0.10) / H, title, ha="center", va="bottom")
    img = Image.open(SETS / "removal" / SITE / VIEW / f"{'orig' if cond == 'full' else cond}.png")
    if cond == "full":
        ax.imshow(np.asarray(img.convert("RGB").resize((768, 768), Image.Resampling.LANCZOS)))
        sc = 768 / 1024
        box = (b0 * sc, a0 * sc)
        ax.add_patch(
            mpl.patches.Rectangle(box, CROP * sc, CROP * sc, fill=False, ec="white", lw=3.0)
        )
        continue
    ax.imshow(
        np.asarray(img.convert("RGB"))[a0 : a0 + CROP, b0 : b0 + CROP], interpolation="nearest"
    )
    ans = answers[(SITE, VIEW, cond)]
    assert len(ans) == 6, ans
    nyes = sum(a == "yes" for a in ans.values())
    ncom = sum(a is not None for a in ans.values())
    assert (nyes, ncom) == YES_PAPER[cond], (cond, nyes, ncom)
    fig.text(
        (x + tile / 2) / W, (lab - 0.10) / H, f"{nyes} of {ncom} say yes", ha="center", va="top"
    )
    print(SITE, VIEW, cond, f"yes {nyes}/{ncom}")

S.check_bounds(fig)
fig.savefig(OUT)
print("wrote", OUT)
