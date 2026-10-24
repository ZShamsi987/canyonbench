"""In-domain U-Net road reference, retrained with the paper's recipe and scored on the follow-up
sets (App. The In-Domain Road Detector; App. Follow-Up Experiments in Detail, "U-Net retrain").

The recipe is the paper's: road sites split in half by a seed-2026 shuffle; a three-level U-Net
(16-128 channels) trained on 256 px crops of resolved road views (apparent width >= 2 px) and
negative views of the training half; binary cross-entropy with positive weight 25; 30 epochs of
90 steps at batch 16; view score = mean of the top 1000 pixel probabilities under 512 px tiled
inference; decision threshold chosen on the training half. The original detector was trained
on a CPU without a torch seed, so this run (GPU, seeded) is a retrain, not a bit-identical
copy; its band rates on the original views are reported alongside the follow-up sets so the two
can be compared. Scores cover held-out sites only: the original bands, the coarsening set (road
sites), and every removal condition.

Reads DATASET_DIR (the rendered benchmark) and SETS_DIR (``build_sets.py`` output: images,
manifests and ``analytic_width.json``); writes OUT.json (published as
followup/reference/unet.json). Requires torch.

Usage:
    python -m experiments.followup.unet_reference DATASET_DIR SETS_DIR OUT.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CROP = 256


def band(r: dict) -> str:
    if not r["present"]:
        return "negative"
    w = r["analytic_width_px"] or 99
    return "subpixel" if w < 1 else ("marginal" if w < 2 else "resolved")


def load_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def build_unet(torch: Any) -> Any:
    """Three-level U-Net, 16-128 channels, one output logit per pixel."""

    nn, functional = torch.nn, torch.nn.functional

    def blk(i: int, o: int) -> Any:
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU()
        )

    class UNet(nn.Module):
        def __init__(s) -> None:
            super().__init__()
            s.e1, s.e2, s.e3, s.b = blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 128)
            s.u3, s.d3 = nn.ConvTranspose2d(128, 64, 2, 2), blk(128, 64)
            s.u2, s.d2 = nn.ConvTranspose2d(64, 32, 2, 2), blk(64, 32)
            s.u1, s.d1 = nn.ConvTranspose2d(32, 16, 2, 2), blk(32, 16)
            s.out = nn.Conv2d(16, 1, 1)

        def forward(s, x: Any) -> Any:
            e1 = s.e1(x)
            e2 = s.e2(functional.max_pool2d(e1, 2))
            e3 = s.e3(functional.max_pool2d(e2, 2))
            b = s.b(functional.max_pool2d(e3, 2))
            d3 = s.d3(torch.cat([s.u3(b), e3], 1))
            d2 = s.d2(torch.cat([s.u2(d3), e2], 1))
            d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
            return s.out(d1)

    return UNet()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="rendered benchmark dataset")
    parser.add_argument("sets", type=Path, help="output directory of build_sets.py")
    parser.add_argument("out", type=Path, help="output JSON")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=90, help="steps per epoch")
    args = parser.parse_args()
    d, s_dir = args.dataset, args.sets

    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    torch.set_num_threads(8)
    rng = random.Random(2026)
    nrng = np.random.default_rng(2026)

    aw = [
        r
        for r in json.loads((s_dir / "analytic_width.json").read_text())
        if r["target_class"] == "road"
    ]
    sites = sorted({r["site_id"] for r in aw})
    rng.shuffle(sites)
    train_sites = set(sites[: len(sites) // 2])
    eval_sites = set(sites[len(sites) // 2 :])

    band_of = {(r["site_id"], r["view_id"]): band(r) for r in aw}
    train_pos = [r for r in aw if r["site_id"] in train_sites and band(r) == "resolved"]
    train_neg = [r for r in aw if r["site_id"] in train_sites and band(r) == "negative"]
    ev = {
        b: [r for r in aw if r["site_id"] in eval_sites and band(r) == b]
        for b in ("resolved", "marginal", "subpixel", "negative")
    }
    print(
        "train pos",
        len(train_pos),
        "neg",
        len(train_neg),
        "| eval",
        {k: len(v) for k, v in ev.items()},
        flush=True,
    )

    def load(r: dict) -> tuple[np.ndarray, np.ndarray]:
        v = r["view_id"]
        g = load_rgb(d / r["site_id"] / v / "rgb.png")
        mask_file = d / r["site_id"] / v.replace("_degraded", "") / "road_mask.png"
        m = np.asarray(Image.open(mask_file).convert("L")) > 127
        return g, m

    net = build_unet(torch).to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-4)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(25.0, device=dev))
    cache: dict = {}

    def get(r: dict) -> tuple[np.ndarray, np.ndarray]:
        k = (r["site_id"], r["view_id"])
        if k not in cache:
            cache[k] = load(r)
        return cache[k]

    def crop(r: dict, want_road: bool) -> tuple[np.ndarray, np.ndarray]:
        g, m = get(r)
        h, w, _ = g.shape
        if want_road and m.any():
            ys, xs = np.where(m)
            i = nrng.integers(len(ys))
            cy = int(np.clip(ys[i] + nrng.integers(-60, 60), CROP // 2, h - CROP // 2))
            cx = int(np.clip(xs[i] + nrng.integers(-60, 60), CROP // 2, w - CROP // 2))
        else:
            cy = int(nrng.integers(CROP // 2, h - CROP // 2))
            cx = int(nrng.integers(CROP // 2, w - CROP // 2))
        y0, x0 = cy - CROP // 2, cx - CROP // 2
        return g[y0 : y0 + CROP, x0 : x0 + CROP].transpose(2, 0, 1), m[
            y0 : y0 + CROP, x0 : x0 + CROP
        ]

    for ep in range(args.epochs):
        tot = 0.0
        for _ in range(args.steps):
            xs_, ys_ = [], []
            for _ in range(16):
                if rng.random() < 0.6:
                    x, y = crop(rng.choice(train_pos), rng.random() < 0.7)
                else:
                    x, y = crop(rng.choice(train_neg), False)
                xs_.append(x)
                ys_.append(y)
            xb = torch.tensor(np.stack(xs_), device=dev)
            yb = torch.tensor(np.stack(ys_), dtype=torch.float32, device=dev)
            opt.zero_grad()
            loss = lossf(net(xb)[:, 0], yb)
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"epoch {ep} loss {tot / args.steps:.4f}", flush=True)
    cache.clear()
    net.eval()

    def score_img(g: np.ndarray) -> float:
        h, w, _ = g.shape
        probs = []
        with torch.no_grad():
            for y0 in range(0, h - 511, 384):
                for x0 in range(0, w - 511, 384):
                    t = torch.tensor(g[y0 : y0 + 512, x0 : x0 + 512].transpose(2, 0, 1), device=dev)
                    probs.append(torch.sigmoid(net(t[None]))[0, 0].cpu().numpy().ravel())
        p = np.concatenate(probs)
        return float(np.sort(p)[-1000:].mean())

    def score(r: dict) -> float:
        return score_img(load(r)[0])

    tr = [(score(r), 1) for r in train_pos] + [(score(r), 0) for r in train_neg]
    best = (0.0, 0.5)
    for tau in np.linspace(0.02, 0.98, 49):
        n_pos = max(1, sum(1 for _, label in tr if label == 1))
        n_neg = max(1, sum(1 for _, label in tr if label == 0))
        tp = sum(1 for s, label in tr if label == 1 and s >= tau) / n_pos
        tn = sum(1 for s, label in tr if label == 0 and s < tau) / n_neg
        if (tp + tn) / 2 > best[0]:
            best = ((tp + tn) / 2, float(tau))
    tau = best[1]
    print(f"train-half balanced acc {best[0]:.3f} at tau={tau:.3f}", flush=True)
    res: dict = {
        "tau": tau,
        "train_ba": best[0],
        "train": {"pos": len(train_pos), "neg": len(train_neg)},
        "eval_sites": sorted(eval_sites),
    }

    # (a) Original bands, held-out sites.
    for b, rows in ev.items():
        ss = [score(r) for r in rows]
        yes = sum(s >= tau for s in ss)
        res[f"orig_{b}"] = {"n": len(rows), "yes": int(yes)}
        print(f"original {b}: {yes}/{len(rows)}", flush=True)
    tp = res["orig_resolved"]["yes"] / max(1, res["orig_resolved"]["n"])
    tn = 1 - res["orig_negative"]["yes"] / max(1, res["orig_negative"]["n"])
    res["orig_balanced_acc"] = (tp + tn) / 2
    print(f"original balanced acc {res['orig_balanced_acc']:.3f}", flush=True)

    # (b) Fixed-footprint coarsening, held-out road sites.
    sweep = [
        r
        for r in json.loads((s_dir / "sweep_manifest.json").read_text())
        if r["target_class"] == "road" and r["site_id"] in eval_sites
    ]
    res["sweep"] = []
    for r in sweep:
        s = score_img(load_rgb(s_dir / r["image"]))
        res["sweep"].append(
            {
                "site_id": r["site_id"],
                "k": r["k"],
                "present": r["present"],
                "score": s,
                "yes": bool(s >= tau),
            }
        )
    print("sweep scored", len(res["sweep"]), flush=True)

    # (c) Removal conditions, held-out sites.
    rem = [
        r
        for r in json.loads((s_dir / "removal_manifest.json").read_text())
        if r["site_id"] in eval_sites
    ]
    res["removal"] = []
    for r in rem:
        s = score_img(load_rgb(s_dir / r["image"]))
        res["removal"].append(
            {
                "site_id": r["site_id"],
                "view_id": r["view_id"],
                "condition": r["condition"],
                "band": band_of.get((r["site_id"], r["view_id"])),
                "score": s,
                "yes": bool(s >= tau),
            }
        )
    print("removal scored", len(res["removal"]), flush=True)
    args.out.write_text(json.dumps(res))
    print("UNET OK", args.out)


if __name__ == "__main__":
    main()
