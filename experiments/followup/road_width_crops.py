"""NAIP crops with a perpendicular ruler for reading road widths by hand (App. Measured Road
Widths, App. Fig. widths).

For each site, a 0.6 m NAIP crop (the most recent Planetary Computer item covering the site
centre) is centred on the mapped road pixel nearest the 3 km nadir view centre, which is the
segment the matched filter scores. A ruler is drawn perpendicular to the mapped line (2 m ticks,
a long tick every 10 m) so the visible road surface can be read off by eye; the readings are
published as followup/reference/road_widths_measured.json and the NAIP item of each crop as
followup/reference/road_width_naip_items.json. Contact sheets hold eight sites each.

Needs the rendered 3 km nadir views (camera.json and road_mask.png) and network access to the
public Planetary Computer STAC API. Requires pyproj.

Writes OUT_PREFIX_tiles/<site>.png, OUT_PREFIX_<n>.png (contact sheets) and
OUT_PREFIX_items.json.

Usage:
    python -m experiments.followup.road_width_crops DATASET_DIR site_0026,site_0027,... OUT_PREFIX
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

RES, HALF, UP = 0.6, 36.0, 4  # crop resolution (m/px), half-size (m), display upsampling
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="rendered dataset with <site>/view_a3km_nadir/")
    parser.add_argument("sites", help="comma-separated site IDs")
    parser.add_argument("out", help="output prefix")
    args = parser.parse_args()
    from pyproj import Transformer

    dataset, sites, out = args.dataset, args.sites.split(","), args.out
    token = httpx.get(TOKEN_URL, timeout=60).json()["token"]
    tiles, meta = [], {}
    for s in sites:
        v = dataset / s / "view_a3km_nadir"
        cam = json.loads((v / "camera.json").read_text())
        crs, g = cam["source_crs"], cam["gsd_m_per_px"]
        cx, cy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
            cam["longitude"], cam["latitude"]
        )
        mask = np.asarray(Image.open(v / "road_mask.png").convert("L")) > 127
        h, w = mask.shape
        ys, xs = np.where(mask)
        k = np.argmin((ys - h // 2) ** 2 + (xs - w // 2) ** 2)
        nb = (np.abs(ys - ys[k]) < 12) & (np.abs(xs - xs[k]) < 12)
        offsets = np.c_[(xs[nb] - xs[k]) * g, -(ys[nb] - ys[k]) * g]
        _, evec = np.linalg.eigh(np.cov(offsets.T))
        dx, dy = evec[:, 1]
        nx, ny = -dy, dx
        px = cx + (xs[nb].mean() + 0.5 - w / 2) * g
        py = cy - (ys[nb].mean() + 0.5 - h / 2) * g
        feats = httpx.post(
            STAC,
            json={
                "collections": ["naip"],
                "intersects": {"type": "Point", "coordinates": [cam["longitude"], cam["latitude"]]},
                "limit": 50,
            },
            timeout=120,
        ).json()["features"]
        item = sorted(feats, key=lambda f: f["properties"].get("datetime") or "", reverse=True)[0]
        n = int(2 * HALF / RES)
        dst = np.zeros((3, n, n), np.float32)
        with rasterio.open(item["assets"]["image"]["href"] + "?" + token) as src:
            for b in range(3):
                reproject(
                    rasterio.band(src, b + 1),
                    dst[b],
                    dst_transform=from_origin(px - HALF, py + HALF, RES, RES),
                    dst_crs=crs,
                    resampling=Resampling.nearest,
                )
        tile = Image.fromarray(np.clip(dst.transpose(1, 2, 0), 0, 255).astype(np.uint8)).resize(
            (n * UP, n * UP), Image.NEAREST
        )
        dr = ImageDraw.Draw(tile)
        c = n * UP / 2
        m2p = UP / RES
        for t in np.arange(-20, 20.01, 2):
            x0, y0 = c + t * nx * m2p, c - t * ny * m2p
            tick = 9 if abs(t) % 10 < 1e-6 else 4
            dr.line(
                [x0 - tick * dx, y0 + tick * dy, x0 + tick * dx, y0 - tick * dy],
                fill=(255, 255, 0),
                width=2 if tick > 5 else 1,
            )
        dr.line(
            [c - 20 * nx * m2p, c + 20 * ny * m2p, c + 20 * nx * m2p, c - 20 * ny * m2p],
            fill=(255, 255, 0),
            width=1,
        )
        Path(f"{out}_tiles").mkdir(exist_ok=True)
        tile.save(f"{out}_tiles/{s}.png")
        tiles.append(tile)
        meta[s] = item["id"]
        print(s, item["id"], flush=True)
    tile_px = tiles[0].size[0]
    for part in range(0, len(tiles), 8):
        grp = tiles[part : part + 8]
        sheet = Image.new("RGB", (4 * tile_px, 2 * tile_px), "white")
        for i, t in enumerate(grp):
            sheet.paste(t, ((i % 4) * tile_px, (i // 4) * tile_px))
        sheet.save(f"{out}_{part // 8 + 1}.png")
    Path(f"{out}_items.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
