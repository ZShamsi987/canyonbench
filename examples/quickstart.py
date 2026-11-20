"""Render, edit, query, and score one synthetic site in under a minute, offline.

This walks the whole CanyonBench-Trace pipeline on a site generated here, so it needs no
downloads, API keys, or GPU:

1. write an 18 km x 18 km georeferenced scene (desert texture, a 40 m road, a lake, a field)
   with independent primary and secondary masks, as the acquisition step would;
2. render it through the virtual camera at 3, 8, 16 and 24 km in nadir and oblique geometry,
   with the gates, derived geometry, and the full set of interventions;
3. query a stub model that always answers "yes" and cites the centre cells, through the
   same structured-output runner the real models use;
4. score it, and save a contact sheet of the altitude ladder and the road-removal edit.

The road's apparent width falls from about 5 px at 3 km to about 0.6 px at 24 km, which is
the sub-pixel regime the paper studies. Usage:

    python examples/quickstart.py --out quickstart-output
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import from_origin
from rasterio.warp import transform as transform_coordinates
from scipy.ndimage import gaussian_filter

from canyonbench.eval.adapters import FixtureAdapter
from canyonbench.io import sha256_file
from canyonbench.schemas import AdapterConfig, BudgetConfig, ModelConfig
from canyonbench.trace.config import load_prompts
from canyonbench.trace.metrics import score_trace
from canyonbench.trace.render import build_dataset
from canyonbench.trace.runner import run_trace
from canyonbench.trace.schemas import (
    DatasetConfig,
    InterventionConfig,
    ProjectConfig,
    SiteSpec,
    TraceProtocolConfig,
    TraceRunConfig,
)

REPO = Path(__file__).resolve().parents[1]
SOURCE_GSD_M = 8.0  # source resolution: every view is a downsample, as in the benchmark
SOURCE_PX = 2250  # 18 km on a side, enough for the 17.5 km footprint at 24 km
VIEW_PX = 256  # rendered view size (the benchmark uses 1024)
ROAD_WIDTH_M = 40.0
FOV_DEG = 40.0
CRS = "EPSG:32612"  # UTM zone 12N, where most benchmark sites lie


def write_raster(path: Path, array: np.ndarray, transform: object) -> None:
    """Write a 2-D mask or a band-first RGB array as a GeoTIFF."""
    if array.ndim == 2:
        array = array[None, ...]
    profile = {
        "driver": "GTiff",
        "height": array.shape[1],
        "width": array.shape[2],
        "count": array.shape[0],
        "dtype": str(array.dtype),
        "crs": CRS,
        "transform": transform,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array)


def synthetic_scene(rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """A desert-coloured scene with one road, one lake and one field, plus their masks."""
    size = SOURCE_PX
    noise = sum(gaussian_filter(rng.normal(size=(size, size)), s) * (s**0.6) for s in (5, 20, 80))
    noise = (noise - noise.mean()) / noise.std()
    base = np.array([176, 128, 92], float)[:, None, None] + 12 * noise[None]
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    centre = size / 2
    # A gently curving north-south road through the scene centre.
    road_x = centre + 150 * np.sin((yy - centre) / 650)
    road = (np.abs(xx - road_x) * SOURCE_GSD_M <= ROAD_WIDTH_M / 2).astype(np.uint8)
    lake = ((xx - centre + 575) / 175) ** 2 + ((yy - centre - 375) / 112) ** 2
    water = (lake <= 1).astype(np.uint8)
    field = ((np.abs(xx - centre - 550) < 137) & (np.abs(yy - centre + 450) < 100)).astype(np.uint8)
    colours = {"road": (96, 92, 90), "water": (38, 70, 96), "field": (120, 136, 70)}
    image = base.copy()
    for name, mask in (("field", field), ("water", water), ("road", road)):
        # Area-weighted edges so the road is an anti-aliased line, as in real imagery.
        soft = gaussian_filter(mask.astype(float), 0.5)
        for band, value in enumerate(colours[name]):
            image[band] = image[band] * (1 - soft) + value * soft
    return np.clip(image, 0, 255).astype(np.uint8), {"road": road, "water": water, "field": field}


def source_record(identifier: str, sha256: str) -> dict[str, object]:
    """A provenance record of the form the acquisition step writes for every layer."""
    return {
        "source_id": identifier,
        "provider": "synthetic",
        "product": f"quickstart-{identifier}",
        "version": "1",
        "acquisition_date": "2025-06-01",
        "access_date": "2025-06-01",
        "native_resolution_m": SOURCE_GSD_M,
        "url": "https://example.invalid/quickstart",
        "sha256": sha256,
        "license": "CC0-1.0",
        "terms_url": "https://example.invalid/terms",
        "attribution": "Synthetic quickstart scene",
        "redistribution": "allowed",
        "tile_ids": ["quickstart"],
        "feature_ids": [identifier],
    }


def make_site(root: Path) -> tuple[SiteSpec, ProjectConfig]:
    """Write the scene, its masks and its source manifest, and describe the site."""
    root.mkdir(parents=True, exist_ok=True)
    image, masks = synthetic_scene(np.random.default_rng(7))
    transform = from_origin(400000, 4500000, SOURCE_GSD_M, SOURCE_GSD_M)
    imagery = root / "imagery.tif"
    write_raster(imagery, image, transform)
    primary, secondary = {}, {}
    for name, mask in masks.items():
        primary[name] = root / f"{name}_primary.tif"
        secondary[name] = root / f"{name}_secondary.tif"
        write_raster(primary[name], mask, transform)
        write_raster(secondary[name], mask, transform)  # two sources that agree exactly
    centre = 400000 + SOURCE_PX * SOURCE_GSD_M / 2, 4500000 - SOURCE_PX * SOURCE_GSD_M / 2
    longitude, latitude = transform_coordinates(CRS, "EPSG:4326", [centre[0]], [centre[1]])
    manifest = root / "source_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "4.0.0",
                "site_id": "site_0001",
                "imagery": source_record("imagery", sha256_file(imagery)),
                "feature_sources": {
                    name: [
                        source_record(f"{name}-primary", sha256_file(primary[name])),
                        source_record(f"{name}-secondary", sha256_file(secondary[name])),
                    ]
                    for name in masks
                },
            }
        ),
        encoding="utf-8",
    )
    site = SiteSpec(
        site_id="site_0001",
        group="flight_corridor",
        target_class="road",
        case_type="positive",
        longitude=longitude[0],
        latitude=latitude[0],
        imagery_path=imagery,
        primary_mask_paths=primary,
        secondary_mask_paths=secondary,
        source_manifest_path=manifest,
        source_tile_ids=["quickstart"],
        feature_ids=["road-a"],
        imagery_date="2025-06-01",
        label_date="2025-06-01",
        native_resolution_m=SOURCE_GSD_M,
        split="development",
    )
    protocol = TraceProtocolConfig(
        screening_views=8, causal_core_views=1, prompt_cave_views=1, robustness_views=1
    )
    project = ProjectConfig(
        dataset=DatasetConfig(
            source_root=root,
            output_root=root / "generated",
            site_manifest=root / "sites.yaml",
            width_px=VIEW_PX,
            height_px=VIEW_PX,
            degraded_view_count=0,
        ),
        interventions=InterventionConfig(random_candidates=32, maximum_match_smd=5, feather_px=2),
        protocol=protocol,
    )
    return site, project


def contact_sheet(dataset: Path, out: Path) -> None:
    """The four nadir views with their road masks, then the 3 km view with its road removed."""
    tiles = []
    for altitude in (3, 8, 16, 24):
        view = dataset / "site_0001" / f"view_a{altitude}km_nadir"
        rgb = Image.open(view / "rgb.png").convert("RGB")
        mask = Image.open(view / "road_mask.png").convert("L")
        overlay = rgb.copy()
        overlay.paste((240, 228, 66), mask=mask)
        tiles.append((f"{altitude} km", Image.blend(rgb, overlay, 0.55)))
    # The pre-registered "oracle deletion": inpaint 100% of the mapped road.
    interventions = dataset / "site_0001" / "view_a3km_nadir" / "interventions"
    removal = interventions / "oracle_deletion__inpaint__100.png"
    tiles.append(("3 km, pre-registered deletion", Image.open(removal).convert("RGB")))
    pad, label = 12, 22
    width = len(tiles) * (VIEW_PX + pad) + pad
    sheet = Image.new("RGB", (width, VIEW_PX + label + 2 * pad), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, (name, tile) in enumerate(tiles):
        x = pad + i * (VIEW_PX + pad)
        draw.text((x, pad), name, fill=(30, 30, 30), font=font)
        sheet.paste(tile.resize((VIEW_PX, VIEW_PX)), (x, pad + label))
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("quickstart-output"))
    args = parser.parse_args()

    site, project = make_site(args.out)
    dataset = build_dataset(project, [site], enforce_quota=False)
    index = json.loads((dataset / "index.json").read_text())
    print(f"Rendered {len(index)} views into {dataset}\n")
    print(f"{'view':<20}{'GSD (m/px)':>11}{'road width (px)':>17}")

    def view_order(row: dict[str, str]) -> tuple[bool, int, str]:
        view_id = row["view_id"]
        return view_id.endswith("oblique"), len(view_id), view_id

    for row in sorted(index, key=view_order):
        camera = json.loads((dataset / "site_0001" / row["view_id"] / "camera.json").read_text())
        gsd = camera["gsd_m_per_px"]
        print(f"{row['view_id']:<20}{gsd:>11.1f}{ROAD_WIDTH_M / gsd:>17.2f}")

    # A stub model that always says "yes" and cites the centre cells, as many VLMs do.
    prompts = REPO / "configs" / "trace_prompts.yaml"
    centre_cells = ["2,2", "2,3", "3,2", "3,3"]
    reply = json.dumps(
        {
            "answer": "yes",
            "confidence": 90,
            "evidence_cells": centre_cells,
            "cell_ranking": centre_cells,
        }
    )
    responses = {
        prompt.user.format(target_class=target, grid_size=6, cell_budget=6): reply
        for prompt in load_prompts(prompts)
        for target in ("road", "water", "field")
    }
    run = TraceRunConfig(
        dataset_dir=dataset,
        output_dir=args.out / "run",
        prompt_file=prompts,
        models=[ModelConfig(id="always-yes", adapter=AdapterConfig(kind="fixture"), metered=False)],
        budget=BudgetConfig(max_requests=500, max_cost_usd=0),
        protocol=project.protocol,
        tiers=["A"],
        enforce_model_roster=False,
    )
    predictions = run_trace(run, adapters={"always-yes": FixtureAdapter(responses)})
    metrics = score_trace(dataset, predictions, args.out / "metrics.json", bootstrap_iterations=0)
    scores = metrics["models"]["always-yes"]
    print(f"\nScored {metrics['query_count']} queries from a model that always answers yes:")
    print(f"  false-negative rate   {scores['performance']['false_negative_rate']:.2f}")
    print(f"  localisation (apF1)   {scores['localization']['area_penalized_f1']:.2f}")
    contact_sheet(dataset, args.out / "ladder.png")
    print(f"\nContact sheet: {args.out / 'ladder.png'}   Full metrics: {args.out / 'metrics.json'}")
    h_star = ROAD_WIDTH_M * VIEW_PX / (2 * math.tan(math.radians(FOV_DEG / 2))) / 1000
    limit = f"{h_star:.1f} km at {VIEW_PX} px"
    print(f"A {ROAD_WIDTH_M:.0f} m road drops below one pixel above {limit}.")


if __name__ == "__main__":
    main()
