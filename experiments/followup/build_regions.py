"""Road sites from new biomes, through the unchanged discovery, acquisition, gating, and
rendering code of the benchmark (App. New-Biome Sites; Table regions).

All sixteen sub-pixel road sites of the main set lie in drylands. This script adds road
positives in four humid or forested biomes:

  * iowa_agriculture    humid continental row-crop agriculture
  * louisiana_wetland   humid subtropical wetland and bottomland forest
  * pnw_forest          temperate Pacific Northwest conifer forest (western Oregon)
  * southeast_piedmont  humid subtropical Piedmont forest and pasture (Georgia)

Per region: TIGER road features -> road-positive candidate centres formed exactly as
``discover_candidates`` forms them (feature midpoints), spaced at least 22 km apart (the
registered independence separation); each candidate is acquired with ``acquire_candidate``
(NAIP on the 2 m grid, TIGER and OSM road masks, detector layers, DEM), gated with the
registered G1-G4 (``evaluate_site``), and rendered at the four registered altitudes in both
geometries with ``render_aligned_rasters``. True width is the paper's estimator on the full 2 m
source tile. Removal sets are then built with ``build_sets.job_removal``. The acquisition
fallbacks of ``acquisition_fallbacks.py`` are installed first.

Writes OUT_ROOT/dataset/<site>/<view>/..., OUT_ROOT/removal/..., and per region
OUT_ROOT/<region>_index.json, <region>_removal.json and <region>_acquisition.json (every
candidate tried, with gate outcomes or the error; the published copies omit the traceback
field). ``collect_regions.py`` merges them into the query manifest.

Usage:
    python -m experiments.followup.build_regions OUT_ROOT REGION_ID [--sites 4] [--max-tries 8]
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
import zlib
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image

from canyonbench.trace import acquisition as A
from canyonbench.trace.config import load_project_config, load_source_acquisition_config
from canyonbench.trace.geometry import render_aligned_rasters
from canyonbench.trace.render import _camera, evaluate_site, view_id
from canyonbench.trace.schemas import CandidateSeed
from experiments.common import REPO_ROOT
from experiments.followup.acquisition_fallbacks import install_all
from experiments.followup.build_sets import job_removal

REGIONS = {
    "iowa_agriculture": ((-94.60, 41.60, -93.40, 42.60), 9100),
    "louisiana_wetland": ((-92.00, 30.10, -90.90, 31.10), 9200),
    "pnw_forest": ((-123.70, 44.00, -122.60, 45.00), 9300),
    "southeast_piedmont": ((-84.40, 33.20, -83.20, 34.20), 9400),
}


def width_estimator_m(path: Path) -> float | None:
    """The paper's estimator: median(2 * EDT) over mask pixels times resolution."""

    with rasterio.open(path) as ds:
        res = abs(ds.transform.a)
        b = (ds.read(1) > 0).astype(np.uint8)
    if not b.any():
        return None
    d = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    return float(np.median(d[b > 0] * 2)) * res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="output root")
    ap.add_argument("region", choices=sorted(REGIONS))
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--max-tries", type=int, default=8)
    ap.add_argument(
        "--reverse", action="store_true", help="take candidates from the end (second worker)"
    )
    ap.add_argument(
        "--config-dir", type=Path, default=REPO_ROOT / "configs", help="registered configs"
    )
    a = ap.parse_args()
    install_all()
    cfg = load_source_acquisition_config(a.config_dir / "trace_sources.yaml")
    ds_cfg = load_project_config(a.config_dir / "trace.yaml").dataset
    bounds, id_base = REGIONS[a.region]
    out = a.out
    source_root = out / "sources"
    dataset = out / "dataset"
    cache = out / "cache"
    for d in (source_root, dataset, cache):
        d.mkdir(parents=True, exist_ok=True)
    log: dict = {"region": a.region, "bounds": bounds, "tries": [], "accepted": []}
    tag = f"{a.region}_rev" if a.reverse else a.region

    def save_log() -> None:
        (out / f"{tag}_acquisition.json").write_text(json.dumps(log, indent=1))

    client = A._http_client()
    t0 = time.time()
    centre_lon = (bounds[0] + bounds[2]) / 2
    zone = min(60, max(1, int((centre_lon + 180) // 6) + 1))
    crs = f"EPSG:{32600 + zone}"
    features = [
        f
        for layer in A.ROAD_LAYERS
        for f in A._cached_arcgis_features(
            client,
            A.TIGER_ROAD_SERVICE,
            layer,
            bounds,
            cache / f"{a.region}__tiger-roads-layer-{layer}.json",
        )
    ]
    positives, _ = A._vector_candidates(
        features, bounds, crs=crs, half_extent_m=cfg.negative_screen_half_extent_m, prefix="tiger"
    )
    pool = [(*c, a.region) for c in positives]
    generator = np.random.default_rng(cfg.seed + zlib.crc32(a.region.encode()) % 1000)
    chosen = A._spaced(pool, a.max_tries, minimum_m=22000, generator=generator)
    log["road_features"] = len(features)
    log["candidate_pool"] = len(pool)
    log["spaced_candidates"] = len(chosen)
    print(
        f"[{a.region}] {len(features)} TIGER road features, {len(pool)} candidates, "
        f"{len(chosen)} spaced >=22 km ({time.time() - t0:.0f}s)",
        flush=True,
    )
    save_log()

    index_rows: list[dict] = []
    removal_rows: list[dict] = []
    order = list(enumerate(chosen))
    if a.reverse:
        order = order[::-1]
    for i, (lon, lat, fids, source, region_id) in order:
        if len(log["accepted"]) >= a.sites:
            break
        if (
            (source_root / f"site_{id_base + i:04d}").exists()
            and not (source_root / f"site_{id_base + i:04d}" / "COMPLETE").exists()
            and a.reverse
        ):
            continue  # the forward worker is on it
        seed = CandidateSeed(
            candidate_id=f"candidate_{id_base + i:04d}",
            region_id=region_id,
            group="cross_biome",
            target_class="road",
            case_type="positive",
            longitude=lon,
            latitude=lat,
            discovery_source=source,
            discovery_feature_ids=fids,
        )
        entry = {"candidate": seed.candidate_id, "lon": lon, "lat": lat}
        ts = time.time()
        try:
            site = A.acquire_candidate(seed, cfg, source_root, client=client)
            entry["acquire_s"] = round(time.time() - ts, 1)
            gates = evaluate_site(site, ds_cfg)
            road_gate = next(g for g in gates if g.feature == "road")
            entry["road_gate"] = bool(road_gate.accepted)
            entry["reasons"] = [str(r) for r in road_gate.reasons]
            if not road_gate.accepted:
                log["tries"].append(entry)
                save_log()
                print(
                    f"[{a.region}] {seed.candidate_id} rejected by gates: {entry['reasons']}",
                    flush=True,
                )
                continue
            w_true = width_estimator_m(site.primary_mask_paths["road"])
            entry["true_width_m"] = w_true
            with rasterio.open(site.imagery_path) as img:
                entry["imagery_crs"] = str(img.crs)
            for altitude in ds_cfg.altitudes_agl_m:
                for geometry in ds_cfg.geometries:
                    vid = view_id(altitude, geometry)
                    cam = _camera(site, ds_cfg, altitude, geometry)
                    rgb, masks, _det, _depth, _ = render_aligned_rasters(
                        site.imagery_path,
                        {str(k): p for k, p in site.primary_mask_paths.items()},
                        cam,
                        dem_path=site.dem_path,
                        continuous_paths={str(k): p for k, p in site.detector_score_paths.items()},
                        inject_relief=ds_cfg.inject_relief_displacement,
                    )
                    vdir = dataset / site.site_id / vid
                    vdir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rgb).save(vdir / "rgb.png", optimize=True)
                    for feature, mask in masks.items():
                        Image.fromarray(mask * 255).save(vdir / f"{feature}_mask.png")
                    present = bool(masks["road"].any())
                    gsd = float(cam.gsd_m_per_px)
                    (vdir / "view_manifest.json").write_text(
                        json.dumps(
                            {
                                "site_id": site.site_id,
                                "view_id": vid,
                                "region_id": a.region,
                                "camera": {**cam.model_dump(mode="json"), "gsd_m_per_px": gsd},
                                "features": {"road": {"present": present}},
                            }
                        )
                    )
                    row = {
                        "site_id": site.site_id,
                        "view_id": vid,
                        "variant": "clean",
                        "group": "cross_biome",
                        "split": "test",
                        "region_id": a.region,
                        "target_class": "road",
                        "case_type": "positive",
                        "longitude": site.longitude,
                        "latitude": site.latitude,
                        "image_path": f"{site.site_id}/{vid}/rgb.png",
                        "manifest_path": f"{site.site_id}/{vid}/view_manifest.json",
                        "gsd_m_per_px": gsd,
                        "present": present,
                        "true_width_m": w_true,
                        "analytic_width_px": (w_true / gsd) if (w_true and present) else None,
                    }
                    index_rows.append(row)
                    if present:
                        for r in job_removal((dataset, out, row, w_true)):
                            r["region_id"] = a.region
                            removal_rows.append(r)
            entry["rendered"] = True
            log["accepted"].append(site.site_id)
            print(
                f"[{a.region}] {site.site_id} accepted, w_true={w_true:.2f} m, "
                f"acquire {entry['acquire_s']}s, total {time.time() - ts:.0f}s",
                flush=True,
            )
        except Exception as exc:  # every failure is logged; none is silently dropped
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            entry["trace"] = traceback.format_exc()[-1500:]
            print(f"[{a.region}] {seed.candidate_id} failed: {entry['error']}", flush=True)
        log["tries"].append(entry)
        (out / f"{tag}_index.json").write_text(json.dumps(index_rows))
        (out / f"{tag}_removal.json").write_text(json.dumps(removal_rows))
        save_log()
    client.close()
    print(
        f"[{a.region}] DONE accepted={len(log['accepted'])} in {time.time() - t0:.0f}s", flush=True
    )


if __name__ == "__main__":
    main()
