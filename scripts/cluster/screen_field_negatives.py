#!/usr/bin/env python3
"""Pre-screen field-negative seeds against their exact CDL and NLCD support.

This is the authoritative field-negative screen. For each field-negative
candidate it fetches the CDL and Annual NLCD windows that acquisition will use,
and accepts the seed only when neither shows cultivation (CDL cultivated codes,
or NLCD class 82) inside the buffered maximum camera footprint. Accepted seeds
are written to a candidate manifest for acquisition. Run it over the shortlist
from ``prefilter_field_negatives.py`` in slices of a few candidates, as
``recover_field_negatives.sh`` does.

    python scripts/cluster/screen_field_negatives.py configs/trace_sources.yaml \\
        "$CANYONBENCH_DATA/manifests/field_negative_shortlist.yaml" \\
        "$CANYONBENCH_DATA/manifests/field_negative_vetted-slice-0.yaml" \\
        "$CANYONBENCH_DATA/reports/field-negative-screen-slice-0.json" \\
        --cache-dir "$CANYONBENCH_DATA/cache/field-negative-screen" \\
        --source-root "$CANYONBENCH_DATA/sources" --start 0 --limit 8
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import rasterio  # type: ignore[import-untyped]
from rasterio.warp import transform_bounds  # type: ignore[import-untyped]
from rasterio.windows import Window, from_bounds  # type: ignore[import-untyped]

from canyonbench.io import write_json
from canyonbench.trace.acquisition import (
    CULTIVATED_CDL_CODES,
    _fetch_cdl,
    _fetch_nlcd,
    _Grid,
    _http_client,
    _naip_items,
    write_candidate_manifest,
)
from canyonbench.trace.config import load_candidate_seeds, load_source_acquisition_config
from canyonbench.trace.schemas import CandidateSeed


def _contains(
    path: str | Path,
    values: set[int],
    *,
    bounds_wgs84: tuple[float, float, float, float] | None = None,
) -> bool:
    """Check a small geographic window without reading a national CDL archive."""

    with rasterio.open(path) as dataset:
        window: Window | None = None
        if bounds_wgs84 is not None:
            if dataset.crs is None:
                raise RuntimeError(f"Raster has no CRS: {path}")
            bounds = transform_bounds("EPSG:4326", dataset.crs, *bounds_wgs84, densify_pts=21)
            window = from_bounds(*bounds, transform=dataset.transform)
            window = (
                window.round_offsets()
                .round_lengths()
                .intersection(Window(0, 0, dataset.width, dataset.height))
            )
        return bool(np.isin(dataset.read(1, window=window), list(values)).any())


def _screen(
    seed: CandidateSeed,
    *,
    cache_dir: Path,
    config: object,
) -> tuple[bool, int]:
    """Return whether both field authorities are clear over the screened footprint.

    Two extents are deliberately different here. Rasters are fetched over the
    full source package so the cached CDL and Annual NLCD windows are byte-identical
    to the ones acquisition will reuse, and so NAIP year selection matches the year
    acquisition will require. The cultivated-absence test, however, is applied only
    over the buffered maximum registered camera footprint, because that is the exact
    support on which G2 decides a negative site: ``evaluate_site`` zeroes every mask
    outside ``_maximum_camera_footprint`` before ``negative_clear`` is computed.
    Screening the wider 25 km package instead rejected candidates on cultivated
    pixels the camera can never see (628 km2 of evidence for a 408 km2 decision)
    and made this pre-screen stricter than the gate it exists to predict.
    """

    # Type annotations on the generated Pydantic schema deliberately remain
    # local to the acquisition library. The script only needs these frozen
    # configuration attributes.
    grid = _Grid(
        seed.longitude,
        seed.latitude,
        config.working_resolution_m,  # type: ignore[attr-defined]
        config.source_half_extent_m + 30,  # type: ignore[attr-defined]
    )
    # The 30 m margin is the registered G2 negative safety buffer, which the gate
    # applies by dilating both masks before testing them.
    screen_grid = _Grid(
        seed.longitude,
        seed.latitude,
        config.working_resolution_m,  # type: ignore[attr-defined]
        config.negative_screen_half_extent_m + 30,  # type: ignore[attr-defined]
    )
    directory = cache_dir / seed.candidate_id
    directory.mkdir(parents=True, exist_ok=True)
    with _http_client() as client:
        year, _ = _naip_items(client, grid, config.preferred_naip_years)  # type: ignore[attr-defined]
        cdl = _fetch_cdl(
            client,
            grid.wgs84_bounds,
            year,
            directory / f"cdl_{year}.tif",
            use_cached_archive=bool(os.environ.get("CANYONBENCH_CDL_CACHE_DIR")),
        )
        nlcd = _fetch_nlcd(
            client,
            "Land-Cover-Native",
            grid.wgs84_bounds,
            year,
            directory / f"annual_nlcd_landcover_{year}.tif",
        )
    clear = not _contains(
        cdl,
        set(CULTIVATED_CDL_CODES),
        bounds_wgs84=screen_grid.wgs84_bounds,
    ) and not _contains(nlcd, {82}, bounds_wgs84=screen_grid.wgs84_bounds)
    return clear, year


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="Source acquisition config.")
    parser.add_argument("candidates", type=Path, help="Candidate manifest to screen.")
    parser.add_argument("output", type=Path, help="Manifest of accepted seeds to write.")
    parser.add_argument("report", type=Path, help="JSON progress report to write.")
    parser.add_argument(
        "--cache-dir", type=Path, required=True, help="Per-candidate CDL/NLCD window cache."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Acquired sources; candidates already COMPLETE there are skipped.",
    )
    parser.add_argument(
        "--group",
        choices=("flight_corridor", "regional_ood", "cross_biome"),
        help="Restrict to one geographic group.",
    )
    parser.add_argument("--start", type=int, default=0, help="First candidate index to screen.")
    parser.add_argument("--limit", type=int, default=None, help="Number of candidates to screen.")
    arguments = parser.parse_args()

    config = load_source_acquisition_config(arguments.config)
    candidates = [
        seed
        for seed in load_candidate_seeds(arguments.candidates)
        if seed.target_class == "field"
        and seed.case_type == "negative"
        and (arguments.group is None or seed.group == arguments.group)
        and not (
            arguments.source_root / seed.candidate_id.replace("candidate", "site") / "COMPLETE"
        ).is_file()
    ]
    if arguments.start < 0:
        parser.error("--start must be non-negative")
    candidates = candidates[arguments.start :]
    if arguments.limit is not None:
        candidates = candidates[: arguments.limit]

    accepted: list[CandidateSeed] = []
    rejected: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for index, seed in enumerate(candidates, start=1):
        try:
            clear, year = _screen(seed, cache_dir=arguments.cache_dir, config=config)
            if clear:
                accepted.append(seed.model_copy(update={"discovery_source": "cdl+annual-nlcd"}))
                print(
                    f"[{index}/{len(candidates)}] accepted {seed.candidate_id} ({year})",
                    flush=True,
                )
            else:
                rejected.append({"candidate_id": seed.candidate_id, "naip_year": year})
                print(
                    f"[{index}/{len(candidates)}] rejected {seed.candidate_id} ({year})",
                    flush=True,
                )
        except Exception as exc:
            failures.append(
                {
                    "candidate_id": seed.candidate_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(f"[{index}/{len(candidates)}] failed {seed.candidate_id}: {exc}", flush=True)
        write_candidate_manifest(arguments.output, accepted)
        write_json(
            arguments.report,
            {
                "requested": len(candidates),
                "processed": index,
                "accepted": len(accepted),
                "rejected": rejected,
                "failures": failures,
            },
        )

    print(f"Wrote {len(accepted)} field-negative seeds to {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
