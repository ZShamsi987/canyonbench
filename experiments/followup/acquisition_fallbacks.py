"""Acquisition fallbacks used for the new-biome sites (App. New-Biome Sites, "Transport
changes, and what they do not change").

Three public services failed during acquisition; each is replaced by the same data through
another official channel. This module patches ``canyonbench.trace.acquisition`` in place; it
has no command line and is installed by ``build_regions.py``.

* NAIP: identical to ``acquisition._materialize_naip_cogs`` (same 2 m grid, profile, bilinear
  resampling, nodata handling, and 5% nodata validation) except that each Planetary Computer
  NAIP COG is read at its first internal overview (about 1.2 m, itself an average of the 0.6 m
  base) and the warp may use 8 threads and 1 GB. The registered path uses one thread and 64 MB
  because it ran on shared login nodes; on a dedicated machine that setting made one 25 km grid
  take over an hour. Resampling to the 2 m working grid is a downsample either way.
* Cropland Data Layer: the USDA CropScape service returned proxy errors for every request and
  the national archive URL returned 404, so CDL comes from the Planetary Computer copy
  (collection ``usda-cdl``, through 2021). CDL only feeds the field masks; no road result
  depends on it. The year used is recorded next to the raster.
* URL signing: signing every COG URL separately hit the Planetary Computer rate limit with four
  concurrent workers, so URLs are signed with one container-level token per account and
  container (valid about an hour).
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from canyonbench.exceptions import DataValidationError
from canyonbench.trace import acquisition as A


def materialize_naip_cogs_fast(
    items: Sequence[dict[str, Any]], grid: Any, destination: Path, *, client: Any
) -> None:
    """NAIP mosaic on the working grid, read at the first COG overview."""

    if A._raster_matches(destination, grid, count=3, maximum_nodata_fraction=0.05):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    profile = grid.profile(dtype="uint8", count=3, nodata=0)
    profile.update({"compress": "jpeg", "jpeg_quality": 90, "photometric": "YCBCR"})
    profile.pop("predictor", None)
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_CACHEMAX=1024,
        GDAL_HTTP_CONNECTTIMEOUT="20",
        GDAL_HTTP_TIMEOUT="120",
        GDAL_HTTP_MAX_RETRY="4",
        GDAL_HTTP_RETRY_DELAY="2",
    )
    with env, rasterio.open(temporary, "w", **profile) as output:
        first = True
        for item in sorted(items, key=lambda row: str(row["id"])):
            href = item.get("assets", {}).get("image", {}).get("href")
            if not isinstance(href, str):
                continue
            with rasterio.open(
                A._signed_planetary_computer_href(client, href), OVERVIEW_LEVEL=0
            ) as source:
                count = min(3, source.count)
                reproject(
                    source=rasterio.band(source, list(range(1, count + 1))),
                    destination=rasterio.band(output, list(range(1, count + 1))),
                    src_transform=source.transform,
                    src_crs=source.crs,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    src_nodata=0,
                    dst_nodata=0,
                    resampling=Resampling.bilinear,
                    init_dest_nodata=first,
                    num_threads=8,
                    warp_mem_limit=1024,
                )
            first = False
    with rasterio.open(temporary) as dataset:
        sample = dataset.read(
            1,
            out_shape=(min(512, dataset.height), min(512, dataset.width)),
            resampling=Resampling.nearest,
        )
        if float(np.mean(sample == 0)) > 0.05:
            raise DataValidationError(f"NAIP mosaic has excessive nodata: {temporary}")
    os.replace(temporary, destination)


def install_fast_naip() -> None:
    """Read NAIP COGs at their first overview with a multithreaded warp."""

    A._materialize_naip_cogs = materialize_naip_cogs_fast


# ----------------------------------------------------------------------- CDL fallback
CDL_LOG: dict[str, int] = {}


def fetch_cdl_pc(
    client: Any,
    bounds_wgs84: tuple[float, float, float, float],
    year: int,
    destination: Path,
    *,
    use_cached_archive: bool = True,
) -> Path:
    """Cropland Data Layer for the site bounds from the Planetary Computer ``usda-cdl`` items."""

    from rasterio.merge import merge
    from rasterio.warp import transform_bounds

    if destination.is_file():
        return destination
    response = client.post(
        A.NAIP_STAC_SEARCH,
        json={"collections": ["usda-cdl"], "bbox": list(bounds_wgs84), "limit": 100},
        timeout=60,
    )
    response.raise_for_status()
    items = [
        f
        for f in response.json().get("features", [])
        if f["properties"].get("usda_cdl:type") == "cropland"
    ]
    if not items:
        raise DataValidationError("no usda-cdl cropland items intersect the site")
    years = sorted({int(f["properties"]["start_datetime"][:4]) for f in items})
    chosen = max([y for y in years if y <= year] or years)
    hrefs = [
        A._signed_planetary_computer_href(client, f["assets"]["cropland"]["href"])
        for f in items
        if int(f["properties"]["start_datetime"][:4]) == chosen
    ]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4"):
        sources = [rasterio.open(h) for h in hrefs]
        try:
            crs = sources[0].crs
            bounds = transform_bounds("EPSG:4326", crs, *bounds_wgs84, densify_pts=21)
            data, transform = merge(sources, bounds=bounds, nodata=0)
            profile = sources[0].profile.copy()
        finally:
            for s in sources:
                s.close()
    profile.update(
        {
            "driver": "GTiff",
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": transform,
            "count": data.shape[0],
            "compress": "deflate",
            "nodata": 0,
        }
    )
    for key in ("blockxsize", "blockysize", "tiled"):
        profile.pop(key, None)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(destination, "w", **profile) as out:
        out.write(data)
    destination.with_suffix(".year").write_text(
        f"requested {year}, used {chosen} (Planetary Computer usda-cdl)\n"
    )
    CDL_LOG[str(destination)] = chosen
    return destination


def install_cdl() -> None:
    """Fetch the Cropland Data Layer from the Planetary Computer."""

    A._fetch_cdl = fetch_cdl_pc


# ----------------------------------------------------------- container-level signing
_TOKENS: dict[tuple[str, str], tuple[str, float]] = {}


def signed_href(client: Any, href: str) -> str:
    """``href`` signed with a cached container-level SAS token."""

    parsed = urlparse(href)
    account = parsed.netloc.split(".")[0]
    container = parsed.path.lstrip("/").split("/")[0]
    key = (account, container)
    token = _TOKENS.get(key)
    if token is None or token[1] < time.time() + 300:
        for attempt in range(10):
            r = client.get(
                f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}",
                timeout=30,
            )
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            token = (r.json()["token"], time.time() + 2700)
            _TOKENS[key] = token
            break
        else:
            raise DataValidationError(f"SAS token rate-limited for {account}/{container}")
    return f"{href}?{token[0]}"


def install_signing() -> None:
    """Sign Planetary Computer URLs with one container-level token."""

    A._signed_planetary_computer_href = signed_href


def install_all() -> None:
    """Install all three fallbacks."""

    install_fast_naip()
    install_cdl()
    install_signing()
