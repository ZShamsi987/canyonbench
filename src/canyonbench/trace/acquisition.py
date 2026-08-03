"""Discover candidate sites and materialize their aligned source layers.

Pipeline stage: sources. ``discover_candidates`` pre-screens public hydrography,
road, and land-cover services into a deterministic candidate pool, and
``acquire_candidate`` downloads NAIP imagery, two independent label sources per
feature class, an exclusion-only detector layer per class, and a 3DEP DEM onto
one local grid per site, with per-source provenance. The ``SiteSpec`` records it
writes are the candidates that ``selection`` passes through gates G1-G4.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import tempfile
import threading
import time
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import cv2
import httpx
import numpy as np
import rasterio  # type: ignore[import-untyped]
import yaml
from rasterio.enums import Resampling  # type: ignore[import-untyped]
from rasterio.features import rasterize  # type: ignore[import-untyped]
from rasterio.io import MemoryFile  # type: ignore[import-untyped]
from rasterio.transform import from_origin, xy  # type: ignore[import-untyped]
from rasterio.vrt import WarpedVRT  # type: ignore[import-untyped]
from rasterio.warp import (  # type: ignore[import-untyped]
    reproject,
    transform,
    transform_bounds,
    transform_geom,
)
from rasterio.windows import Window  # type: ignore[import-untyped]
from rasterio.windows import bounds as window_bounds
from rasterio.windows import from_bounds as window_from_bounds
from shapely import box  # type: ignore[import-untyped]
from shapely.geometry import Polygon, shape  # type: ignore[import-untyped]
from shapely.geometry.base import BaseGeometry  # type: ignore[import-untyped]
from shapely.ops import unary_union  # type: ignore[import-untyped]
from shapely.strtree import STRtree  # type: ignore[import-untyped]

from canyonbench.exceptions import DataValidationError
from canyonbench.io import atomic_write_text, read_json, sha256_file, write_json
from canyonbench.trace.schemas import (
    CandidateSeed,
    SiteSpec,
    SourceAcquisitionConfig,
    SourceManifest,
    SourceRecord,
)

NAIP_STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PLANETARY_COMPUTER_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
NAIP_COLLECTION = "naip"
NAIP_EXPORT_CHUNK_PX = 1000
# The ImageServer's lightweight ID query can itself keep a TLS response alive
# without making progress. It only serves to lock the export to specific rasters,
# so it gets a much shorter timeout than the image export that follows.
NAIP_RASTER_ID_QUERY_TIMEOUT_SECONDS = 8
NAIP_RASTER_ID_QUERY_WALL_CLOCK_SECONDS = 10
NAIP_TERMS = (
    "https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map"
)
NAIP_SERVICE = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"
NHD_SERVICE = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer"
NHD_TERMS = "https://www.usgs.gov/3d-hydrography-program/access-3dhp-data-products"
TIGER_ROAD_SERVICE = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer"
)
TIGER_HYDRO_SERVICE = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Hydro/MapServer"
)
TIGER_TERMS = "https://www.census.gov/data/developers/about/terms-of-service.html"
OSM_OVERPASS = "https://overpass-api.de/api/interpreter"
OSM_TERMS = "https://www.openstreetmap.org/copyright"
CDL_SERVICE = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile"
CDL_RELEASE_URL = "https://www.nass.usda.gov/Research_and_Science/Cropland/Release/"
CDL_TERMS = "https://www.nass.usda.gov/Research_and_Science/Cropland/sarsfaqs2.php"
NLCD_TERMS = (
    "https://www.usgs.gov/centers/eros/science/usgs-eros-archive-land-cover-"
    "annual-nlcd-collection-1-land-cover"
)
NLCD_IMPERVIOUS_TERMS = (
    "https://www.usgs.gov/centers/eros/science/usgs-eros-archive-land-cover-"
    "annual-nlcd-collection-1-impervious-descriptor"
)
IO_LULC_COLLECTION = "io-lulc-9-class"
IO_LULC_TERMS = "https://creativecommons.org/licenses/by/4.0/"
THREE_DEP_SERVICE = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
)
THREE_DEP_TERMS = "https://www.usgs.gov/3d-elevation-program"
ACCESS_DATE = date.today().isoformat()


def _naip_trace(message: str) -> None:
    """Print a NAIP transport diagnostic when ``CANYONBENCH_NAIP_TRACE`` is set."""

    if os.getenv("CANYONBENCH_NAIP_TRACE"):
        print(f"[naip] {message}", flush=True)


# NHD MapServer layers queried for water features.
WATER_LAYERS = (9, 12)
# TIGERweb Transportation layers for primary and secondary roads.
ROAD_LAYERS = (2, 3)
# Cropland Data Layer class codes counted as cultivated fields.
CULTIVATED_CDL_CODES = frozenset(
    [*range(1, 7), *range(10, 15), *range(21, 61), *range(66, 81), *range(200, 255)]
)


class _Grid:
    """Square UTM grid centred on a site, shared by every source layer of that site.

    The UTM zone follows the site longitude, and the pixel count is rounded up to
    an even number so the site centre falls on a pixel corner.
    """

    def __init__(
        self,
        longitude: float,
        latitude: float,
        resolution_m: float,
        half_extent_m: float,
    ) -> None:
        zone = min(60, max(1, int((longitude + 180) // 6) + 1))
        self.epsg = (32600 if latitude >= 0 else 32700) + zone
        xs, ys = transform("EPSG:4326", f"EPSG:{self.epsg}", [longitude], [latitude])
        size = math.ceil((2 * half_extent_m) / resolution_m)
        if size % 2:
            size += 1
        actual_extent = size * resolution_m / 2
        self.width = size
        self.height = size
        self.resolution_m = resolution_m
        self.left = xs[0] - actual_extent
        self.bottom = ys[0] - actual_extent
        self.right = xs[0] + actual_extent
        self.top = ys[0] + actual_extent
        self.transform = from_origin(self.left, self.top, resolution_m, resolution_m)
        self.crs = f"EPSG:{self.epsg}"
        self.wgs84_bounds = transform_bounds(
            self.crs,
            "EPSG:4326",
            self.left,
            self.bottom,
            self.right,
            self.top,
            densify_pts=21,
        )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return ``(left, bottom, right, top)`` in the grid CRS."""

        return (self.left, self.bottom, self.right, self.top)

    def profile(self, *, dtype: str, count: int = 1, nodata: int | float = 0) -> dict[str, Any]:
        """Return a tiled, deflate-compressed GeoTIFF profile on this grid."""

        return {
            "driver": "GTiff",
            "width": self.width,
            "height": self.height,
            "count": count,
            "dtype": dtype,
            "crs": self.crs,
            "transform": self.transform,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "predictor": 2 if dtype != "float32" else 3,
            "bigtiff": "IF_SAFER",
            "nodata": nodata,
        }


def _http_client() -> httpx.Client:
    """Return the HTTP client used for every public source service."""

    # Public imagery services often return a gateway timeout for a single export
    # tile. Keep a failed candidate cheap: acquisition is resumable, whereas five
    # 300-second waits would stall the serial run for more than twenty minutes
    # before the next candidate is tried.
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(60, connect=20),
        headers={"User-Agent": "CanyonBench-Trace/4.0 source-curation"},
    )


@contextmanager
def _wall_clock_limit(seconds: float | None) -> Iterator[None]:
    """Interrupt one synchronous request after an absolute deadline.

    ``httpx`` applies its read timeout between incoming bytes, so a server that
    trickles a response can otherwise keep it alive indefinitely. The deadline
    uses ``SIGALRM`` and therefore applies only on the main thread of a Unix
    process; elsewhere, or when ``seconds`` is ``None`` or non-positive, this is
    a no-op and the normal HTTP timeout still applies.

    Raises:
        TimeoutError: If the wrapped block is still running after ``seconds``.
    """

    if (
        seconds is None
        or seconds <= 0
        or threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
        or not hasattr(signal, "SIGALRM")
    ):
        yield
        return

    def expired(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Source request exceeded {seconds:g}s wall-clock limit")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def _retry_get(
    client: httpx.Client,
    url: str,
    *,
    params: Any = None,
    headers: dict[str, str] | None = None,
    attempts: int = 3,
    timeout: httpx.Timeout | float | None = None,
    wall_clock_limit: float | None = None,
) -> httpx.Response:
    """GET ``url`` with retries, waiting 1, 2, 4, then at most 8 seconds between attempts.

    Args:
        timeout: Per-request ``httpx`` timeout; the client default when ``None``.
        wall_clock_limit: Absolute deadline in seconds for each attempt, see
            ``_wall_clock_limit``.

    Raises:
        DataValidationError: If every attempt fails with a transport error, an
            error status, or a wall-clock timeout.
    """

    error: BaseException | None = None
    for attempt in range(attempts):
        try:
            options: dict[str, Any] = {"params": params, "headers": headers}
            if timeout is not None:
                options["timeout"] = timeout
            with _wall_clock_limit(wall_clock_limit):
                response = client.get(url, **options)
            response.raise_for_status()
            return response
        except (httpx.HTTPError, TimeoutError) as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 8))
    raise DataValidationError(f"Source request failed after {attempts} attempts: {url}: {error}")


def _retry_post(
    client: httpx.Client,
    url: str,
    *,
    data: Any = None,
    json_value: Any = None,
    attempts: int = 3,
) -> httpx.Response:
    """POST form ``data`` or a JSON body with the same retry policy as ``_retry_get``.

    Raises:
        DataValidationError: If every attempt fails.
    """

    error: BaseException | None = None
    for attempt in range(attempts):
        try:
            response = client.post(url, data=data, json=json_value)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 8))
    raise DataValidationError(f"Source request failed after {attempts} attempts: {url}: {error}")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` through a temporary file and an atomic rename."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _arcgis_features(
    client: httpx.Client,
    service: str,
    layer: int,
    bounds: tuple[float, float, float, float],
    *,
    out_fields: str = "*",
) -> list[dict[str, Any]]:
    """Return every GeoJSON feature of an ArcGIS layer that intersects WGS84 ``bounds``.

    Raises:
        DataValidationError: If the service reports an error or returns no
            feature list.
    """

    query = f"{service}/{layer}/query"
    common = {
        "f": "json",
        "geometry": ",".join(f"{value:.10f}" for value in bounds),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "where": "1=1",
        "returnGeometry": "true",
        "outSR": "4326",
        "outFields": out_fields,
    }
    id_payload = _retry_get(
        client,
        query,
        params={
            **common,
            "returnIdsOnly": "true",
            "returnGeometry": "false",
        },
    ).json()
    if "error" in id_payload:
        raise DataValidationError(f"ArcGIS ID query failed: {id_payload['error']}")
    object_ids = sorted(int(value) for value in id_payload.get("objectIds") or [])
    features: list[dict[str, Any]] = []
    # ID-chunked requests are substantially more reliable than offset paging
    # for geometry-heavy nationwide layers. The initial spatial query fixes the
    # exact object set; subsequent requests cannot skip or duplicate records.
    for offset in range(0, len(object_ids), 250):
        chunk = object_ids[offset : offset + 250]
        payload = _retry_get(
            client,
            query,
            params={
                "f": "geojson",
                "objectIds": ",".join(str(value) for value in chunk),
                "returnGeometry": "true",
                "outSR": "4326",
                "outFields": out_fields,
            },
        ).json()
        if "error" in payload:
            raise DataValidationError(f"ArcGIS feature query failed: {payload['error']}")
        page = payload.get("features", [])
        if not isinstance(page, list):
            raise DataValidationError("ArcGIS GeoJSON response has no feature list")
        features.extend(cast(list[dict[str, Any]], page))
    return features


def _cached_arcgis_features(
    client: httpx.Client,
    service: str,
    layer: int,
    bounds: tuple[float, float, float, float],
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Return ArcGIS features from ``cache_path``, querying and caching them on first use.

    Freezing the live query makes discovery cheap and reproducible on rerun.
    """

    if cache_path.is_file():
        payload = read_json(cache_path)
        if not isinstance(payload, list):
            raise DataValidationError(f"ArcGIS cache is not a feature list: {cache_path}")
        return cast(list[dict[str, Any]], payload)
    features = _arcgis_features(client, service, layer, bounds)
    write_json(cache_path, features)
    return features


def _feature_id(feature: dict[str, Any], *, prefix: str) -> str:
    """Return a stable feature ID: a service identifier if present, else a geometry hash."""

    properties = feature.get("properties") or {}
    for key in (
        "PERMANENT_IDENTIFIER",
        "permanent_identifier",
        "OID",
        "OBJECTID",
        "GLOBALID",
        "@id",
    ):
        value = properties.get(key)
        if value not in (None, ""):
            return f"{prefix}:{value}"
    geometry = json.dumps(
        feature.get("geometry"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}:sha256:{hashlib.sha256(geometry).hexdigest()[:24]}"


def _nlcd_url(product: str) -> tuple[str, str]:
    """Return the WCS endpoint and coverage name of an Annual NLCD product."""

    workspace = f"mrlc_{product}_conus_year_data"
    base = f"https://dmsdata.cr.usgs.gov/geoserver/{workspace}/wcs"
    coverage = f"{workspace}:{product}_conus_year_data"
    return base, coverage


def _fetch_nlcd(
    client: httpx.Client,
    product: str,
    bounds_wgs84: tuple[float, float, float, float],
    year: int,
    destination: Path,
) -> Path:
    """Download one year of an Annual NLCD product for WGS84 bounds, unless cached.

    The coverage is requested at its native 30 m in EPSG:5070 (CONUS Albers).

    Raises:
        DataValidationError: If the service does not return a GeoTIFF.
    """

    if destination.is_file():
        return destination
    bounds = transform_bounds("EPSG:4326", "EPSG:5070", *bounds_wgs84, densify_pts=21)
    width = max(1, math.ceil((bounds[2] - bounds[0]) / 30))
    height = max(1, math.ceil((bounds[3] - bounds[1]) / 30))
    base, coverage = _nlcd_url(product)
    response = _retry_get(
        client,
        base,
        # The public WCS intermittently returns 500 or timeout responses for
        # valid windows. Six attempts (1+2+4+8+8 s of backoff) avoid discarding
        # a site solely because of a transient gateway fault.
        attempts=6,
        params={
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": coverage,
            "format": "GeoTIFF",
            "bbox": ",".join(str(value) for value in bounds),
            "crs": "EPSG:5070",
            "response_crs": "EPSG:5070",
            "width": width,
            "height": height,
            "time": f"{year}-01-01T00:00:00.000Z",
        },
    )
    if "tiff" not in response.headers.get("content-type", "").lower():
        raise DataValidationError(
            f"Annual NLCD returned {response.headers.get('content-type')}: {response.text[:500]}"
        )
    _atomic_bytes(destination, response.content)
    return destination


def _fetch_cdl(
    client: httpx.Client,
    bounds_wgs84: tuple[float, float, float, float],
    year: int,
    destination: Path,
    *,
    use_cached_archive: bool = True,
) -> str | Path:
    """Return a readable CDL raster covering WGS84 bounds for one year.

    Returns ``destination`` if it already exists. Otherwise, when the national
    CDL archive for ``year`` is cached locally (see ``_cached_cdl_archive``),
    returns a GDAL ``/vsizip`` path into it; failing that, downloads the window
    from the CropScape service to ``destination``.

    Raises:
        DataValidationError: If the cached archive is invalid or does not hold
            exactly one GeoTIFF, or the service returns no TIFF.
    """

    if destination.is_file():
        return destination
    archive = _cached_cdl_archive(year) if use_cached_archive else None
    if archive is not None:
        try:
            with zipfile.ZipFile(archive) as bundle:
                members = sorted(
                    name for name in bundle.namelist() if name.lower().endswith((".tif", ".tiff"))
                )
        except zipfile.BadZipFile as exc:
            raise DataValidationError(f"Invalid cached national CDL archive: {archive}") from exc
        if len(members) != 1:
            raise DataValidationError(
                f"Cached national CDL archive must contain one GeoTIFF, found {members}: {archive}"
            )
        # GDAL reads windows from the local official archive directly, which
        # avoids one unreliable CropScape request per candidate site. Keep this
        # as a string: pathlib collapses the double slash that /vsizip needs
        # before an absolute archive path.
        return f"/vsizip//{archive.resolve().as_posix().lstrip('/')}/{members[0]}"
    bounds = transform_bounds("EPSG:4326", "EPSG:5070", *bounds_wgs84, densify_pts=21)
    response = _retry_get(
        client,
        CDL_SERVICE,
        params={"year": year, "bbox": ",".join(str(value) for value in bounds)},
    )
    marker_start, marker_end = "<returnURL>", "</returnURL>"
    if marker_start not in response.text:
        raise DataValidationError(
            f"USDA CDL service returned no download URL: {response.text[:500]}"
        )
    url = response.text.split(marker_start, 1)[1].split(marker_end, 1)[0]
    image = _retry_get(client, url)
    if not image.content.startswith((b"II", b"MM")):
        raise DataValidationError(f"USDA CDL download was not a TIFF: {url}")
    _atomic_bytes(destination, image.content)
    return destination


def _materialize_cdl_window(
    source_path: str | Path,
    bounds_wgs84: tuple[float, float, float, float],
    destination: Path,
) -> Path:
    """Crop a CDL source to WGS84 bounds and cache the window as a GeoTIFF.

    Raises:
        DataValidationError: If the source has no CRS or does not intersect the
            bounds.
    """

    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    with rasterio.open(source_path) as source:
        if source.crs is None:
            raise DataValidationError(f"CDL source has no CRS: {source_path}")
        bounds = transform_bounds("EPSG:4326", source.crs, *bounds_wgs84, densify_pts=21)
        window = window_from_bounds(*bounds, transform=source.transform)
        window = (
            window.round_offsets()
            .round_lengths()
            .intersection(Window(0, 0, source.width, source.height))
        )
        if window.width <= 0 or window.height <= 0:
            raise DataValidationError(f"CDL does not intersect discovery bounds: {bounds_wgs84}")
        profile = source.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "width": int(window.width),
                "height": int(window.height),
                "transform": source.window_transform(window),
                "compress": "deflate",
            }
        )
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        with rasterio.open(temporary, "w", **profile) as output:
            output.write(source.read(window=window))
    os.replace(temporary, destination)
    return destination


def _cached_cdl_archive(year: int) -> Path | None:
    """Return ``$CANYONBENCH_CDL_CACHE_DIR/<year>_30m_cdls.zip`` if it exists, else None."""

    cache_dir = os.environ.get("CANYONBENCH_CDL_CACHE_DIR")
    if not cache_dir:
        return None
    archive = Path(cache_dir) / f"{year}_30m_cdls.zip"
    return archive if archive.is_file() else None


def _to_projected_geometry(geometry: dict[str, Any], crs: str) -> BaseGeometry:
    """Project a WGS84 GeoJSON geometry into ``crs`` as a shapely geometry."""

    return shape(transform_geom("EPSG:4326", crs, geometry))


def _discovery_field_points(
    primary_path: Path,
    secondary_path: Path,
    *,
    half_extent_m: float,
    generator: np.random.Generator,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Sample field-positive and field-negative points from CDL and Annual NLCD.

    Positives are pixels inside the eroded CDL cultivated core. Negatives are
    randomly sampled centres whose square footprint of half-width
    ``half_extent_m`` contains no cultivated pixel in either source. Points are
    ``(east, north)`` in the CRS of ``secondary_path``, and each list holds at
    most 15,000 points. ``discover_candidates`` uses the NLCD-only pool from
    ``_discovery_nlcd_field_points`` instead.

    Raises:
        DataValidationError: If either raster has no CRS.
    """

    with rasterio.open(secondary_path) as secondary_dataset:
        values = secondary_dataset.read(1)
        primary_values = np.zeros(values.shape, dtype=np.uint8)
        with rasterio.open(primary_path) as primary_dataset:
            if primary_dataset.crs is None or secondary_dataset.crs is None:
                raise DataValidationError("Field discovery rasters must declare their CRS")
            reproject(
                source=rasterio.band(primary_dataset, 1),
                destination=primary_values,
                src_transform=primary_dataset.transform,
                src_crs=primary_dataset.crs,
                src_nodata=primary_dataset.nodata,
                dst_transform=secondary_dataset.transform,
                dst_crs=secondary_dataset.crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
        primary_cultivated = np.isin(primary_values, list(CULTIVATED_CDL_CODES))
        secondary_cultivated = values == 82
        cultivated = np.logical_or(primary_cultivated, secondary_cultivated)
        positive_core = cv2.erode(
            primary_cultivated.astype(np.uint8),
            np.ones((5, 5), np.uint8),
        ).astype(bool)
        radius = math.ceil(half_extent_m / max(abs(secondary_dataset.transform.a), 1))
        # Integral-image box sums make each full-footprint negative check O(1).
        integral = cv2.integral(cultivated.astype(np.uint8), sdepth=cv2.CV_64F)
        rows = np.arange(radius, max(radius, secondary_dataset.height - radius), dtype=int)
        columns = np.arange(radius, max(radius, secondary_dataset.width - radius), dtype=int)
        negative: list[tuple[float, float]] = []
        if len(rows) and len(columns):
            candidates = np.column_stack(
                (
                    generator.choice(rows, size=min(15000, len(rows) * len(columns))),
                    generator.choice(columns, size=min(15000, len(rows) * len(columns))),
                )
            )
            for row, column in candidates:
                y0, y1 = row - radius, row + radius + 1
                x0, x1 = column - radius, column + radius + 1
                total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
                if total == 0:
                    east, north = xy(secondary_dataset.transform, int(row), int(column))
                    negative.append((float(east), float(north)))
        positive_indices = np.column_stack(np.where(positive_core))
        if len(positive_indices) > 15000:
            positive_indices = positive_indices[
                generator.choice(len(positive_indices), size=15000, replace=False)
            ]
        positive = [
            cast(tuple[float, float], xy(secondary_dataset.transform, int(row), int(column)))
            for row, column in positive_indices
        ]
        return positive, negative


def _discovery_nlcd_field_points(
    path: Path,
    *,
    half_extent_m: float,
    generator: np.random.Generator,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Sample field-positive and field-negative points from Annual NLCD alone.

    Same sampling as ``_discovery_field_points`` with NLCD class 82 (cultivated
    crops) as the only field source. This broad pool is screened against CDL
    later, by a separate pre-screening step that runs before acquisition.
    """

    with rasterio.open(path) as dataset:
        values = dataset.read(1)
        cultivated = values == 82
        positive_core = cv2.erode(
            cultivated.astype(np.uint8),
            np.ones((5, 5), np.uint8),
        ).astype(bool)
        radius = math.ceil(half_extent_m / max(abs(dataset.transform.a), 1))
        integral = cv2.integral(cultivated.astype(np.uint8), sdepth=cv2.CV_64F)
        rows = np.arange(radius, max(radius, dataset.height - radius), dtype=int)
        columns = np.arange(radius, max(radius, dataset.width - radius), dtype=int)
        negative: list[tuple[float, float]] = []
        if len(rows) and len(columns):
            candidates = np.column_stack(
                (
                    generator.choice(rows, size=min(15000, len(rows) * len(columns))),
                    generator.choice(columns, size=min(15000, len(rows) * len(columns))),
                )
            )
            for row, column in candidates:
                y0, y1 = row - radius, row + radius + 1
                x0, x1 = column - radius, column + radius + 1
                total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
                if total == 0:
                    east, north = xy(dataset.transform, int(row), int(column))
                    negative.append((float(east), float(north)))
        positive_indices = np.column_stack(np.where(positive_core))
        if len(positive_indices) > 15000:
            positive_indices = positive_indices[
                generator.choice(len(positive_indices), size=15000, replace=False)
            ]
        positive = [
            cast(tuple[float, float], xy(dataset.transform, int(row), int(column)))
            for row, column in positive_indices
        ]
        return positive, negative


def _convert_points(
    points: Iterable[tuple[float, float]],
    source_crs: str,
) -> list[tuple[float, float]]:
    """Transform projected ``(x, y)`` points to WGS84 ``(longitude, latitude)``."""

    materialized = list(points)
    if not materialized:
        return []
    xs, ys = zip(*materialized, strict=True)
    longitudes, latitudes = transform(source_crs, "EPSG:4326", list(xs), list(ys))
    return list(zip(longitudes, latitudes, strict=True))


def _spaced(
    candidates: Sequence[tuple[float, float, list[str], str, str]],
    count: int,
    *,
    minimum_m: float,
    generator: np.random.Generator,
) -> list[tuple[float, float, list[str], str, str]]:
    """Greedily pick up to ``count`` candidates at least ``minimum_m`` apart.

    Candidates are visited in a random order drawn from ``generator``, so the
    result is deterministic for a fixed seed.
    """

    if not candidates:
        return []
    order = generator.permutation(len(candidates))
    selected: list[tuple[float, float, list[str], str, str]] = []
    for index in order:
        candidate = candidates[int(index)]
        longitude, latitude = candidate[:2]
        if all(
            _haversine_m(longitude, latitude, existing[0], existing[1]) >= minimum_m
            for existing in selected
        ):
            selected.append(candidate)
            if len(selected) == count:
                break
    return selected


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Return the great-circle distance in metres between two WGS84 points."""

    radius = 6_371_008.8
    first_latitude, second_latitude = math.radians(lat1), math.radians(lat2)
    latitude_delta = math.radians(lat2 - lat1)
    longitude_delta = math.radians(lon2 - lon1)
    value = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(first_latitude) * math.cos(second_latitude) * math.sin(longitude_delta / 2) ** 2
    )
    return 2 * radius * math.asin(min(1, math.sqrt(value)))


def _vector_candidates(
    features: Sequence[dict[str, Any]],
    region_bounds: tuple[float, float, float, float],
    *,
    crs: str,
    half_extent_m: float,
    prefix: str,
) -> tuple[
    list[tuple[float, float, list[str], str]],
    list[tuple[float, float, list[str], str]],
]:
    """Derive positive and negative candidate centres from one vector feature layer.

    Each feature yields one positive at its midpoint (lines) or representative
    point (polygons). Negatives come from a regular grid over the region, kept
    only where the conservative footprint of the highest oblique view would not
    intersect any feature. Both lists hold ``(longitude, latitude, feature_ids,
    prefix)`` tuples.
    """

    projected: list[tuple[BaseGeometry, str]] = []
    for feature in features:
        geometry = feature.get("geometry")
        if not isinstance(geometry, dict):
            continue
        candidate = _to_projected_geometry(geometry, crs)
        if candidate.is_empty:
            continue
        projected.append((candidate, _feature_id(feature, prefix=prefix)))
    positives: list[tuple[float, float, list[str], str]] = []
    for geometry, identifier in projected:
        point = (
            geometry.interpolate(0.5, normalized=True)
            if geometry.geom_type in {"LineString", "MultiLineString"}
            else geometry.representative_point()
        )
        longitudes, latitudes = transform(crs, "EPSG:4326", [point.x], [point.y])
        positives.append((longitudes[0], latitudes[0], [identifier], prefix))

    geometries = [geometry for geometry, _ in projected]
    tree = STRtree(geometries) if geometries else None
    projected_bounds = transform_bounds("EPSG:4326", crs, *region_bounds, densify_pts=21)
    step = max(half_extent_m * 0.4, 4000)
    negatives: list[tuple[float, float, list[str], str]] = []
    for north in np.arange(projected_bounds[1] + half_extent_m, projected_bounds[3], step):
        for east in np.arange(projected_bounds[0] + half_extent_m, projected_bounds[2], step):
            # Conservative envelope of the registered 24 km, 40-degree FOV,
            # 20-degree oblique camera. Coordinates follow the renderer's
            # trapezoid: the far edge is wider and to the north, the near edge
            # narrower and to the south. The configured half extent is 10.1 km,
            # including the 30 m negative safety buffer.
            footprint = Polygon(
                [
                    (east - half_extent_m, north + half_extent_m * 0.552),
                    (east + half_extent_m, north + half_extent_m * 0.552),
                    (east + half_extent_m * 0.734, north - half_extent_m * 1.182),
                    (east - half_extent_m * 0.734, north - half_extent_m * 1.182),
                ]
            )
            if tree is not None and len(tree.query(footprint, predicate="intersects")):
                continue
            longitudes, latitudes = transform(crs, "EPSG:4326", [east], [north])
            negatives.append((longitudes[0], latitudes[0], [], prefix))
    return positives, negatives


def discover_candidates(
    config: SourceAcquisitionConfig,
    cache_dir: Path,
    *,
    client: httpx.Client | None = None,
) -> list[CandidateSeed]:
    """Build a deterministic candidate pool, larger than the 120-site cohort.

    For each configured region, water candidates come from NHD, road candidates
    from TIGERweb, and field candidates from Annual NLCD. Every
    ``(group, feature, case type)`` stratum is oversampled by
    ``config.candidate_multiplier`` with a minimum spacing between candidates.
    Service responses are cached under ``cache_dir``. Candidate IDs follow a
    sorted order, so the pool is reproducible for a fixed ``config.seed``.

    Raises:
        DataValidationError: If any stratum yields fewer candidates than the
            final cohort needs from it.
    """

    cache_dir.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(config.seed)
    owns_client = client is None
    active = client or _http_client()
    pools: dict[tuple[str, str, str], list[tuple[float, float, list[str], str, str]]] = defaultdict(
        list
    )
    try:
        for region in config.regions:
            bounds = (region.west, region.south, region.east, region.north)
            centre_lon = (region.west + region.east) / 2
            zone = min(60, max(1, int((centre_lon + 180) // 6) + 1))
            crs = f"EPSG:{32600 + zone}"

            water_features = [
                feature
                for layer in WATER_LAYERS
                for feature in _cached_arcgis_features(
                    active,
                    NHD_SERVICE,
                    layer,
                    bounds,
                    cache_dir / f"{region.id}__nhd-layer-{layer}.json",
                )
            ]
            water_positive, water_negative = _vector_candidates(
                water_features,
                bounds,
                crs=crs,
                half_extent_m=config.negative_screen_half_extent_m,
                prefix="nhd",
            )
            road_features = [
                feature
                for layer in ROAD_LAYERS
                for feature in _cached_arcgis_features(
                    active,
                    TIGER_ROAD_SERVICE,
                    layer,
                    bounds,
                    cache_dir / f"{region.id}__tiger-roads-layer-{layer}.json",
                )
            ]
            road_positive, road_negative = _vector_candidates(
                road_features,
                bounds,
                crs=crs,
                half_extent_m=config.negative_screen_half_extent_m,
                prefix="tiger",
            )
            landcover = _fetch_nlcd(
                active,
                "Land-Cover-Native",
                bounds,
                config.discovery_landcover_year,
                cache_dir / f"{region.id}__nlcd-{config.discovery_landcover_year}.tif",
            )
            field_positive_projected, field_negative_projected = _discovery_nlcd_field_points(
                landcover,
                # This wide Annual NLCD screen forms the candidate pool. Field
                # negatives are later checked against CDL and NLCD on their
                # exact source footprint by a separate pre-screening step.
                half_extent_m=config.negative_screen_half_extent_m * 1.182,
                generator=generator,
            )
            field_positive: list[tuple[float, float, list[str], str]] = [
                (longitude, latitude, [], "annual-nlcd")
                for longitude, latitude in _convert_points(field_positive_projected, "EPSG:5070")
            ]
            field_negative: list[tuple[float, float, list[str], str]] = [
                (longitude, latitude, [], "annual-nlcd")
                for longitude, latitude in _convert_points(field_negative_projected, "EPSG:5070")
            ]
            for feature, positive, negative in (
                ("water", water_positive, water_negative),
                ("road", road_positive, road_negative),
                ("field", field_positive, field_negative),
            ):
                pools[(region.group, feature, "positive")].extend(
                    (*candidate, region.id) for candidate in positive
                )
                pools[(region.group, feature, "negative")].extend(
                    (*candidate, region.id) for candidate in negative
                )
    finally:
        if owns_client:
            active.close()

    per_class = {"flight_corridor": 20, "regional_ood": 12, "cross_biome": 8}
    seeds: list[CandidateSeed] = []
    pending: list[tuple[str, str, str, tuple[float, float, list[str], str, str]]] = []
    for group, selected_per_class in per_class.items():
        minimum = math.ceil(selected_per_class / 2)
        requested = math.ceil(selected_per_class / 2 * config.candidate_multiplier)
        for feature in ("water", "road", "field"):
            for case_type in ("positive", "negative"):
                chosen = _spaced(
                    pools[(group, feature, case_type)],
                    requested,
                    minimum_m=max(1000, config.minimum_candidate_separation_m / 2),
                    generator=generator,
                )
                if len(chosen) < minimum:
                    raise DataValidationError(
                        f"Candidate discovery shortage for {(group, feature, case_type)}: "
                        f"needed final minimum {minimum}, found {len(chosen)}"
                    )
                pending.extend(
                    (group, feature, case_type, row)
                    for row in chosen[: min(requested, len(chosen))]
                )

    for identifier, (group, feature, case_type, row) in enumerate(
        sorted(
            pending,
            key=lambda value: (
                value[0],
                value[1],
                value[2],
                value[3][4],
                round(value[3][1], 7),
                round(value[3][0], 7),
            ),
        ),
        start=1,
    ):
        longitude, latitude, feature_ids, source, region_id = row
        seeds.append(
            CandidateSeed(
                candidate_id=f"candidate_{identifier:04d}",
                region_id=region_id,
                group=cast(Any, group),
                target_class=cast(Any, feature),
                case_type=cast(Any, case_type),
                longitude=longitude,
                latitude=latitude,
                discovery_source=source,
                discovery_feature_ids=feature_ids,
            )
        )
    return seeds


def write_candidate_manifest(path: Path, candidates: Sequence[CandidateSeed]) -> None:
    """Write candidate seeds to a versioned YAML manifest, atomically."""

    atomic_write_text(
        path,
        yaml.safe_dump(
            {
                "schema_version": "4.0.0",
                "candidate_count": len(candidates),
                "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
            },
            sort_keys=False,
        ),
    )


def _naip_items(
    client: httpx.Client,
    grid: _Grid,
    years: Sequence[int],
) -> tuple[int, list[dict[str, Any]]]:
    """Return the first preferred NAIP year whose STAC items fully cover the site grid.

    Returns:
        The year and its Planetary Computer STAC items.

    Raises:
        DataValidationError: If no year in ``years`` covers the grid.
    """

    footprint = box(*grid.wgs84_bounds)
    for year in years:
        response = _retry_post(
            client,
            NAIP_STAC_SEARCH,
            json_value={
                "collections": [NAIP_COLLECTION],
                "bbox": list(grid.wgs84_bounds),
                "limit": 500,
                "query": {"naip:year": {"eq": year}},
            },
        )
        payload = response.json()
        items = payload.get("features", [])
        if not isinstance(items, list) or not items:
            continue
        coverage = unary_union(
            [shape(item["geometry"]) for item in items if isinstance(item.get("geometry"), dict)]
        )
        if coverage.buffer(1e-8).covers(footprint):
            return year, cast(list[dict[str, Any]], items)
    raise DataValidationError(
        f"No preferred NAIP year fully covers site bounds {grid.wgs84_bounds}"
    )


def _signed_planetary_computer_href(client: httpx.Client, href: str) -> str:
    """Return a signed Planetary Computer URL for a NAIP asset; local paths pass through.

    Raises:
        DataValidationError: If the signing service returns no URL.
    """

    if not href.startswith(("https://", "http://")):
        return href
    # Signing is a shared public service; allow a longer bounded backoff for
    # transient 429s before treating the imagery fallback as unavailable.
    payload = _retry_get(
        client,
        PLANETARY_COMPUTER_SIGN,
        params={"href": href},
        attempts=6,
    ).json()
    signed = payload.get("href")
    if not isinstance(signed, str):
        raise DataValidationError("Planetary Computer did not return a signed NAIP asset URL")
    return signed


def _materialize_naip_cogs(
    items: Sequence[dict[str, Any]],
    grid: _Grid,
    destination: Path,
    *,
    client: httpx.Client,
) -> None:
    """Mosaic NAIP cloud-optimized GeoTIFFs from Planetary Computer onto the site grid.

    This is the fallback imagery path; ``_materialize_naip`` prefers the USGS
    ImageServer export.

    Raises:
        DataValidationError: If more than 5% of the downsampled first band is
            nodata.
    """

    if _raster_matches(destination, grid, count=3, maximum_nodata_fraction=0.05):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    profile = grid.profile(dtype="uint8", count=3, nodata=0)
    profile.update({"compress": "jpeg", "jpeg_quality": 90, "photometric": "YCBCR"})
    profile.pop("predictor", None)
    environment = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_CACHEMAX=128,
        # GDAL's default COG requests can wait indefinitely once a connection
        # is established. The official ImageServer is tried first; this mirror
        # is a bounded fallback and must not stall the resumable serial
        # acquisition on one public tile.
        GDAL_HTTP_CONNECTTIMEOUT="20",
        GDAL_HTTP_TIMEOUT="60",
        GDAL_HTTP_MAX_RETRY="2",
        GDAL_HTTP_RETRY_DELAY="2",
    )
    with environment, rasterio.open(temporary, "w", **profile) as output:
        first = True
        for item in sorted(items, key=lambda row: str(row["id"])):
            asset = item.get("assets", {}).get("image", {})
            href = asset.get("href")
            if not isinstance(href, str):
                continue
            with rasterio.open(_signed_planetary_computer_href(client, href)) as source:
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
                    num_threads=1,
                    warp_mem_limit=64,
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


def _naip_export_chunk(
    client: httpx.Client,
    grid: _Grid,
    year: int,
    window: Window,
    *,
    raster_ids: Sequence[int] | None = None,
) -> tuple[Window, bytes]:
    """Export one grid window of NAIP imagery from the USGS ImageServer as TIFF bytes.

    Args:
        raster_ids: NAIP raster IDs to lock the export to. When ``None``, the
            IDs for this window are queried first; if none are found, the
            export falls back to the service's year mosaic.

    Returns:
        The requested window and the raw TIFF payload.

    Raises:
        DataValidationError: If the export fails or the payload is not a TIFF.
    """

    label = f"{int(window.col_off)},{int(window.row_off)} {int(window.width)}x{int(window.height)}"
    left = grid.left + window.col_off * grid.resolution_m
    right = left + window.width * grid.resolution_m
    top = grid.top - window.row_off * grid.resolution_m
    bottom = top - window.height * grid.resolution_m
    # Bound each locked ImageServer operation separately so that one delayed
    # tile cannot stall the whole source grid.
    if raster_ids is None:
        try:
            _naip_trace(f"{label}: querying locked raster IDs")
            raster_ids = _naip_export_raster_ids(client, grid, year, window=window)
        except DataValidationError:
            raster_ids = []
    _naip_trace(f"{label}: locked raster IDs={list(raster_ids)}")
    mosaic_rule: dict[str, Any]
    if raster_ids:
        # Locking the exact rasters that intersect this site bypasses the
        # ImageServer's global year mosaic, which has intermittently stalled on
        # valid 25 km requests. A locked export is prompt and reproducible
        # from its raster IDs.
        mosaic_rule = {
            "mosaicMethod": "LockRaster",
            "lockRasterIds": list(raster_ids),
        }
    else:
        mosaic_rule = {
            "mosaicMethod": "esriMosaicAttribute",
            # The ImageServer also returns incomplete and overview records that
            # can intersect the envelope but carry no usable image. Only
            # category 1 is an acquired primary NAIP raster.
            "where": f"Year = {year} AND Category = 1",
            "sortField": "acquisition_date",
            "ascending": False,
        }
    # Request the TIFF directly rather than receiving an ``href`` and following
    # it: that second connection can trickle forever even when the locked export
    # is ready immediately. The short timeout keeps an intermittent ImageServer
    # queue from consuming the general source timeout before a retry.
    export_timeout = httpx.Timeout(15, connect=10)
    _naip_trace(f"{label}: requesting locked TIFF")
    response = _retry_get(
        client,
        f"{NAIP_SERVICE}/exportImage",
        params={
            "f": "image",
            "bbox": f"{left},{bottom},{right},{top}",
            "bboxSR": str(grid.epsg),
            "imageSR": str(grid.epsg),
            "size": f"{int(window.width)},{int(window.height)}",
            "format": "tiff",
            "pixelType": "U8",
            "interpolation": "RSP_BilinearInterpolation",
            "mosaicRule": json.dumps(mosaic_rule, separators=(",", ":")),
        },
        # The ImageServer starts to trickle on a reused connection after a
        # number of valid exports. Every tile is self-contained, so closing
        # the connection trades a small TLS setup cost for reliable, bounded
        # acquisition.
        headers={"Connection": "close"},
        attempts=3,
        timeout=export_timeout,
        wall_clock_limit=20,
    )
    if not response.content.startswith((b"II", b"MM")):
        raise DataValidationError("NAIP export was not a TIFF")
    _naip_trace(f"{label}: received {len(response.content)} bytes")
    return window, response.content


def _naip_export_raster_ids(
    client: httpx.Client,
    grid: _Grid,
    year: int,
    *,
    window: Window | None = None,
) -> list[int]:
    """Return the sorted USGS NAIP raster IDs for ``year`` that intersect the grid.

    Args:
        window: Restrict the query to this grid window instead of the full grid.

    Returns:
        The raster IDs, or an empty list if the response has none.

    Raises:
        DataValidationError: If the single, short query fails.
    """

    bounds = grid.wgs84_bounds
    if window is not None:
        projected = window_bounds(window, grid.transform)
        bounds = transform_bounds(grid.crs, "EPSG:4326", *projected)
    response = _retry_get(
        client,
        f"{NAIP_SERVICE}/query",
        params={
            "f": "json",
            "where": f"Year = {year} AND Category = 1",
            "geometry": ",".join(str(value) for value in bounds),
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "returnIdsOnly": "true",
            "returnGeometry": "false",
        },
        attempts=1,
        timeout=httpx.Timeout(NAIP_RASTER_ID_QUERY_TIMEOUT_SECONDS, connect=5),
        wall_clock_limit=NAIP_RASTER_ID_QUERY_WALL_CLOCK_SECONDS,
    ).json()
    values = response.get("objectIds")
    if not isinstance(values, list):
        return []
    return sorted({value for value in values if isinstance(value, int)})


def _materialize_naip(
    items: Sequence[dict[str, Any]],
    grid: _Grid,
    destination: Path,
    *,
    year: int | None = None,
    client: httpx.Client | None = None,
) -> None:
    """Write the site's three-band NAIP mosaic onto the grid, unless already valid.

    With ``year`` set, the mosaic is assembled from bounded USGS ImageServer
    exports locked to the site's rasters. Without ``year``, or when
    ``CANYONBENCH_NAIP_COG_FALLBACK`` is set, the Planetary Computer COGs in
    ``items`` are mosaicked instead.

    Raises:
        DataValidationError: If an export fails or the finished mosaic does not
            match the grid with at most 5% nodata.
    """

    if os.getenv("CANYONBENCH_NAIP_COG_FALLBACK"):
        owns_client = client is None
        active = client or _http_client()
        try:
            _materialize_naip_cogs(items, grid, destination, client=active)
        finally:
            if owns_client:
                active.close()
        return
    if year is None:
        owns_client = client is None
        active = client or _http_client()
        try:
            _materialize_naip_cogs(items, grid, destination, client=active)
        finally:
            if owns_client:
                active.close()
        return
    if _raster_matches(destination, grid, count=3, maximum_nodata_fraction=0.05):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    profile = grid.profile(dtype="uint8", count=3, nodata=0)
    profile.update({"compress": "jpeg", "jpeg_quality": 90, "photometric": "YCBCR"})
    profile.pop("predictor", None)
    # The public ImageServer reliably completes a 1,000-pixel locked export,
    # while 2,500- and 4,000-pixel exports can remain queued. This only splits
    # the transport: every window is written onto the same fixed 2 m source
    # grid with no change to content or resampling.
    windows = [
        Window(
            column,
            row,
            min(NAIP_EXPORT_CHUNK_PX, grid.width - column),
            min(NAIP_EXPORT_CHUNK_PX, grid.height - row),
        )
        for row in range(0, grid.height, NAIP_EXPORT_CHUNK_PX)
        for column in range(0, grid.width, NAIP_EXPORT_CHUNK_PX)
    ]
    owns_client = client is None
    active = client or _http_client()
    try:
        try:
            # A single full-footprint lookup usually returns a small fixed set
            # of NAIP rasters. Reusing it for every chunk avoids 169 separate
            # ImageServer queries, whose occasional timeouts would otherwise
            # drop a chunk back to the unstable global year mosaic.
            locked_raster_ids = _naip_export_raster_ids(active, grid, year)
        except DataValidationError:
            locked_raster_ids = []
        fixed_raster_ids = locked_raster_ids or None
        _naip_trace(f"full footprint locked raster IDs={locked_raster_ids}")
        with rasterio.open(temporary, "w", **profile) as output:
            for offset in range(0, len(windows), 4):
                batch = windows[offset : offset + 4]
                _naip_trace(f"export batch {offset + 1}-{offset + len(batch)} of {len(windows)}")
                # The public ImageServer can leave simultaneous TLS reads
                # pending indefinitely even though each locked request is fast
                # on its own, so requests stay serial. Acquisition is
                # deliberately a single low-priority process.
                chunks = [
                    _naip_export_chunk(
                        active,
                        grid,
                        year,
                        window,
                        raster_ids=fixed_raster_ids,
                    )
                    for window in batch
                ]
                for window, payload in chunks:
                    _naip_trace(f"writing {int(window.col_off)},{int(window.row_off)}")
                    with MemoryFile(payload) as memory, memory.open() as source:
                        if source.count < 3:
                            raise DataValidationError("NAIP export has fewer than three bands")
                        data = source.read([1, 2, 3])
                    expected = (3, int(window.height), int(window.width))
                    if data.shape != expected:
                        raise DataValidationError(
                            f"NAIP export shape {data.shape} does not match {expected}"
                        )
                    output.write(data.astype(np.uint8), window=window)
        if not _raster_matches(
            temporary,
            grid,
            count=3,
            maximum_nodata_fraction=0.05,
        ):
            raise DataValidationError(f"NAIP export mosaic failed validation: {temporary}")
        os.replace(temporary, destination)
    finally:
        if owns_client:
            active.close()


def _raster_matches(
    path: Path,
    grid: _Grid,
    *,
    count: int,
    maximum_nodata_fraction: float | None = None,
) -> bool:
    """Return whether ``path`` is a readable raster already on ``grid``.

    The raster must match the grid's size, CRS, and transform and have ``count``
    bands. When ``maximum_nodata_fraction`` is set, a downsampled first band
    must also have at most that fraction of zero pixels. Used to skip layers
    that a previous run already finished.
    """

    if not path.is_file():
        return False
    try:
        with rasterio.open(path) as source:
            if (
                source.width != grid.width
                or source.height != grid.height
                or source.count != count
                or source.crs is None
                or source.crs.to_string() != grid.crs
                or not source.transform.almost_equals(grid.transform)
            ):
                return False
            if maximum_nodata_fraction is not None:
                sample = source.read(
                    1,
                    out_shape=(min(512, source.height), min(512, source.width)),
                    resampling=Resampling.nearest,
                )
                if float(np.mean(sample == 0)) > maximum_nodata_fraction:
                    return False
    except (OSError, rasterio.errors.RasterioError):
        return False
    return True


def _query_osm_roads(
    client: httpx.Client,
    bounds: tuple[float, float, float, float],
    cache: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return OpenStreetMap motorway to secondary roads in WGS84 bounds as LineStrings.

    The Overpass response is cached at ``cache``.

    Returns:
        The road geometries and their ``osm:way/<id>`` identifiers.
    """

    if cache.is_file():
        payload = read_json(cache)
    else:
        west, south, east, north = bounds
        query = (
            "[out:json][timeout:180];("
            f'way["highway"~"^(motorway|trunk|primary|secondary)$"]'
            f"({south},{west},{north},{east});"
            ");out tags geom;"
        )
        payload = _retry_post(client, OSM_OVERPASS, data={"data": query}).json()
        write_json(cache, payload)
    geometries: list[dict[str, Any]] = []
    identifiers: list[str] = []
    for element in payload.get("elements", []):
        coordinates = [
            [float(point["lon"]), float(point["lat"])]
            for point in element.get("geometry", [])
            if "lon" in point and "lat" in point
        ]
        if len(coordinates) < 2:
            continue
        geometries.append({"type": "LineString", "coordinates": coordinates})
        identifiers.append(f"osm:way/{element['id']}")
    return geometries, identifiers


def _mask_profile(grid: _Grid) -> dict[str, Any]:
    """Return the single-band uint8 GeoTIFF profile used for every binary mask."""

    return grid.profile(dtype="uint8", count=1, nodata=0)


def _write_vector_mask(
    geometries_wgs84: Sequence[dict[str, Any]],
    grid: _Grid,
    destination: Path,
    *,
    line_width_m: float | None = None,
) -> None:
    """Rasterize WGS84 GeoJSON geometries into a binary mask on the site grid.

    Args:
        line_width_m: If set, dilate the rasterized geometries to this width so
            that centreline features such as roads become area masks.
    """

    if _raster_matches(destination, grid, count=1):
        return
    projected = [transform_geom("EPSG:4326", grid.crs, geometry) for geometry in geometries_wgs84]
    mask = rasterize(
        [(geometry, 1) for geometry in projected],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    )
    if line_width_m:
        radius = max(1, math.ceil(line_width_m / 2 / grid.resolution_m))
        mask = cv2.dilate(
            mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (radius * 2 + 1, radius * 2 + 1),
            ),
        )
    temporary = destination.with_name(f".{destination.name}.partial")
    with rasterio.open(temporary, "w", **_mask_profile(grid)) as output:
        output.write((mask > 0).astype(np.uint8), 1)
    os.replace(temporary, destination)


def _write_class_mask(
    source_path: str | Path,
    grid: _Grid,
    destination: Path,
    values: set[int] | frozenset[int],
) -> None:
    """Warp a categorical raster onto the site grid and keep the given class values.

    Nearest-neighbour resampling preserves class codes; the output is 1 where
    the source class is in ``values`` and 0 elsewhere.
    """

    if _raster_matches(destination, grid, count=1):
        return
    environment = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    )
    with (
        environment,
        rasterio.open(source_path) as source,
        WarpedVRT(
            source,
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=Resampling.nearest,
            nodata=0,
        ) as aligned,
    ):
        array = aligned.read(1)
    binary = np.isin(array, list(values)).astype(np.uint8)
    temporary = destination.with_name(f".{destination.name}.partial")
    with rasterio.open(temporary, "w", **_mask_profile(grid)) as output:
        output.write(binary, 1)
    os.replace(temporary, destination)


def _io_lulc_asset(
    client: httpx.Client,
    bounds: tuple[float, float, float, float],
    year: int,
) -> tuple[str, str, str]:
    """Find the Impact Observatory 10 m land-cover tile for the bounds and year.

    Returns:
        The STAC item ID, the unsigned asset URL recorded in provenance, and a
        signed URL that GDAL can read.

    Raises:
        DataValidationError: If no tile covers the bounds, the tile has no data
            asset, or signing fails.
    """

    response = _retry_post(
        client,
        NAIP_STAC_SEARCH,
        json_value={
            "collections": [IO_LULC_COLLECTION],
            "bbox": list(bounds),
            "datetime": f"{year}-01-01/{year + 1}-01-02",
            "limit": 20,
        },
    ).json()
    items = response.get("features", [])
    if not items:
        raise DataValidationError(f"No Impact Observatory LULC tile covers {bounds}")
    item = items[0]
    href = item.get("assets", {}).get("data", {}).get("href")
    if not isinstance(href, str):
        raise DataValidationError("Impact Observatory item has no data asset")
    signed = (
        _retry_get(
            client,
            PLANETARY_COMPUTER_SIGN,
            params={"href": href},
        )
        .json()
        .get("href")
    )
    if not isinstance(signed, str):
        raise DataValidationError("Planetary Computer did not sign the LULC asset")
    return str(item["id"]), href, signed


def _fetch_3dep(
    client: httpx.Client,
    grid: _Grid,
    raw: Path,
    destination: Path,
) -> None:
    """Download a 10 m 3DEP DEM for the grid and resample it onto the grid.

    ``raw`` holds the native download and is deleted after resampling.

    Raises:
        DataValidationError: If the export returns no download URL, or the
            download fails.
    """

    if _raster_matches(destination, grid, count=1):
        return
    width = max(1, math.ceil((grid.right - grid.left) / 10))
    height = max(1, math.ceil((grid.top - grid.bottom) / 10))
    export = _retry_get(
        client,
        f"{THREE_DEP_SERVICE}/exportImage",
        attempts=6,
        params={
            "f": "json",
            "bbox": ",".join(str(value) for value in grid.bounds),
            "bboxSR": str(grid.epsg),
            "imageSR": str(grid.epsg),
            "size": f"{width},{height}",
            "format": "tiff",
            "pixelType": "F32",
            "interpolation": "RSP_BilinearInterpolation",
        },
    ).json()
    href = export.get("href")
    if not isinstance(href, str):
        raise DataValidationError(f"3DEP export failed: {export}")
    _atomic_bytes(raw, _retry_get(client, href, attempts=6).content)
    profile = grid.profile(dtype="float32", count=1, nodata=-9999)
    temporary = destination.with_name(f".{destination.name}.partial")
    with rasterio.open(raw) as source, rasterio.open(temporary, "w", **profile) as output:
        reproject(
            source=rasterio.band(source, 1),
            destination=rasterio.band(output, 1),
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            dst_nodata=-9999,
            resampling=Resampling.bilinear,
            num_threads=2,
        )
    os.replace(temporary, destination)
    raw.unlink(missing_ok=True)


def _feature_rows(
    features: Sequence[dict[str, Any]],
    *,
    prefix: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Split GeoJSON features into geometries and stable feature IDs, skipping empty ones."""

    geometries: list[dict[str, Any]] = []
    identifiers: list[str] = []
    for feature in features:
        geometry = feature.get("geometry")
        if isinstance(geometry, dict):
            geometries.append(geometry)
            identifiers.append(_feature_id(feature, prefix=prefix))
    return geometries, identifiers


def _record(
    *,
    source_id: str,
    provider: str,
    product: str,
    version: str,
    acquisition_date: str,
    resolution_m: float,
    url: str,
    artifact: Path,
    license_name: str,
    terms_url: str,
    attribution: str,
    tile_ids: Sequence[str] = (),
    feature_ids: Sequence[str] = (),
) -> SourceRecord:
    """Build a provenance record for one source artifact, hashing its bytes."""

    return SourceRecord(
        source_id=source_id,
        provider=provider,
        product=product,
        version=version,
        acquisition_date=acquisition_date,
        access_date=ACCESS_DATE,
        native_resolution_m=resolution_m,
        url=url,
        sha256=sha256_file(artifact),
        license=license_name,
        terms_url=terms_url,
        attribution=attribution,
        redistribution="allowed",
        tile_ids=sorted(set(tile_ids)),
        feature_ids=sorted(set(feature_ids)),
    )


def _site_from_yaml(path: Path) -> SiteSpec:
    """Load and validate one ``site.yaml``."""

    return SiteSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def acquire_candidate(
    seed: CandidateSeed,
    config: SourceAcquisitionConfig,
    source_root: Path,
    *,
    flight_source_path: Path | None = None,
    client: httpx.Client | None = None,
) -> SiteSpec:
    """Materialize every aligned source layer and its provenance for one candidate.

    Writes, under ``source_root/<site_id>``: NAIP imagery; primary and secondary
    masks for water (NHD, TIGERweb hydrography), road (TIGERweb, OpenStreetMap),
    and field (CDL, Annual NLCD); one exclusion-only detector layer per class;
    a 3DEP DEM; a source manifest; and ``site.yaml``. A ``COMPLETE`` marker is
    written last, and a candidate that already has one is returned without any
    network access, so reruns resume.

    Args:
        flight_source_path: Optional real-flight frame; its SHA-256 is recorded
            in the source manifest when the file exists.
        client: Shared HTTP client; one is created and closed when ``None``.

    Returns:
        The site specification, whose ``site_id`` is the candidate ID with
        ``candidate`` replaced by ``site``.

    Raises:
        DataValidationError: If any source is unavailable or fails validation.
    """

    site_id = seed.candidate_id.replace("candidate", "site")
    directory = source_root / site_id
    site_path = directory / "site.yaml"
    if site_path.is_file() and (directory / "COMPLETE").is_file():
        return _site_from_yaml(site_path)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    grid = _Grid(
        seed.longitude,
        seed.latitude,
        config.working_resolution_m,
        config.source_half_extent_m,
    )
    owns_client = client is None
    active = client or _http_client()
    try:
        imagery = directory / "imagery.tif"
        naip_year, naip_items = _naip_items(active, grid, config.preferred_naip_years)
        imagery_delivery_url = NAIP_SERVICE
        for export_attempt in range(2):
            try:
                _materialize_naip(
                    naip_items,
                    grid,
                    imagery,
                    year=naip_year,
                    client=active,
                )
                break
            except DataValidationError:
                # A public ImageServer tile can fail transiently near the end of
                # an otherwise healthy grid, so replay the same locked export
                # once. The COG fallback is deliberately not used here: GDAL can
                # consume unbounded memory on this 25 km grid, which on a shared
                # machine prevents the failure from being reported.
                imagery.unlink(missing_ok=True)
                imagery.with_name(f".{imagery.name}.partial").unlink(missing_ok=True)
                if export_attempt:
                    raise
                time.sleep(5)
        naip_ids = [str(item["id"]) for item in naip_items]
        acquisition_dates = sorted(
            str(item.get("properties", {}).get("datetime", ""))[:10]
            for item in naip_items
            if item.get("properties", {}).get("datetime")
        )
        imagery_date = acquisition_dates[len(acquisition_dates) // 2]
        naip_resolution = min(
            float(item.get("properties", {}).get("gsd", config.working_resolution_m))
            for item in naip_items
        )

        water_primary_features = [
            feature
            for layer in WATER_LAYERS
            for feature in _arcgis_features(active, NHD_SERVICE, layer, grid.wgs84_bounds)
        ]
        water_primary_geometries, water_primary_ids = _feature_rows(
            water_primary_features, prefix="nhd"
        )
        water_secondary_features = _arcgis_features(
            active,
            TIGER_HYDRO_SERVICE,
            1,
            grid.wgs84_bounds,
        )
        water_secondary_geometries, water_secondary_ids = _feature_rows(
            water_secondary_features, prefix="tiger-hydro"
        )
        road_primary_features = [
            feature
            for layer in ROAD_LAYERS
            for feature in _arcgis_features(active, TIGER_ROAD_SERVICE, layer, grid.wgs84_bounds)
        ]
        road_primary_geometries, road_primary_ids = _feature_rows(
            road_primary_features, prefix="tiger-road"
        )
        road_secondary_geometries, road_secondary_ids = _query_osm_roads(
            active,
            grid.wgs84_bounds,
            raw / "osm_roads.json",
        )

        masks = {
            "water_primary": directory / "water_primary.tif",
            "water_secondary": directory / "water_secondary.tif",
            "road_primary": directory / "road_primary.tif",
            "road_secondary": directory / "road_secondary.tif",
            "field_primary": directory / "field_primary.tif",
            "field_secondary": directory / "field_secondary.tif",
        }
        _write_vector_mask(water_primary_geometries, grid, masks["water_primary"])
        _write_vector_mask(water_secondary_geometries, grid, masks["water_secondary"])
        _write_vector_mask(
            road_primary_geometries,
            grid,
            masks["road_primary"],
            line_width_m=16,
        )
        _write_vector_mask(
            road_secondary_geometries,
            grid,
            masks["road_secondary"],
            line_width_m=16,
        )

        cdl_year = naip_year
        cdl = _fetch_cdl(
            active,
            grid.wgs84_bounds,
            cdl_year,
            raw / f"cdl_{cdl_year}.tif",
        )
        nlcd_landcover = _fetch_nlcd(
            active,
            "Land-Cover-Native",
            grid.wgs84_bounds,
            naip_year,
            raw / f"annual_nlcd_landcover_{naip_year}.tif",
        )
        _write_class_mask(cdl, grid, masks["field_primary"], CULTIVATED_CDL_CODES)
        _write_class_mask(nlcd_landcover, grid, masks["field_secondary"], {82})

        io_item_id, io_href, io_read_href = _io_lulc_asset(
            active,
            grid.wgs84_bounds,
            config.detector_landcover_year,
        )
        detector_paths = {
            "water": directory / "water_detector_score.tif",
            "road": directory / "road_detector_score.tif",
            "field": directory / "field_detector_score.tif",
        }
        _write_class_mask(io_read_href, grid, detector_paths["water"], {1})
        _write_class_mask(io_read_href, grid, detector_paths["field"], {5})
        nlcd_impervious = _fetch_nlcd(
            active,
            "Impervious-Descriptor-Native",
            grid.wgs84_bounds,
            naip_year,
            raw / f"annual_nlcd_impervious_{naip_year}.tif",
        )
        # Annual NLCD Collection 1.2 encodes roads as 1; older services may
        # expose legacy road subclasses 20-23, so accept both encodings.
        _write_class_mask(nlcd_impervious, grid, detector_paths["road"], {1, 20, 21, 22, 23})

        dem = directory / "dem.tif"
        _fetch_3dep(active, grid, raw / "3dep_native.tif", dem)

        primary = {
            "water": masks["water_primary"],
            "road": masks["road_primary"],
            "field": masks["field_primary"],
        }
        secondary = {
            "water": masks["water_secondary"],
            "road": masks["road_secondary"],
            "field": masks["field_secondary"],
        }
        feature_ids = {
            "water": water_primary_ids + water_secondary_ids,
            "road": road_primary_ids + road_secondary_ids,
            "field": [
                f"cdl:{cdl_year}:{seed.longitude:.7f}:{seed.latitude:.7f}",
                f"annual-nlcd:{naip_year}:{seed.longitude:.7f}:{seed.latitude:.7f}",
            ],
        }
        imagery_record = _record(
            source_id=f"{site_id}-naip",
            provider="USDA Farm Service Agency; served by USGS and mirrored by Microsoft",
            product="National Agriculture Imagery Program",
            version=str(naip_year),
            acquisition_date=imagery_date,
            resolution_m=naip_resolution,
            url=imagery_delivery_url,
            artifact=imagery,
            license_name="U.S. federal public-domain data",
            terms_url=NAIP_TERMS,
            attribution="USDA Farm Service Agency National Agriculture Imagery Program",
            tile_ids=naip_ids,
        )
        feature_sources = {
            "water": [
                _record(
                    source_id=f"{site_id}-nhd-water",
                    provider="U.S. Geological Survey",
                    product="National Hydrography Dataset / 3DHP migration service",
                    version="service snapshot 2026-07",
                    acquisition_date="2026-07-01",
                    resolution_m=grid.resolution_m,
                    url=NHD_SERVICE,
                    artifact=primary["water"],
                    license_name="U.S. federal public-domain data",
                    terms_url=NHD_TERMS,
                    attribution="U.S. Geological Survey 3D Hydrography Program",
                    feature_ids=water_primary_ids,
                ),
                _record(
                    source_id=f"{site_id}-tiger-water",
                    provider="U.S. Census Bureau",
                    product="TIGERweb Areal Hydrography",
                    version="2025",
                    acquisition_date="2025-01-01",
                    resolution_m=grid.resolution_m,
                    url=TIGER_HYDRO_SERVICE,
                    artifact=secondary["water"],
                    license_name="U.S. federal public-domain data",
                    terms_url=TIGER_TERMS,
                    attribution="U.S. Census Bureau TIGER/Line",
                    feature_ids=water_secondary_ids,
                ),
            ],
            "road": [
                _record(
                    source_id=f"{site_id}-tiger-road",
                    provider="U.S. Census Bureau",
                    product="TIGERweb Primary and Secondary Roads",
                    version="2025",
                    acquisition_date="2025-01-01",
                    resolution_m=grid.resolution_m,
                    url=TIGER_ROAD_SERVICE,
                    artifact=primary["road"],
                    license_name="U.S. federal public-domain data",
                    terms_url=TIGER_TERMS,
                    attribution="U.S. Census Bureau TIGER/Line",
                    feature_ids=road_primary_ids,
                ),
                _record(
                    source_id=f"{site_id}-osm-road",
                    provider="OpenStreetMap contributors",
                    product="OpenStreetMap major-road extract",
                    version=ACCESS_DATE,
                    acquisition_date=ACCESS_DATE,
                    resolution_m=grid.resolution_m,
                    url=OSM_OVERPASS,
                    artifact=secondary["road"],
                    license_name="Open Data Commons Open Database License 1.0",
                    terms_url=OSM_TERMS,
                    attribution="© OpenStreetMap contributors",
                    feature_ids=road_secondary_ids,
                ),
            ],
            "field": [
                _record(
                    source_id=f"{site_id}-cdl-field",
                    provider="USDA National Agricultural Statistics Service",
                    product="Cropland Data Layer",
                    version=str(cdl_year),
                    acquisition_date=f"{cdl_year}-07-01",
                    resolution_m=10 if cdl_year >= 2025 else 30,
                    url=(CDL_RELEASE_URL if _cached_cdl_archive(cdl_year) else CDL_SERVICE),
                    artifact=primary["field"],
                    license_name="U.S. federal public-domain data",
                    terms_url=CDL_TERMS,
                    attribution="USDA NASS Cropland Data Layer",
                    feature_ids=feature_ids["field"][:1],
                ),
                _record(
                    source_id=f"{site_id}-nlcd-field",
                    provider="U.S. Geological Survey EROS",
                    product="Annual NLCD Land Cover",
                    version=f"Collection 1.2, {naip_year}",
                    acquisition_date=f"{naip_year}-01-01",
                    resolution_m=30,
                    url=_nlcd_url("Land-Cover-Native")[0],
                    artifact=secondary["field"],
                    license_name="CC0 1.0 / no restrictions",
                    terms_url=NLCD_TERMS,
                    attribution="U.S. Geological Survey Annual NLCD",
                    feature_ids=feature_ids["field"][1:],
                ),
            ],
        }
        detector_sources = {
            "water": _record(
                source_id=f"{site_id}-io-water-detector",
                provider="Impact Observatory, Microsoft, and Esri",
                product="10m Annual Land Use Land Cover 9-class V1",
                version=str(config.detector_landcover_year),
                acquisition_date=f"{config.detector_landcover_year}-01-01",
                resolution_m=10,
                url=io_href,
                artifact=detector_paths["water"],
                license_name="Creative Commons Attribution 4.0",
                terms_url=IO_LULC_TERMS,
                attribution="Impact Observatory, Microsoft, and Esri 10m Annual LULC",
                tile_ids=[io_item_id],
            ),
            "road": _record(
                source_id=f"{site_id}-nlcd-road-detector",
                provider="U.S. Geological Survey EROS",
                product="Annual NLCD Impervious Descriptor supervised classifier",
                version=f"Collection 1.2, {naip_year}",
                acquisition_date=f"{naip_year}-01-01",
                resolution_m=30,
                url=_nlcd_url("Impervious-Descriptor-Native")[0],
                artifact=detector_paths["road"],
                license_name="CC0 1.0 / no restrictions",
                terms_url=NLCD_IMPERVIOUS_TERMS,
                attribution="U.S. Geological Survey Annual NLCD",
            ),
            "field": _record(
                source_id=f"{site_id}-io-field-detector",
                provider="Impact Observatory, Microsoft, and Esri",
                product="10m Annual Land Use Land Cover 9-class V1",
                version=str(config.detector_landcover_year),
                acquisition_date=f"{config.detector_landcover_year}-01-01",
                resolution_m=10,
                url=io_href,
                artifact=detector_paths["field"],
                license_name="Creative Commons Attribution 4.0",
                terms_url=IO_LULC_TERMS,
                attribution="Impact Observatory, Microsoft, and Esri 10m Annual LULC",
                tile_ids=[io_item_id],
            ),
        }
        terrain = _record(
            source_id=f"{site_id}-3dep",
            provider="U.S. Geological Survey",
            product="3D Elevation Program seamless DEM",
            version=f"service snapshot {ACCESS_DATE}",
            acquisition_date=ACCESS_DATE,
            resolution_m=10,
            url=THREE_DEP_SERVICE,
            artifact=dem,
            license_name="U.S. federal public-domain data",
            terms_url=THREE_DEP_TERMS,
            attribution="U.S. Geological Survey 3D Elevation Program",
        )
        source_manifest = SourceManifest(
            site_id=site_id,
            imagery=imagery_record,
            feature_sources=cast(Any, feature_sources),
            detector_sources=cast(Any, detector_sources),
            terrain=terrain,
            flight_source_sha256=(
                sha256_file(flight_source_path)
                if flight_source_path is not None and flight_source_path.is_file()
                else None
            ),
        )
        source_manifest_path = directory / "source_manifest.json"
        write_json(source_manifest_path, source_manifest.model_dump(mode="json"))
        label_date = f"{cdl_year}-07-01" if seed.target_class == "field" else "2025-01-01"
        site = SiteSpec(
            site_id=site_id,
            group=seed.group,
            target_class=seed.target_class,
            case_type=seed.case_type,
            longitude=seed.longitude,
            latitude=seed.latitude,
            imagery_path=imagery,
            primary_mask_paths=cast(Any, primary),
            secondary_mask_paths=cast(Any, secondary),
            detector_score_paths=cast(Any, detector_paths),
            dem_path=dem,
            source_manifest_path=source_manifest_path,
            source_tile_ids=naip_ids,
            feature_ids=sorted(set(feature_ids[seed.target_class])),
            imagery_date=imagery_date,
            label_date=label_date,
            native_resolution_m=grid.resolution_m,
        )
        atomic_write_text(site_path, yaml.safe_dump(site.model_dump(mode="json"), sort_keys=False))
        write_json(
            directory / "acquisition.json",
            {
                "schema_version": "4.0.0",
                "candidate": seed.model_dump(mode="json"),
                "grid": {
                    "crs": grid.crs,
                    "bounds": grid.bounds,
                    "width": grid.width,
                    "height": grid.height,
                    "resolution_m": grid.resolution_m,
                },
                "naip_year": naip_year,
                "naip_items": naip_ids,
                "completed_at_utc": datetime.now(UTC).isoformat(),
            },
        )
        atomic_write_text(directory / "COMPLETE", "CanyonBench-Trace source site complete\n")
        return site
    finally:
        if owns_client:
            active.close()


def acquire_candidates(
    candidates: Sequence[CandidateSeed],
    config: SourceAcquisitionConfig,
    source_root: Path,
    output_manifest: Path,
    report_path: Path,
    *,
    flight_source_path: Path | None = None,
    start: int = 0,
    limit: int | None = None,
    continue_on_error: bool = True,
    progress: Callable[[str], None] | None = None,
) -> list[SiteSpec]:
    """Acquire a slice of the candidate pool, recording every failure.

    Candidates ``start`` to ``start + limit`` are acquired in order with
    ``acquire_candidate``; completed sites are skipped, so the call resumes. A
    JSON progress report with every failure is rewritten at ``report_path``
    after each candidate. Finally, ``output_manifest`` is rewritten with every
    valid ``site.yaml`` under ``source_root``, including sites from earlier runs.

    Args:
        progress: Optional callback that receives one status line per event.
        continue_on_error: Record a failure and move on; when ``False``, re-raise.

    Returns:
        The sites acquired or resumed in this call.
    """

    selected = list(candidates[start : None if limit is None else start + limit])
    sites: list[SiteSpec] = []
    failures: list[dict[str, str]] = []
    with _http_client() as client:
        for index, candidate in enumerate(selected, start=start + 1):
            if progress is not None:
                progress(
                    f"[{index}/{start + len(selected)}] acquiring "
                    f"{candidate.candidate_id} ({candidate.group}/"
                    f"{candidate.target_class}/{candidate.case_type})"
                )
            try:
                site = acquire_candidate(
                    candidate,
                    config,
                    source_root,
                    flight_source_path=flight_source_path,
                    client=client,
                )
                sites.append(site)
                if progress is not None:
                    progress(f"[{index}/{start + len(selected)}] complete: {site.site_id}")
            except BaseException as exc:
                failures.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                if progress is not None:
                    progress(
                        f"[{index}/{start + len(selected)}] failed: "
                        f"{candidate.candidate_id}: {type(exc).__name__}: {exc}"
                    )
                if not continue_on_error:
                    raise
            write_json(
                report_path,
                {
                    "schema_version": "4.0.0",
                    "requested": len(selected),
                    "processed": index - start,
                    "completed": len(sites),
                    "failed": len(failures),
                    "failures": failures,
                },
            )
    existing: list[SiteSpec] = []
    for path in sorted(source_root.glob("site_*/site.yaml")):
        try:
            existing.append(_site_from_yaml(path))
        except ValueError:
            continue
    atomic_write_text(
        output_manifest,
        yaml.safe_dump(
            {"sites": [site.model_dump(mode="json") for site in existing]},
            sort_keys=False,
        ),
    )
    return sites
