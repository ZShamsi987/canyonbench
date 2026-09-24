# Data sources

Every label in CanyonBench-Trace is a projected mask from public map data, and
every pixel comes from public orthoimagery. This page lists the sources, how
they are acquired and aligned, how they are recorded, and the terms under which
they can be redistributed.

- [Sources by layer](#sources-by-layer)
- [Licences and attribution](#licences-and-attribution)
- [Acquisition](#acquisition)
- [Site bundle layout](#site-bundle-layout)
- [Preparing sources by hand](#preparing-sources-by-hand)
- [Real-flight calibration](#real-flight-calibration)

## Sources by layer

For every site the acquisition step materializes an aligned source bundle on a
2 m grid in the site's UTM zone. Every class gets a primary and a secondary
mask, whatever the site's target class, so consensus can be checked for all
three.

| Layer | Source | Service used |
|---|---|---|
| Imagery | USDA National Agriculture Imagery Program (NAIP), the first of 2023, 2022, 2021 that fully covers the site | Item discovery through the Microsoft Planetary Computer STAC API; pixels exported from the USGS NAIP ImageServer (or mosaicked from Planetary Computer COGs when `CANYONBENCH_NAIP_COG_FALLBACK` is set) |
| Water, primary | USGS National Hydrography Dataset (NHD) | The National Map hydrography MapServer |
| Water, secondary | Census TIGER/Line hydrography | TIGERweb Hydro MapServer |
| Road, primary | Census TIGER/Line primary and secondary roads | TIGERweb Transportation MapServer |
| Road, secondary | OpenStreetMap ways tagged `highway` = motorway, trunk, primary, or secondary | Overpass API |
| Field, primary | USDA NASS Cropland Data Layer (CDL), cultivated class codes, for the NAIP year | CropScape, or windows of locally cached national archives |
| Field, secondary | USGS Annual NLCD land cover, class 82 (cultivated crops), for the NAIP year | USGS EROS web coverage service |
| Detector, water and field | Impact Observatory 10 m land use/land cover (9-class), water and crops classes | Planetary Computer |
| Detector, road | USGS Annual NLCD impervious descriptor, road classes | USGS EROS web coverage service |
| Terrain | USGS 3D Elevation Program (3DEP) | The National Map elevation ImageServer |

The primary and secondary sources for each class come from different agencies
or communities, so that agreement between them (gate G2) is evidence rather than
self-confirmation. For fields, G2 uses the CDL mask alone and records the NLCD
comparison: the 30 m general land-cover class is not specific enough to veto
the crop-specific CDL.

The cultivated CDL codes are fixed in `CULTIVATED_CDL_CODES`
(`src/canyonbench/trace/acquisition.py`). Water positives exclude NHD feature
types that are hydrographic but not open water: Playa, Wash, Swamp/Marsh,
Inundation Area, and Ice Mass.

## Licences and attribution

The acquisition code writes each product's provider, product name, version or
year, acquisition date, native resolution, service URL, terms URL, tile IDs,
feature IDs, and SHA-256 into the site's `source_manifest.json`. The terms
recorded there are the authority for any redistribution decision.

| Source | Licence recorded | Attribution recorded |
|---|---|---|
| NAIP | U.S. federal public-domain data | USDA Farm Service Agency National Agriculture Imagery Program |
| NHD | U.S. federal public-domain data | U.S. Geological Survey 3D Hydrography Program |
| TIGER/Line (roads and hydrography) | U.S. federal public-domain data | U.S. Census Bureau TIGER/Line |
| OpenStreetMap | Open Data Commons Open Database License 1.0 | © OpenStreetMap contributors |
| CDL | U.S. federal public-domain data | USDA NASS Cropland Data Layer |
| Annual NLCD land cover and impervious descriptor | CC0 1.0 / no restrictions | U.S. Geological Survey Annual NLCD |
| Impact Observatory LULC | Creative Commons Attribution 4.0 | Impact Observatory, Microsoft, and Esri 10m Annual LULC |
| 3DEP | U.S. federal public-domain data | U.S. Geological Survey 3D Elevation Program |

Federal public-domain products need no permission, but the project keeps the
agency and product acknowledgment for each. A release that includes rasterized
OpenStreetMap masks must carry the ODbL attribution and extraction date, and
databases derived from OpenStreetMap are share-alike under the ODbL. Do not
publish a raster only because the code can process it: if a product's terms
restrict redistribution, release the generator, the coordinates the terms allow,
and the hashes instead of the pixels.

## Acquisition

`trace discover-sites` draws candidate site centres from the frozen regions in
[configs/trace_sources.yaml](../configs/trace_sources.yaml). It uses
low-resolution land-cover and vector queries to find candidates for each
group, class, and case, and caches what it reads (`--cache-dir`).
`trace acquire-sources` then materializes the source bundle for each candidate.

Acquisition is designed to be restartable and storage-bounded:

- It fetches one bounded window per site (a 25 km square on a 2 m grid), never
  a statewide mosaic.
- Every artifact is written atomically, and a site's `COMPLETE` marker is
  written only after the full bundle and its provenance record succeed. A rerun
  skips complete sites.
- `--start` and `--limit` select a slice of the candidate list, so acquisition
  can be chunked or parallelized, and `trace merge-sites` combines per-chunk
  manifests. An empty slice performs no network work and only rebuilds the
  prepared manifest from the complete bundles on disk.
- `--flight-source` freezes the checksum of the WORLD10 flight log into every
  source manifest.

The per-site CropScape service was unreliable during acquisition (HTTP 503 and
TLS timeouts for days at a time). `scripts/cluster/cache_cdl_archives.sh` caches
the official national CDL archives for the registered years once; with
`CANYONBENCH_CDL_CACHE_DIR` set, acquisition windows those archives locally.

Field negatives require that no cultivated pixel fall inside the largest camera
footprint, which almost no non-barren land satisfies. The search tooling for
them (`scripts/cluster/recover_field_negatives.sh` and the pre-filters it calls)
and what it found are described in
[field-negative-feasibility.md](field-negative-feasibility.md).

## Site bundle layout

```text
$CANYONBENCH_DATA/
  sources/site_0001/
    imagery.tif
    water_primary.tif      water_secondary.tif
    road_primary.tif       road_secondary.tif
    field_primary.tif      field_secondary.tif
    water_detector_score.tif
    road_detector_score.tif
    field_detector_score.tif
    dem.tif
    source_manifest.json
    COMPLETE
  manifests/               candidates, prepared candidates, sites.yaml
  generated/               rendered views (trace build)
  runs/  results/  reports/  releases/
```

Every layer of a site shares one CRS (the site's UTM zone), affine transform,
bounds, width, and height. The WGS84 longitude and latitude in `sites.yaml`
locate the camera centre; the renderer transforms them into the raster CRS. A
reported release is invalid if any source hash or date changes after
generation: each view manifest repeats the hash of its site's source manifest.

## Preparing sources by hand

Sources can also be prepared outside the acquisition step, provided they end on
the imagery grid:

```bash
canyonbench trace rasterize-geojson water.geojson imagery.tif water_primary.tif
canyonbench trace align-raster secondary-water.tif imagery.tif water_secondary.tif
canyonbench trace align-raster dem.tif imagery.tif dem.tif --continuous
```

GeoJSON must already be in the imagery CRS; the tool does not guess a missing
CRS. Masks must be binary. Every positive site needs a detector score layer for
its target class, because G4 cannot be evaluated without it.

## Real-flight calibration

The WORLD10 balloon flight is not a source of labels. Its frames are used only
to measure the image-quality statistics from which the degraded views are
sampled.

The flight data has known defects, and the calibration accounts for each:

- The log contains several reset sessions; only the recovered operational run is
  used.
- The camera's date and time are wrong and are never used as calendar truth.
  The verified clip order and a single audited video-to-flight offset are used
  instead.
- The logged speed and vertical-velocity channels are constant zero, so drift is
  derived from successive GPS positions. Heading is unvalidated, and the
  spectral and thermal channels are excluded.

`trace calibrate-quality FRAMES_DIR OUTPUT.json` measures a directory of frames.
`scripts/recalibrate_flight_quality.py` rebuilds the frozen calibration
directly from the audited clip list: it selects exactly 377 usable
Launching/Floating clips in order, extracts one uncropped midpoint frame at a
time with ffmpeg, measures it, and discards it, so no footage or frames are
retained. It writes `flight-quality.json` and `flight-quality-provenance.json`,
which records the clip order and every frame hash.
