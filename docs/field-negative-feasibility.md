# Field-negative feasibility: a negative result

The registered rule for a field-negative site turns out to be satisfiable
almost only on barren ground. This page records the measurements behind that
finding (made in August 2026), the region added to the cross-biome group
because of it, and the consequence for interpreting the field class. The region
amendment is in [configs/trace_sources.yaml](../configs/trace_sources.yaml)
(`utah_west_desert`).

## The rule being measured

A field negative is admissible only when no cultivated pixel falls inside the
buffered maximum camera footprint. `evaluate_site` zeroes every mask outside
that footprint before gate G2 tests for absence, so the decision covers
`negative_screen_half_extent_m` (10,100 m) plus the 30 m safety buffer: a
10,130 m half extent, a square of about 408 km².

Every figure below applies the frozen `CULTIVATED_CDL_CODES` to the USDA
Cropland Data Layer class raster over exactly that square, with candidate
centres on a 4-5 km lattice. Where a cached regional raster was available,
centres were first required to be clear of Annual NLCD class 82 (cultivated
crops).

## Result 1: the original cross-biome regions cannot supply the quota

| Regions | CDL-clear centres |
|---|---|
| Nevada Great Basin, Wyoming High Plains, and Nebraska Plains, combined | 1 of 1,765 |

The cross-biome group needs eight field sites, four of them negatives
(`per_class: 8` in `configs/trace.yaml`). One clear centre can supply at most
one.

## Result 2: the rule is not satisfiable outside barren terrain

| Terrain probed | CDL-clear centres |
|---|---|
| Barren playa (Death Valley, control) | 52 of 100 |
| Salt flat (Great Salt Lake Desert, control) | 23 of 100 |
| Chihuahuan desert mountains (Big Bend) | 9 of 1,009 |
| Cold montane conifer (Sierra Nevada) | 3 of 960 |
| Pacific montane conifer (Cascades) | 1 of 880 |
| Cold montane wilderness (Northern Rockies) | 0 of 1,440 |
| Humid temperate broadleaf forest (Appalachians) | 0 of 1,200 |
| Northern hardwood and boreal transition (Adirondacks) | 0 of 676 |

The CDL scatters hay and pasture codes through rangeland and even designated
wilderness, and a single 30 m pixel disqualifies the whole 408 km² square.
Forested and montane regions therefore cannot supply field negatives at any
pool size.

**Consequence.** Field negatives are confined to barren terrain in every group,
not only in the cross-biome group. Barrenness is confounded with the
field-negative label, so a model can answer the field question from ground
texture without using field evidence. The intervention measures are designed
to detect exactly that, and the paper reports the confound as a limitation of
the field class.

## Result 3: the adopted region

`utah_west_desert` spans the Bonneville, Great Salt Lake, and Sevier deserts:

| Measure | Value |
|---|---|
| CDL-clear centres | 217 of 2,469 |
| Mutually separated by 22 km | 14 (four negatives are needed) |
| NAIP coverage | 2021, which pairs with CDL 2021 for exact G1 date alignment |
| Annual NLCD confirmation | 6 of the first 10 centres confirmed clear; the other 4 returned USGS service errors, not rejections |

It overlaps neither `mojave_dryland` (already a `regional_ood` region) nor
`nevada_great_basin`, and it is a genuine biome shift from the Colorado Plateau
corridor: cold, internally drained salt playa in the Central Basin and Range.

The fourteen separated centres found by the probe lattice (longitude,
latitude), for cross-checking whatever the registered discovery process
selects:

```text
-113.17 39.46   -113.45 40.06   -113.65 40.22   -113.37 40.26
-113.73 40.42   -113.45 40.46   -113.89 40.58   -113.61 40.62
-113.29 40.66   -113.69 40.82   -113.41 40.86   -113.57 41.02
-112.45 41.02   -112.93 41.34
```

## Why this was not found earlier

The authoritative screen
([scripts/cluster/screen_field_negatives.py](../scripts/cluster/screen_field_negatives.py))
costs one CropScape request or one national-archive window per candidate. The
CropScape service was returning HTTP 503, and reading whole archives exceeded the
login node's memory limit, so the pipeline could vet a few dozen candidates a
day against a need for several hundred. Three expanded pools each returned no
valid negatives, which was read as bad luck rather than as the measurement it
was.

[scripts/cluster/prefilter_field_negatives.py](../scripts/cluster/prefilter_field_negatives.py)
removed that constraint. It applies the same frozen codes to the CDL class
raster served as cloud-optimized GeoTIFFs on Microsoft Planetary Computer, with
one windowed range read per candidate: forty candidates take 10.7 s in total,
against about 22 s each for the authoritative screen. That is what made the
sweeps above, about 8,000 candidates, affordable. The pre-filter's CDL ends at
2021, so it only shortlists candidates; the authoritative screen still vets
every seed against the CDL year acquisition will use.
`scripts/cluster/recover_field_negatives.sh` chains discovery, the pre-filter,
the authoritative screen, and acquisition.
