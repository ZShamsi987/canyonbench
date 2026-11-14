# The benchmark

CanyonBench-Trace asks a vision-language model whether a feature (surface
water, a major road, or a cultivated field) is visibly present in an aerial
view, how confident it is, and which grid cells hold its evidence. Every view is
rendered from orthoimagery through a virtual camera, so the camera geometry,
the feature's apparent width, and the exact pixels it occupies are known. The
evidence can then be thinned by raising the camera, removed exactly where the
map puts it, or replaced, and the answer checked against what changed.

- [The virtual camera](#the-virtual-camera)
- [Feature classes](#feature-classes)
- [Gates G1-G4](#gates-g1-g4)
- [Site groups and quotas](#site-groups-and-quotas)
- [Splits](#splits)
- [Views and degradations](#views-and-degradations)
- [Apparent width and the sub-pixel band](#apparent-width-and-the-sub-pixel-band)
- [Interventions and matched controls](#interventions-and-matched-controls)
- [Relief displacement](#relief-displacement)

All parameters below come from [configs/trace.yaml](../configs/trace.yaml) and
[configs/trace_sources.yaml](../configs/trace_sources.yaml) unless stated
otherwise.

## The virtual camera

A camera at altitude $h$ above ground with horizontal field of view
$\theta = 40^\circ$ and a sensor $W = 1024$ pixels wide has footprint width
$G(h)$ and ground sample distance (GSD):

$$G(h) = 2h\tan(\theta/2), \qquad \mathrm{GSD}(h) = \frac{G(h)}{W} = \frac{2h\tan(\theta/2)}{W}.$$

GSD is linear in altitude. The benchmark renders four altitudes in two
geometries, nadir and oblique (20 degree pitch):

| Altitude AGL | Nadir footprint | GSD at the 1024 px render | GSD at the 768 px model input |
|---:|---:|---:|---:|
| 3 km | 2.18 km | 2.13 m/px | 2.84 m/px |
| 8 km | 5.82 km | 5.69 m/px | 7.58 m/px |
| 16 km | 11.65 km | 11.37 m/px | 15.17 m/px |
| 24 km | 17.47 km | 17.06 m/px | 22.75 m/px |

Oblique views are coarser than nadir at the same altitude, and the far edge of
the 24 km oblique footprint is about 20.2 km wide.

A view is three deterministic operations on a NAIP orthophoto: crop the
footprint, resample to the view's GSD, and, for oblique views, apply one planar
homography. Source imagery is first resampled to a 2 m working grid, finer
than the finest view GSD (2.13 m/px), so every altitude is a downsample of the
same grid and no detail is invented. Each site's source package covers 25 km
(a 12.5 km half extent) so the largest oblique footprint fits.

The feature masks are rasterized onto the same grid and pushed through the
identical transform with nearest-neighbour resampling, and depth (from 3DEP)
with linear resampling. Image and masks are therefore aligned by construction.
They still inherit any registration error between the map sources and the
imagery, which gate G2 and the human audit measure.

Models receive each render resized so its longer side is 768 px
(`image_max_side` in the run config), which coarsens every GSD by 4/3.

## Feature classes

Each site targets one class, and every site carries a primary and a secondary
mask for all three classes:

| Class | Meaning | Primary mask | Secondary mask |
|---|---|---|---|
| `water` | Mapped surface water | USGS National Hydrography Dataset | Census TIGER/Line hydrography |
| `road` | Major roads only | Census TIGER/Line primary and secondary roads | OpenStreetMap motorway, trunk, primary, and secondary ways |
| `field` | Actively cultivated cropland | USDA Cropland Data Layer cultivated classes | Annual NLCD class 82 (cultivated crops) |

Local streets, farm tracks, dirt roads, playas, washes, marshes, and pasture are
deliberately outside the classes. Sources, licences, and acquisition are
described in [data-sources.md](data-sources.md).

## Gates G1-G4

Four automatic gates admit a candidate site. They are evaluated on the 2 m
source grid, restricted to the largest camera footprint (the 24 km views), and
every pass or fail value is stored. No gate can create a positive label.

| Gate | Test | Registered thresholds |
|---|---|---|
| G1 time alignment | The imagery date and the label date are close enough. | 1826 days (five years) for water and roads; 550 days for fields. |
| G2 cross-source consensus | Positives: the primary and secondary masks agree. Negatives: both sources are empty across the footprint plus a safety buffer. | Each mask covers at least 50% of the other within 12 m. Negatives are dilated by 30 m before the emptiness test. Field positives use the CDL mask alone, with NLCD recorded as a comparison rather than a veto. |
| G3 resolvability | The target is resolvable at the source grid, or the site is a negative. | At least one connected component of 4 px or more; median width at least 1.0 px (2.0 px for roads); interior reach at least 2.0 px from every frame border; local contrast at least 0.03; occlusion at most 25%. |
| G4 exclusion detector | An independent land-cover layer sees the target. | Mean detector score over the target mask at least 0.25. A detector can only remove a candidate. |

G3 uses interior reach (how far the feature penetrates away from every frame
border) rather than closest approach, because a road or river that crosses the
footprint necessarily touches the border while remaining fully resolvable.

The negative test covers a square about 20.2 km on a side (a 10,100 m half
extent, about 408 km²) plus the 30 m buffer. One mapped pixel anywhere in it
disqualifies a negative, which is why field negatives exist almost only on
barren ground ([field-negative-feasibility.md](field-negative-feasibility.md)).

`trace gate-ablations` reruns selection under the registered variants: single
source instead of consensus, relaxed date alignment, a 3 px instead of 2 px road
gate, and the detector disabled.

## Site groups and quotas

The main set has 120 sites in three geographic groups, with an equal number of
sites per class in each group:

| Group | Regions | Sites per class | Sites |
|---|---|---:|---:|
| `flight_corridor` | The WORLD10 balloon flight's near field: Marble Canyon, Glen Canyon, Page, and Lake Powell | 20 | 60 |
| `regional_ood` | Sonoran, Rio Grande (Chihuahuan), and Mojave drylands | 12 | 36 |
| `cross_biome` | Iowa agriculture, Louisiana wetland, Nebraska plains, Wyoming high plains, Nevada Great Basin, and the Utah West Desert | 8 | 24 |

Within each group and class, sites are split evenly between positives and
negatives, with two recorded exceptions where the registered rules leave too few
admissible positives:

- Flight-corridor roads: 6 positive and 14 negative. TIGER has only six named
  US highways across the whole corridor. At the 22 km separation they support
  ten road-positive candidates, seven of which pass G1-G4, and the split
  constraints below leave room for six.
- Cross-biome water: 3 positive and 5 negative. Cross-biome water fails G3 on
  local contrast rather than size: of 62 acquired candidates, one clears 0.03.

The result is 55 positive and 65 negative sites, or 550 positive and 650
negative views. Water positives exclude NHD feature types that are not open
surface water (Playa, Wash, Swamp/Marsh, Inundation Area, and Ice Mass).

`trace discover-sites` draws a deterministic, quota-balanced candidate pool
(230 candidates in the frozen pool, later extended), and `trace select-sites`
gates them and freezes the cohort.

## Splits

Splits are assigned per site, so every render, degradation, and intervention of
a site shares its split. `trace select-sites` chooses the cohort and the splits
together as one integer program: it fills every group/class/case quota, gives
each geographic group a 20/20/60 development/validation/test allocation, and
forces conflicting sites into the same split. Two sites conflict when their
centres are less than 22 km apart (the largest oblique footprint is about
20.2 km wide) or when they share a source tile or a mapped feature. The main
set has 24/24/72 sites, or 240/240/720 views. Because nearby sites are allowed
in the same split, the 120 sites form 64 independent clusters at the 22 km
threshold, which matters for the statistics
([evaluation.md](evaluation.md#statistics)).

The split is enforced at the group level rather than within every stratum:
requiring every (group, class, case) cell in all three splits is infeasible once
conflicting sites must stay together. `trace validate` rejects any source tile,
feature ID, rounded coordinate, or overlapping footprint shared across splits.

The development split is the only one used to tune anything (the CAVE
thresholds). The test split is reserved and is released only as hashes
([releasing.md](releasing.md)).

## Views and degradations

Each site is rendered at 4 altitudes in 2 geometries: 120 × 4 × 2 = 960 clean
views. A further 240 views are degraded copies of clean views, each with exactly
one degradation, for 1,200 views in total. View directories are named
`view_a<altitude>km_<geometry>` (for example `view_a24km_oblique`), and degraded
copies add `_degraded`.

Degradation parameters are sampled from quantiles measured on 377 frames of the
WORLD10 high-altitude balloon flight (float near 21.8 km above ground). The
measured statistics are sharpness (Laplacian variance), dark-channel mean
(haze), mean luminance, bright and dark clipping fractions, saturation, contrast
standard deviation, JPEG blockiness, and horizon frequency. The 240 degraded
views comprise blur (45), saturation (42), exposure (40), JPEG (40), haze (37),
and contrast (36). Each records the SHA-256 of the flight frame whose statistics
it was drawn from.

Each view bundle holds `rgb.png`, the projected masks for every class, the
camera record, depth where a DEM exists, the gate record, derived geometry
(`derived.json`: widths, contrast, grid occupancy), interventions, and a view
manifest with hashes.

## Apparent width and the sub-pixel band

A feature of ground width $w_\text{true}$ has apparent width

$$w_\text{app} = \frac{w_\text{true}}{\mathrm{GSD}}.$$

Below one pixel the feature is no longer resolved: its contrast mixes into
neighbouring pixels. A view is in the **sub-pixel band** for its target class
when $w_\text{app} < 1$; it is *marginal* when $1 \le w_\text{app} < 2$ and
*resolved* when $w_\text{app} \ge 2$.

Combining the two equations, a feature of width $w$ is sub-pixel above the
altitude $h^\star = wW / (2\tan(\theta/2))$. For a 13.5 m road that is 19.0 km
at the 1024 px render and 14.2 km at the 768 px model input, so the model's
input resolution sets the limit.

**Measuring the width.** The rendered mask cannot give the width. The estimator
$\hat w = \operatorname{median}_{p \in M} 2\,d(p)$, with $d$ the Euclidean
distance transform of the binary mask, returns at least 2 px for any non-empty
mask, because a binary raster has no sub-pixel representation. The benchmark
therefore applies the estimator to the 2 m source mask, converts it to metres,
and projects it through each view's GSD. Medians over sites are 11.6 m for
roads, 119.8 m for water, and 51.2 m for fields. The estimator reads wide
features low (a 16 m rasterized line reads 10-12 m), so these are nominal
widths. Measured by hand on 0.6 m NAIP imagery, the road segments are mostly
paved highways and streets 10-21 m wide (median 13.5 m). How the 2 px floor was
found is recorded in [corrections.md](corrections.md).

**Band occupancy.** Over the 550 positive views, using each site's width
estimate:

| Altitude | GSD | Sub-pixel ($w_\text{app} < 1$) | Marginal ($1 \le w_\text{app} < 2$) | Resolved ($w_\text{app} \ge 2$) |
|---:|---:|---:|---:|---:|
| 3 km | 2.13 m/px | 0 (0.0%) | 0 (0.0%) | 134 (100.0%) |
| 8 km | 5.69 m/px | 0 (0.0%) | 20 (14.8%) | 115 (85.2%) |
| 16 km | 11.37 m/px | 23 (16.3%) | 19 (13.5%) | 99 (70.2%) |
| 24 km | 17.06 m/px | 40 (28.6%) | 6 (4.3%) | 94 (67.1%) |

All 63 band views are road views, from 16 sites. At the 768 px input a
13.5 m road is 0.59 px wide at 24 km, so bands computed on the render are
conservative.

**Unresolved is not undetectable.** A sub-pixel line still shifts each pixel it
crosses by its contrast times the fraction it covers. A location-informed
matched filter pools the road's mean contrast along a 350 px segment of the
mapped road against a reference ring 5-10 px away, and compares it with a null
of 200 random translations of the same segment; it reports a road as detectable
when $|z| > 3$. The filter still detects the road in 26 of the 40 views at
24 km. A "yes" on a detectable sub-pixel road is therefore correct, so the
benchmark asks whether answers change as the evidence thins, and what they rest
on once it is gone. The matched filter is implemented with the follow-up
experiments in `experiments/`.

**The registered extinction band.** The preregistration defines a stricter
band, called *extinction* in the code and configs: sub-pixel width, local
contrast below 0.03, a negative independent detector, and human confirmation.
All 63 sub-pixel views keep local contrast above 0.03 (minimum 0.0322, median
0.0813), so that four-criterion band is empty, and results are reported for the
geometric criterion alone.

## Interventions and matched controls

`trace build` writes, for each eligible positive view, a sequence of edits that
suppress the target and the same edits applied to a matched irrelevant region
(the distractor):

| Operator | Name | Edit |
|---|---|---|
| O1 | `blur` | Local Gaussian blur |
| O2 | `texture` | Replacement with matched background texture |
| O3 | `frequency` | Removal of the region's high-frequency content |
| O4 | `inpaint` | Inpainting (secondary; reported separately) |

Each operator is applied at 25%, 50%, 75%, and 100% of the target mask
(highest-contrast pixels first) and blended through a 5 px Gaussian feather
($\sigma = 2.5$ px). The distractor is chosen from 256 random candidate regions
to match the target on area, texture energy, edge density, brightness, centre
distance, boundary complexity, and mean depth, with a maximum standardized mean
difference of 0.25. About 34% of views cannot host a balanced distractor; those
are recorded in `interventions/unmatched.json` rather than dropped silently.

At query time the runner adds edits built from each model's own answer: deleting
the cells it cited (strongest first), keeping only those cells, and deleting as
many random cells. The resulting sequences S1-S5 and their scores are defined
in [evaluation.md](evaluation.md#causal-scores).

**Verified removal.** The feathered operators leave most of a one- or two-pixel
line in place: on such a line the blend weight peaks at about 0.16-0.32. The
follow-up experiments therefore remove the mapped road without feathering: the
road mask is dilated by 1 or 3 px, filled by Telea inpainting (radius 5), and
given back high-frequency texture copied from a nearby off-road offset. Every
pixel in the region is replaced. A control applies the same edit to the 1 px
region translated off the road. Removal is verified with the matched filter
above: with the 3 px dilation the road becomes undetectable in 155 of 160 road
views, while the control leaves detection unchanged.

## Relief displacement

The source imagery is orthorectified, so a rendered oblique view omits the
relief displacement a real camera would record. The gap is computed per view as
$d = r \cdot \Delta h / H$ and written to the view manifest, then aggregated by
`trace fidelity-report`. It corrupts no label, because image and masks share
the transform. `dataset.inject_relief_displacement` can add a first-order DEM
displacement that applies one shared sampling grid to the image and every
mask; it is off in the frozen configuration and requires a DEM for every site.
