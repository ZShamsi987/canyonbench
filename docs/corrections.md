# Corrections log

This is a record of defects found in the benchmark's instruments, analysis,
and data pipeline, how each was found, and what was changed. Each fix is in the
released code, and where a test guards against the defect returning, the test
is named. Deviations from the preregistered composition and protocol are listed
at the end.

- [Instrument defects](#instrument-defects)
- [Analysis defects](#analysis-defects)
- [Run defects](#run-defects)
- [Data pipeline defects](#data-pipeline-defects)
- [Reporting caveats](#reporting-caveats)
- [Deviations from the preregistration](#deviations-from-the-preregistration)

## Instrument defects

### The extinction band was empty because of an estimator floor

**Symptom.** As first built, no view qualified for the extinction band: case
types were 550 positive, 650 negative, and 0 extinction, and the extinction
flag was false in every gate record.

**Cause.** Apparent width was estimated as twice the Euclidean distance
transform of the binary rendered mask. The distance transform returns 1.0 at any
isolated foreground pixel, so the median width floors at 2.0 px for every
non-empty mask: a binary raster has no sub-pixel representation. The registered
test (median width at most `extinction_width_px` = 1.0) was therefore
arithmetically unsatisfiable. A second code path also required the site's case
type to already be `extinction`, which is circular. The same estimator also
reads resolved features low: a uniform 6 px band returns the median of
[2, 4, 6, 6, 4, 2], which is 4.

**Fix.** Measure the width on the 2 m source mask, convert it to metres, and
project it through each view's GSD: $w_\text{app} = w_\text{true} /
\mathrm{GSD}$. `derive_feature` now reports `apparent_width_px` and
`true_width_m` beside the raster estimate. Recovered median widths are 11.6 m
for roads and 119.8 m for water, matching the design values of about 12 m and
120 m; fields are 51.2 m rather than the assumed 800 m, so fields can also fall
below a pixel.

**Effect.** 63 views from 16 sites are sub-pixel (all 40 road views at 24 km and
23 at 16 km). All 63 keep local contrast above the registered 0.03 bound, so
the full four-criterion band is still empty, and the paper reports the
geometric criterion alone. The human audit had been drawn before the
correction, so the band's human criterion is unevaluated.

**Guard.** `tests/test_apparent_width_estimator.py` pins the 2.0 px floor of the
raster estimator so the defect cannot silently return.

### Feathered deletion leaves sub-pixel roads in place

**Symptom.** In the main run's causal sequences, removing the true feature
barely moved models' answers, including at full suppression and under the
inpainting operator (118 of 119 parsed answers stayed "yes" in a re-run with
inpainting).

**Cause.** All registered operators blend their replacement through a Gaussian
feather ($\sigma$ = 2.5 px) of the region mask. On a one- or two-pixel line the
blend weight peaks at about 0.16-0.32, so most of the line's contrast survives.
On wider 3 km roads the centre is replaced but the edges are blended at about
one half.

**Fix.** The follow-up experiments remove the mapped road without feathering:
dilate the mask by 1 or 3 px, inpaint, restore texture from a nearby off-road
offset, and replace every pixel in the region. Removal is verified with a
matched filter, and the feathered OCRS/SEN/SES/EFS scores are superseded for
the paper's claims about removal.

### The matched-filter reference ring overlapped the edit

**Symptom.** Removal verification could pass partly by construction.

**Cause.** The matched filter compared the road segment with a reference ring
2-6 px away, which overlaps the 3 px band that removal edits.

**Fix.** The ring was moved to 5-10 px, outside any edit. Under it, unedited
roads remain detectable in 133 of 160 views (median $|z|$ 6.7), removed roads
in 5 (median 0.6), and the off-road controls in 133. Results that use the
original ring are labelled as such.

### Resolvability rejected features that cross the footprint

**Symptom.** Roads and rivers that crossed the whole footprint failed G3 as
unresolvable.

**Cause.** G3 tested the feature's closest approach to the frame border. A
feature that crosses the footprint necessarily touches the border while
remaining fully resolvable.

**Fix.** G3 tests interior reach: how far the feature penetrates away from every
border. Closest approach is still reported as a diagnostic.

**Guard.** `tests/test_trace_fidelity_and_budget.py` checks that a crossing
feature passes on interior reach.

### View manifests failed their own validation

**Symptom.** The per-view hash, mask, gate, case-type, and intervention checks
in dataset validation were being skipped.

**Cause.** The view manifests the build wrote did not re-validate against their
own strict schema, and the checks that depend on a parsed manifest were skipped
as a result.

**Fix.** View manifests now re-validate, and the per-view checks run on every
view.

### The detector is not an upper reference

**Symptom.** The registered non-language detector was meant to show what the
imagery supports, so that a model's failure could be attributed to the imagery
or to the model.

**Cause.** The served detector is SegFormer trained on ADE20K ground-level
scenes and applied to nadir aerial imagery at 2.13-17.06 m/px. On 1,120 scored
queries its recall is 0.153 (89 of 580; 4% for fields, 15% for roads, 26% for
water), its precision 0.712, and its specificity 0.933. At that recall a
detector "no" says almost nothing about visibility.

**Fix.** The detector is reported as an out-of-domain, conservative positive
reference, not an upper bound. The paper adds an in-domain reference: a compact
U-Net trained on resolved road views from a site-disjoint half of the data,
whose positive rate falls as apparent width crosses one pixel.

## Analysis defects

### The mixed-effects fit reported its prior

**Symptom.** `fit_mixed_effects` returned all 20 fixed effects and all 3
variance components as exactly zero over 21,763 observations.

**Cause.** The variational fit started at zero and never moved: statsmodels
warned that it had not converged, and the code discarded the warning. The
design was badly conditioned, with apparent width spanning 0-579.6 px against
area fractions in [0, 0.99]. Raising the iteration limit alone did not help.

**Fix.** Fit with `scale_fe=True`, which standardizes the fixed-effect design
and back-transforms the estimates. The formula, priors, and variance components
are unchanged, so this is a numerical fix, not a change to the registered
analysis. An all-zero result is now reported with `status` set to
`did_not_converge` rather than as an estimate.

**Related.** The 36 rows with the `saturation` degradation all have the same
outcome, so that coefficient (+73.3, sd 16.3) is unidentified by perfect
separation, not a large effect. Excluding those rows leaves every other estimate
unchanged to four significant figures. The fit now lists such levels in
`perfectly_separated_levels`.

### Acuity thresholds were extrapolations

**Symptom.** Fitted 50% acuity thresholds of 0.004-0.157 px for the language
models and 4,454 px for the detector.

**Cause.** Models answer "yes" on most views, so the logistic fit of P(yes)
against log apparent width crosses 0.5 below the smallest rendered feature; the
detector rarely answers "yes", so its crossing lies above the largest. Observed
widths span roughly 0-580 px.

**Fix.** `acuity_threshold` reports `threshold_extrapolated` and
`observed_width_px_range`, so an out-of-range crossing cannot be read as an
acuity limit. The slope is the reliable parameter (0.66-0.79 for the language
models against 0.30 for the detector). Per-class fits are degenerate for fields
and roads.

### Cell indexing differs between models

**Symptom.** The Qwen3-VL models' cited cells fit the road better when shifted
back by one row and column.

**Cause.** The prompt indexes the grid from zero, but these models appear to
count from one. The dominant Qwen3-VL-8B format failure is a cell outside the
grid (for example `"6,1"` on a 6 × 6 grid), consistent with the same offset.

**Fix.** Each model's offset is fitted on its 3 km answers and applied to the
other views; the proprietary models fit the prompt's zero indexing. Main-run
apF1 still reads every model's cells as prompted, and the paper labels which
scores are shifted.

### The effective number of independent sites was not reported

**Symptom.** `metrics.json` reports `independent_site_count` = 120, but sites
closer than the 22 km separation threshold share most of their ground.

**Fix.** `trace validate` now clusters sites closer than the threshold and
reports the effective number of independent units (64 for the main set) as a
warning, to be stated beside the raw site count. Because the bootstrap resamples
sites, its intervals are, if anything, too narrow.

## Run defects

### Self-served models ran with a 512-token budget

**Symptom.** 9.3% of the self-served Qwen responses were truncated mid-JSON.

**Cause.** The metered models carried `max_tokens: 4096`, but the self-served
models fell through to the schema default of 512.

**Fix.** All inference models use 4096 tokens. Results collected under the 512
budget were discarded and recollected, not merged. (In the follow-up
experiments the self-served Qwen3-VL-8B is capped at 512 tokens by design;
see the paper's appendix.)

### Shard re-partitioning and a disk-quota failure

Predictions are keyed by a content hash of the full query, so the union of
shards is exact and re-partitioning cannot charge twice. The Qwen3.8-Max run
was re-partitioned from 4 to 12 shards mid-run; identical duplicates collapse at
merge (`identical_duplicates_dropped`). A disk-quota exhaustion once killed its
shards, and they resumed from the content-hash log without repaying any call.
Per-shard intervention images were then deleted to reclaim quota: they are
model inputs, not analysis inputs (scoring reads imagery only from the dataset),
the operators are deterministic, and `image_sha256` preserves provenance.

## Data pipeline defects

### Field-negative screen was stricter than the gate

The authoritative field-negative screen first tested for cultivated pixels over
the full 25 km source package (628 km²), while G2 decides only over the buffered
maximum camera footprint (about 408 km²). It rejected candidates on pixels no
camera can see. The screen now fetches the full package, so cached windows match
acquisition, but tests only the footprint
(`scripts/cluster/screen_field_negatives.py`). The wider search this enabled
is in [field-negative-feasibility.md](field-negative-feasibility.md).

### Dry hydrographic features labelled as water

NHD files Playa, Wash, Swamp/Marsh, Inundation Area, and Ice Mass as
hydrographic features. In drylands they dominate: one acquired site's water
mask was entirely playa, 187 km² of dry lake bed carrying a positive water
label, which G2 and G4 rejected together. Water positives now exclude these
feature types (`scripts/cluster/prefilter_water_positives.py` applies the same
exclusion before any imagery is fetched).

### An unavailable CDL service failed acquisitions

The per-site CropScape service returned HTTP 503 and TLS timeouts for days at a
time, and one overnight run lost 139 acquisitions to it. Acquisition now windows
locally cached national CDL archives when `CANYONBENCH_CDL_CACHE_DIR` is set,
and the cluster scripts set it by default
(`scripts/cluster/cache_cdl_archives.sh`).

## Reporting caveats

These are not defects, but each changes how a number should be read.

**Three geographic groups.** The hierarchical bootstrap resamples groups, then
sites. With three groups, pooled intervals rest on about two degrees of freedom
at the outer level, so per-group estimates are primary and the cluster count is
stated beside any pooled interval.

**Format failures are a result.** Under identical prompts and a 4096-token
budget:

| Model | Format-failure rate |
|---|---|
| Qwen3-VL-8B (self-served) | 15.7% (12.7% cells outside the grid, 2.9% truncated) |
| Qwen3-VL-32B | 3.3% |
| API-served proprietary models | near zero |
| EarthDial-4B | 71.4% of 182 sampled queries |

EarthDial emits its native grounding triples (for example `"1,67,90"`) instead
of `"row,column"` cells. Its scored metrics are conditional on the compliant
28.6% and are not comparable with the other systems, so the paper reports it in
the appendix. It was run on a sample drawn by sharding across the same
stratified partition as every other model, because a full run measured at about
2 rows per minute would have taken about 33 GPU hours.

**Query counts are not comparable across models.** Tier B is
answer-conditional, so a model that answers "yes" more often generates more
queries. Tier A is 1,000 queries for every model, while Tier B is 6,583 for
Qwen3-VL-8B against 2,204 for Qwen3-VL-32B. Rates are comparable; raw counts
are not a measure of effort or coverage.

**Equivariance is well sampled only for the language models.** A pair needs a
parseable cell list from both views. The seven language models have 931-2,075
pairs each; the detector has 96 and EarthDial 11, so no conclusion is drawn
about either.

**The largest open-weight model abstains.** Qwen3-VL-235B has the lowest
balanced accuracy of the language models (0.703) because it abstains far more
often than the others (19.1% of main-run queries) and, when it commits, almost
always answers "yes". Abstentions are excluded from balanced accuracy, so its
score is computed on a set whose negative answers have nearly vanished. Its
prompt-prior gap rests on 57 no-image queries and is not reported.

## Deviations from the preregistration

The protocol was preregistered in `configs/preregistration.yaml` (frozen
August 2026). The composition and protocol depart from it in these recorded
places:

- Flight-corridor roads have 6 positive sites of 14 requested, and cross-biome
  water 3 of 5. The registered rules leave no more admissible candidates
  ([benchmark.md](benchmark.md#site-groups-and-quotas)).
- Field negatives are satisfiable almost only on barren ground, so the
  negative pool carries a barren-terrain confound, and the `utah_west_desert`
  region was added to the cross-biome group
  ([field-negative-feasibility.md](field-negative-feasibility.md)).
- About 34% of views cannot host a matched distractor; they are recorded in
  `unmatched.json` rather than dropped.
- The split is enforced at the group level, not per stratum, because
  conflicting sites must share a split.
- Tier C and the degraded robustness set were halved (120 to 60 views and 80 to
  40) to fit the API budget, and metered models take the blur operator only in
  Tier B, with the other operators on a 40-view operator-agreement subset.

## Open issues

Found while preparing this release and left unchanged, because changing them now would
alter code that produced the reported results. None of them feeds a number in the paper.

- **The G3 extinction path in `trace/gates.py` measures width from the rendered mask.** Like
  the original extinction-band estimator above, that width cannot fall below 2 px, so the
  gate's extinction branch never fires. `trace/derived.py` already prefers the true width
  projected through the view's GSD; the gate should use the same estimator.
- **`trace/metrics.py` fills the acuity fit's `apparent_width_px` from the mask's
  `median_width_px`.** The fit therefore sees the same 2 px floor. It should read the
  manifest's analytic `apparent_width_px` when present.
- **`--read_intervals 59%` in `pipeline/clips.py`** is read by ffprobe as "from 59 s to the
  end", not as a percentage, so clips shorter than about a minute can be reported as
  undecodable.
- **Run logs record absolute local paths** in a few fields (`trace/merge.py`,
  `trace/baselines.py`). The published follow-up data in canyonbench-data uses paths
  relative to that repository.
