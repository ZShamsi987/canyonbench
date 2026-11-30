# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-11

Follow-up experiments, the blinded image audit, and the workshop paper.

### Added

- Follow-up experiments in `experiments/`: verified removal of the mapped road
  (unfeathered inpainting with texture restoration and an off-road control
  edit), a cell-free prompt, a blur test on road-free images, fixed-footprint
  coarsening with and without a Gaussian optical blur, and road sites from new
  humid and forested biomes.
- A location-informed matched filter that verifies removal and tests whether a
  sub-pixel road is still detectable.
- An in-domain U-Net road reference trained on resolved road views from a
  site-disjoint half of the data.
- Per-model cell-offset fitting on 3 km answers, and checks of a positive
  answer against geometry the system already knows: cited cells against a road
  map, and apparent width from camera metadata, each compared with confidence.
- A blinded two-auditor audit of 128 follow-up images, with image selection,
  auditor workbooks, and scoring.
- The AAAI-27 GSR-VLM workshop paper.
- A documentation set for outside readers in `docs/`: architecture, benchmark,
  evaluation, data sources, reproduction, audit protocol, corrections log,
  field-negative feasibility, and releasing.

### Changed

- The non-language detector is reported as an out-of-domain, conservative
  positive reference rather than an upper bound.

### Fixed

- Apparent width is measured on the source mask and projected through each
  view's GSD. The rendered-mask estimator floors at 2 px, which had made the
  extinction band unsatisfiable; `tests/test_apparent_width_estimator.py` pins
  the floor.
- The mixed-effects fit standardizes its design (`scale_fe=True`); before, it
  returned its zero prior as an estimate. Non-converged fits and perfectly
  separated factor levels are now reported as such.
- Acuity fits report `threshold_extrapolated` and the observed width range.
- Self-hosted endpoints receive the name the model was served under, not the
  roster ID, which they rejected.
- The matched filter's reference ring moved from 2-6 px to 5-10 px, outside the
  band that removal edits.

## [0.4.0] - 2026-09

Main-run tooling, statistics, and release.

### Added

- `trace score`: positive rate and balanced accuracy on committed answers,
  abstention and format-failure rates, cell precision, recall, F1, IoU,
  mask-weighted IoU and area-penalized F1, the causal scores OCRS, SEN, SES,
  EFS, and OSG, prompt-prior gap, acuity, selective risk, and V3 and V6.
- Statistics: hierarchical bootstrap over groups and sites, paired site
  comparisons, Benjamini-Hochberg correction of the primary endpoints, and the
  registered Bayesian mixed logistic model.
- CAVE: `trace cave-tune` on the development split only, `trace cave-apply`,
  and `trace cave-ablations`; `trace reference-baselines` for V5.
- `trace report` and `trace extinction-figure` for tables and figures, and
  `trace fidelity-report` for relief displacement.
- Viewpoint equivariance of cited cells under the known view-to-view
  homography.
- `trace release` and `trace release-validate`: public development and
  validation bundles, hash-only escrow for the test split, and a refusal to
  publish any source not marked redistributable. `scripts/release.sh` wraps
  validation, release, and the Python distribution check.
- `trace run --shard INDEX/COUNT`, and `scripts/cluster/run_openrouter_parallel.py`,
  which runs metered models in parallel under a partitioned cost cap.
- `trace validate` reports the effective number of independent sites at the
  separation threshold.

### Changed

- Every inference model uses a 4096-token output budget.
- Tier C and the degraded robustness set are halved (60 and 40 views), and
  metered models take the blur operator in Tier B plus a 40-view
  operator-agreement subset, to fit the measured cost cap.

### Fixed

- Self-served models no longer fall back to a 512-token budget that truncated
  responses.

## [0.3.0] - 2026-08

The CanyonBench-Trace generator, gates, interventions, and runner.

### Added

- Strict schemas for sites, sources, gates, cameras, quality, derived
  geometry, interventions, prompts, predictions, audits, CAVE, and the
  preregistration (`configs/preregistration.yaml`).
- Source discovery and acquisition (`trace discover-sites`,
  `trace acquire-sources`, `trace merge-sites`): NAIP imagery, primary and
  secondary masks for water, roads, and fields, detector layers, and 3DEP
  terrain on one grid per site, with per-source provenance, atomic writes, and
  resumable slices. `trace align-raster` and `trace rasterize-geojson` prepare
  sources by hand.
- The virtual camera: one shared transform for imagery, masks, and depth at 3,
  8, 16, and 24 km in nadir and oblique geometry; 960 clean views and 240
  single-degradation views sampled from quality statistics measured on 377
  flight frames (`trace calibrate-quality`).
- Gates G1-G4 and `trace select-sites`, which solves the quota-balanced
  120-site cohort and its 20/20/60 splits as one integer program under split
  conflict constraints; `trace gate-ablations`; `trace validate`.
- Interventions O1-O4 at four suppression fractions with matched distractors;
  views that admit no balanced distractor are recorded.
- The tiered runner (`trace run`): strict parsing, three retries, explicit
  format failures, content-hash resumability and caching, request and cost
  caps, `--only-model`, `--dataset-dir`, and `--output-dir`; endpoint
  overrides through `CANYONBENCH_ENDPOINT__<MODEL>`; `trace plan-run`,
  `trace price-pilot`, and `trace merge-runs`.
- The host split: SLURM jobs for the CPU cluster, Lambda GPU scripts for
  weight pre-retrieval and sequential vLLM serving, `trace compute-check`, and
  `trace vllm-profile`. Self-served models run in bfloat16 only.
- The SegFormer detector service, instruments V1 and V2, and the two-auditor
  quality audit (`trace audit-sample`, `trace audit-summary`, and a packet
  check).
- Field-negative and water-positive pre-filters, the authoritative
  field-negative screen, and the `utah_west_desert` cross-biome region.
- Per-class positive overrides for strata where the registered rules leave too
  few admissible positives.
- Optional first-order DEM relief displacement, off by default.

### Changed

- Labels come from projected map masks instead of human annotation; the human
  role is a binary quality audit. The real-flight tier is retained for image
  calibration only.
- Field positives use the CDL as the G2 authority, with Annual NLCD recorded.
- Splits are enforced per geographic group rather than per stratum.

### Fixed

- G3 tests interior reach instead of closest approach to the frame border, so
  features that cross the footprint are no longer rejected.
- View manifests re-validate against their own schema, so per-view hash, mask,
  gate, case-type, and intervention checks are no longer skipped.
- The field-negative screen tests only the camera footprint that G2 decides on.
- NHD dry feature types (playa, wash, marsh, inundation, ice) are excluded from
  water positives.

## [0.2.0] - 2026-07

Registration, annotation tooling, and the evaluation harness.

### Added

- Frame-to-map registration (`canyonbench register`): projective homographies
  with RANSAC, held-out control points, and reliability thresholds, with
  overlays (`configs/registration.yaml`).
- `canyonbench reference-chip`: bounded NAIP reference chips in a local cache.
- Ground-truth tooling: annotation merging, agreement statistics, masks, weak
  vegetation labels, and `build-release` and `validate-release` with fail-closed
  invariants.
- The evaluation harness: a versioned constrained-output probe battery
  (`configs/probes.yaml`), OpenAI-compatible and fixture adapters, resumable
  runs with request and cost caps (`canyonbench run`), and segment-bootstrap
  confidence intervals (`canyonbench score`).

## [0.1.0] - 2026-06

The flight-data pipeline and schemas.

### Added

- `canyonbench flight-log`: recover the operational segment of the WORLD10
  balloon log, including World View-prefixed telemetry fields, with an optional
  reset-session audit.
- `canyonbench clips`: deterministic clip ordering for cameras with invalid
  wall clocks, with clip duration measured from the last decodable frame and a
  timeline policy that preserves verified relative gaps.
- `canyonbench sync`: one auditable video-to-flight clock offset from
  registered anchor events.
- `canyonbench extract` and `name-frames`: resumable 1 Hz frame extraction that
  crops the left third of each frame, records per-clip SHA-256 values, and
  names frames by flight second.
- `canyonbench build-frames` and `sample`: telemetry joins, objective quality
  controls, explicit exclusion of unmatched or undecodable inputs, perceptual
  deduplication, bounded trajectory segments, and spatial-block splits.
- Streamed ingestion from cloud-synced storage, with opt-in eviction of local
  cache copies and bounded concurrent clip probing.
- Validated schemas for frames, telemetry, releases, and run configuration;
  `canyonbench doctor`; a locked uv environment; continuous integration.

### Changed

- Constant-zero speed and vertical-velocity channels are marked unavailable
  when the GPS trajectory shows movement.
