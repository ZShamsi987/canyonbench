# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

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
