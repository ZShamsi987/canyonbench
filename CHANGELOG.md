# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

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
