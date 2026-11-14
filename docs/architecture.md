# Architecture

CanyonBench-Trace is a fail-closed procedural data system. It builds aerial
views of real US sites through a virtual camera, so that the image, the feature
masks, and the camera geometry are exact by construction. It then queries
vision-language models (VLMs) through one strict protocol and scores whether
their answers follow the evidence the views contain. This page describes how
the code is organized, how data moves through it, and the design decisions that
hold it together.

- [Data flow](#data-flow)
- [Package map](#package-map)
- [Design decisions](#design-decisions)
- [The legacy real-flight tier](#the-legacy-real-flight-tier)
- [Repository layout](#repository-layout)

The benchmark itself is described in [benchmark.md](benchmark.md), the query
protocol and metrics in [evaluation.md](evaluation.md), and the command sequence
in [reproducing.md](reproducing.md).

## Data flow

Each stage reads the previous stage's frozen outputs and writes its own. Every
stage is a `canyonbench trace` subcommand, and every artifact it writes carries
a SHA-256 hash that later stages check.

```text
configs/trace_sources.yaml
  │
  ├─ trace discover-sites ──> candidate site centres per region and stratum
  ├─ trace acquire-sources ─> per-site source bundle on a 2 m grid:
  │                           NAIP imagery, primary and secondary masks for
  │                           water/road/field, detector layers, 3DEP terrain,
  │                           source_manifest.json
  │
configs/trace.yaml
  ├─ trace select-sites ────> G1-G4 for every candidate; the 120-site cohort and
  │                           its development/validation/test splits (sites.yaml)
  ├─ trace build ───────────> per view: rgb.png, exact masks, camera, depth,
  │                           derived geometry, gate record; 240 degraded views;
  │                           interventions with matched distractors
  ├─ trace validate ────────> counts, schemas, hashes, masks, gates, splits
  │
configs/trace_run.frozen.yaml + configs/trace_prompts.yaml
  ├─ trace run ─────────────> predictions.jsonl per host (append-only, resumable)
  ├─ trace merge-runs ──────> one merged prediction log and run manifest
  ├─ trace score ───────────> metrics.json: performance, localization, causal,
  │                           uncertainty, statistics
  ├─ trace report ──────────> tables and figures
  └─ trace release ─────────> public/ (development and validation)
                              escrow/ (hashes only for the held-out test split)
```

Real balloon frames enter in one place: `trace calibrate-quality` measures image
statistics on frames from the WORLD10 flight, and `trace build` samples the 240
degraded views from those measured quantiles.

## Package map

All code lives in `src/canyonbench/`. The command-line entry point is
`canyonbench` (`cli.py`, built with Typer).

### `canyonbench.trace`: the benchmark

| Stage | Modules | Role |
|---|---|---|
| Configuration | `config.py`, `schemas.py` | Load YAML with paths resolved relative to the declaring file; strict Pydantic records for every artifact. |
| Sources | `acquisition.py`, `sources.py` | Discover candidate centres; download and align imagery, masks, detector layers, and terrain onto one grid per site; rasterize GeoJSON and align external rasters. |
| Gates and cohort | `gates.py`, `selection.py`, `splits.py`, `derived.py` | G1-G4 inclusion gates; joint selection of the 120-site cohort and its splits under quota and conflict constraints; feature geometry (widths, contrast, grid occupancy). |
| Rendering | `geometry.py`, `render.py`, `degradation.py`, `fidelity.py` | The virtual camera; view bundles; calibrated single-factor degradations; relief-displacement accounting. |
| Interventions | `interventions.py`, `protocol.py` | Target and matched-distractor edits (O1-O4); tier selection and the model's own evidence-cell edits. |
| Inference | `runner.py`, `planning.py`, `pilot.py`, `merge.py`, `baselines.py` | Resumable strict-output execution; call and cost preflight; price pilot; merging per-host logs; image controls and reference baselines. |
| Scoring | `metrics.py`, `statistics.py`, `equivariance.py`, `cave.py`, `cave_pipeline.py`, `ablations.py` | Registered metrics; hierarchical bootstrap, paired tests, Benjamini-Hochberg, mixed effects; cell equivariance across views; the CAVE verification wrapper; gate ablations. |
| Instruments | `instruments.py`, `positive_control.py`, `audit.py` | Validation instruments V1-V6; the two-auditor review sample and its summary. |
| Output | `reporting.py`, `validation.py`, `release.py` | Tables and figures; dataset integrity audit; public release and test escrow. |

### Shared modules

| Module | Role |
|---|---|
| `eval/adapters.py` | One interface over every way a model is reached: an OpenAI-compatible client (OpenRouter or a self-served vLLM endpoint), an HTTP client for the non-language detector, and a fixture adapter for tests. |
| `eval/budget.py` | Hard request and dollar caps, checked before every paid call. |
| `detector.py` | Prompt parsing and response construction for the detector service in `scripts/gpu/serve_detector.py`. |
| `compute.py` | Host roles, VRAM and precision requirements, serving profiles, and the per-host preflight behind `trace compute-check --role {cpu,gpu,api}`. |
| `io.py`, `exceptions.py`, `constants.py` | Atomic writes, hashing, JSON/JSONL helpers, and shared errors and constants. |

## Design decisions

**One transform for image and masks.** The virtual camera computes a single
source window and a single perspective transform per view. RGB uses cubic
interpolation, masks nearest-neighbour, and depth linear, all through the same
transform and output grid. Input layers must already share CRS, affine
transform, bounds, and size; any mismatch stops generation. Rendering therefore
adds no misalignment between image and labels. It inherits any registration
error between the map sources and the imagery, which the gates and the audit
measure.

**Fail closed.** A missing source, failed gate, misaligned raster, quota
shortfall, split leak, or hash mismatch stops the build. Nothing is
hand-corrected: a failing candidate is replaced and the stage rerun.

**Labels come from maps, never from people or models.** Every label is a
projected mask from frozen public map sources. The exclusion detector (G4) can
remove a candidate but can never add a feature or turn a negative into a
positive. The human audit is quality control, not annotation.

**The base site is the unit of independence.** A site's eight clean renders,
degraded counterparts, and interventions always share a split, and sites whose
footprints or source features overlap are forced into the same split. Intervals
resample sites (and geographic groups), never renders.

**Every edit has a matched control.** A target edit is paired with the same
operator applied to an irrelevant region matched on area, texture, edge
density, brightness, centre distance, boundary complexity, and depth, so a
change in the answer can be attributed to the feature rather than to the edit.

**Strict responses, no repair.** Model output must parse as the response schema
exactly. Malformed output is retried, then recorded as a format failure; it is
never coerced into an answer.

**Content-addressed, append-only runs.** Each request is keyed by a hash of the
model, image, prompt, and response settings. Runs append to a JSONL log and skip
completed keys on restart, so an interrupted run resumes without paying twice,
and shards on different hosts merge without duplicates.

**Hosts are split by what the work needs.** Dataset construction and analysis
are CPU-bound and run on a SLURM CPU cluster (`cpu`). Open-weight models are
served with vLLM in bfloat16 on a Lambda Cloud GPU instance (`gpu`). Proprietary
models are reached through the OpenRouter API (`api`). See
[reproducing.md](reproducing.md#hosts).

**Deterministic by seed.** Site discovery, splits, degradations, distractor
search, and tier sampling all derive from the registered seed (2026), so a
rebuild from the same frozen sources and the locked environment makes the same
choices. The dataset manifest records every output hash, so any difference is
detectable.

**Held-out test stays private.** The release copies development and validation
bundles and writes only opaque identifiers and hashes for the 60% test split.

## The legacy real-flight tier

The project began as a high-altitude balloon payload built by a high-school
team for NASA TechRise. Before the procedural benchmark existed, the package
was built to turn that flight's camera footage into a labelled dataset:
recover the flight log, inventory and synchronize the camera clips, extract
frames at 1 Hz, register frames to map imagery with homographies, and collect
human annotations. That code remains in the package:

| Package | Commands | Role |
|---|---|---|
| `pipeline/` | `flight-log`, `clips`, `sync`, `extract`, `name-frames`, `build-frames`, `sample` | Telemetry recovery, clip ordering, clock sync, frame extraction, quality controls, deduplication, and spatial splits. |
| `registration/` | `register`, `reference-chip` | Frame-to-map homographies and NAIP reference chips. |
| `groundtruth/` | `build-release`, `validate-release` | Merging adjudicated annotations, masks, and registration into a release table. |
| `eval/` | `run`, `score` | The original structured probe battery and its metrics. |

Configs for this tier are `configs/pipeline.yaml`, `configs/registration.yaml`,
`configs/probes.yaml`, and `configs/run.example.yaml`.

CanyonBench-Trace uses the flight only for image-quality calibration: the 377
calibration frames are measured by `trace calibrate-quality` (or rebuilt from
the audited clip order by `scripts/recalibrate_flight_quality.py`), and the
measured quantiles parameterize the degraded views. No label, split, or score
in the benchmark comes from the real-flight tier.

## Repository layout

```text
src/canyonbench/   the package (see the map above)
configs/           project, source, prompt, roster, and preregistration configs
scripts/           check.sh and release.sh; cluster/ for the CPU host;
                   gpu/ for the Lambda GPU host
slurm/             batch jobs for the CPU cluster and their shared environment
experiments/       the follow-up experiments reported in the paper
tests/             offline unit and synthetic end-to-end tests
docs/              this documentation
```
