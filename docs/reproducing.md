# Reproducing the benchmark

This page gives the end-to-end command sequence: install, acquire sources,
select sites, build and validate the dataset, audit it, run the models, merge,
and analyse. Every step is resumable, and every step before the model runs is
free apart from compute time.

- [Hosts](#hosts)
- [Install](#install)
- [Environment](#environment)
- [1. Set up the CPU host](#1-set-up-the-cpu-host)
- [2. Acquire sources](#2-acquire-sources)
- [3. Select sites](#3-select-sites)
- [4. Build and validate](#4-build-and-validate)
- [5. Instruments and audit](#5-instruments-and-audit)
- [6. Run the models](#6-run-the-models)
- [7. Merge and analyse](#7-merge-and-analyse)
- [8. Release](#8-release)
- [Hardware notes](#hardware-notes)

## Hosts

The work is split by what it needs. `canyonbench trace compute-check --role
ROLE` is a go/no-go preflight for each host.

| Role | Where | Work | Code |
|---|---|---|---|
| `cpu` | A SLURM CPU cluster (any Linux machine with enough cores and memory works) | Source acquisition, site selection, rendering, gates, interventions, validation, scoring, figures | `slurm/`, `scripts/cluster/` |
| `gpu` | A Lambda Cloud on-demand instance (A10 24 GB or A100 40 GB) with a persistent filesystem | Serving open-weight models with vLLM in bfloat16, and the detector service | `scripts/gpu/` |
| `api` | OpenRouter, driven from the CPU host | Proprietary models and the open-weight models too large for the GPU instance | `slurm/api_models.sbatch` |

No job on the CPU cluster requests a GPU, and source tiles never leave it. Only
the rendered dataset (20-40 GB) moves to the GPU host, and only prediction logs
come back.

## Install

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) are required. The
lockfile `uv.lock` pins the exact cross-platform environment.

```bash
git clone "$REPO_URL" canyonbench     # REPO_URL: this repository's clone URL
cd canyonbench
python -m pip install 'uv==0.11.30'   # or any recent uv
uv sync --frozen --extra trace --extra dev
uv run canyonbench doctor             # reports optional executables and extras
scripts/check.sh                      # lint, format, types, and the offline tests
```

The `trace` extra carries rasterio, OpenCV, shapely, matplotlib, statsmodels,
and scikit-learn. vLLM is deliberately not in the lockfile (its wheels are
platform-specific); `scripts/gpu/bootstrap.sh` installs it on the GPU host.

## Environment

| Variable | Meaning |
|---|---|
| `CANYONBENCH_HOME` | The project checkout. The cluster scripts default to `/scratch/network/$USER/canyonbench-trace`. |
| `CANYONBENCH_DATA` | The data root: sources, generated views, runs, reports, results. Defaults to `/scratch/network/$USER/canyonbench-trace-data`. |
| `CANYONBENCH_DATASET_DIR` | The generated dataset, normally `$CANYONBENCH_DATA/generated`. |
| `CANYONBENCH_CDL_CACHE_DIR` | Local national CDL archives (see step 2). |
| `OPENROUTER_API_KEY` | API key for the `api` host. Export it in your shell only; never write it to a file in the repository. |
| `VLLM_API_KEY` | Shared secret between the runner and the local vLLM server (defaults to a fixed local value). |
| `CANYONBENCH_ENDPOINT__<MODEL ID>` | Overrides one model's endpoint without editing the roster ([evaluation.md](evaluation.md#running-models)). |
| `LAMBDA_HOST`, `LAMBDA_ROOT` | SSH target and persistent-filesystem root of the GPU instance, for the transfer scripts. |

Paths in `configs/trace.yaml` and the run configs resolve relative to the config
file, and point at `../../CanyonBench-data`, a directory beside the checkout.
`scripts/cluster/bootstrap.sh` creates that name as a symlink to
`$CANYONBENCH_DATA`. On another machine, create the same symlink or place the
data there.

`trace build` also needs the frozen real-flight quality calibration at
`CanyonBench-data/calibration/flight-quality.json`; see
[data-sources.md](data-sources.md#real-flight-calibration).

## 1. Set up the CPU host

On a login node:

```bash
export CANYONBENCH_HOME=/path/to/canyonbench-trace
export CANYONBENCH_DATA=/path/to/canyonbench-trace-data
git clone "$REPO_URL" "$CANYONBENCH_HOME"
bash "$CANYONBENCH_HOME/scripts/cluster/bootstrap.sh"
cd "$CANYONBENCH_HOME" && sbatch slurm/preflight.sbatch
```

`bootstrap.sh` installs uv into `~/.local/bin` if needed, resolves the locked
environment into `$CANYONBENCH_HOME/.venv`, creates the data directories, and
prints the `export` lines to add to your own shell profile. It writes only to
the two roots, edits no shell profile, loads no module, and refuses to run if
`$CANYONBENCH_HOME` exists and is not this project. Every job sources
`slurm/_common.sh`, which applies the same guard, and runs with `--nice=5000`.

`preflight.sbatch` records the partitions, wall-time limits, and QOS visible to
the account, checks storage, and runs `canyonbench trace compute-check --role
cpu`. Read its log in `logs/` before submitting long jobs.

## 2. Acquire sources

Acquisition needs outbound network access. If the cluster's compute nodes have
none (as on the cluster this was developed on), run it on the login node as one
niced, I/O-bound, resumable process:

```bash
bash scripts/cluster/cache_cdl_archives.sh 2021 2022 2023   # once; avoids the CropScape service
mkdir -p "$CANYONBENCH_DATA/logs"
nohup setsid nice -n 19 bash scripts/cluster/acquire_login.sh \
  > "$CANYONBENCH_DATA/logs/acquire-login.log" 2>&1 < /dev/null &
```

The log ends with `ACQUIRE OK` when every candidate has been attempted. If the
compute nodes do have network access, `sbatch slurm/acquire.sbatch` runs the same
commands as a ten-task array (two at a time), with
`sbatch --dependency=afterok:<array-job-id> slurm/freeze.sbatch` to follow.

Either way, the underlying commands are:

```bash
canyonbench trace discover-sites configs/trace_sources.yaml \
  "$CANYONBENCH_DATA/manifests/trace_candidates.yaml" \
  --cache-dir "$CANYONBENCH_DATA/cache/site-discovery"
canyonbench trace acquire-sources configs/trace_sources.yaml \
  "$CANYONBENCH_DATA/manifests/trace_candidates.yaml" \
  "$CANYONBENCH_DATA/sources" \
  "$CANYONBENCH_DATA/manifests/trace_prepared_candidates.yaml" \
  "$CANYONBENCH_DATA/reports/source-acquisition.json"
```

If a stratum comes up short at selection, enlarge the pool rather than relax a
gate. `scripts/cluster/extend_candidates.py` appends a larger deterministic pool
without changing existing candidates. For field negatives,
`scripts/cluster/recover_field_negatives.sh` runs the pre-filter, the
authoritative screen, and bounded parallel acquisition of the vetted seeds
([field-negative-feasibility.md](field-negative-feasibility.md)).
`scripts/cluster/prefilter_water_positives.py` does the same job for water
positives.

## 3. Select sites

```bash
sbatch slurm/freeze.sbatch
```

The job merges any per-chunk acquisition manifests (`trace merge-sites`), gates
every candidate and freezes the 120-site cohort with its splits
(`trace select-sites`, writing `$CANYONBENCH_DATA/manifests/sites.yaml`), and
runs the registered gate ablations (`trace gate-ablations`). If selection
cannot fill a stratum, it fails with a `DataValidationError` naming it;
`scripts/cluster/gate_diagnostic.py` writes per-site gate outcomes and rejection
counts to diagnose why.

## 4. Build and validate

```bash
sbatch slurm/build.sbatch
```

The job renders the 960 clean views, the 240 degraded views, and every
intervention (`trace build`), validates them (`trace validate`), and writes the
relief-displacement report (`trace fidelity-report`) and the GSD and
apparent-width figure (`trace extinction-figure`). Do not continue unless
`$CANYONBENCH_DATA/reports/dataset-validation.json` reports `"passed": true`.
An error there is a real defect; fix its cause rather than regenerating around
it.

## 5. Instruments and audit

`instruments.sbatch` takes one rendered view from a negative site, into which V1
inserts synthetic features:

```bash
sbatch slurm/instruments.sbatch "$CANYONBENCH_DATASET_DIR/<negative site>/view_a3km_nadir/rgb.png"
python scripts/cluster/package_audit.py "$CANYONBENCH_DATA/audits/audit.csv"
```

The job writes the V1 controls, the V2 edit-detectability report, and the audit
sample (`audits/audit.csv` with one review sheet per view in `audits/audit_assets/`).
`package_audit.py` checks the packet and zips it with
[audit-protocol.md](audit-protocol.md). Send the same zip to both auditors.
When both completed sheets are back and merged:

```bash
canyonbench trace audit-summary "$CANYONBENCH_DATA/audits/audit.csv" \
  "$CANYONBENCH_DATA/reports/audit-summary.json" \
  --dataset-dir "$CANYONBENCH_DATASET_DIR"
```

If `source_mismatch_view_rate` exceeds 0.10, the registered kill criterion
applies: narrow the affected classes or regions and tighten the gates.

Steps 3 to 5 can run unattended: after acquisition,
`scripts/cluster/finish_dataset.sh` submits freeze, build, and instruments in
order, picks a negative view itself, and stops at the first failure.
`scripts/cluster/advance_pipeline.sh` runs the whole chain from acquisition,
including one deterministic pool expansion if the first selection fails. Both
stop at the audit and never start model inference.

**Dataset freeze.** After the audit, the dataset is frozen. Any change to the
generator after this point invalidates every model run.

## 6. Run the models

The two halves below are independent and can run at the same time. Both write
append-only logs keyed by request hash, so an interrupted run is resumed by
running the same command again.

### API models (from the CPU host)

```bash
export OPENROUTER_API_KEY=...    # in your shell only
sbatch slurm/api_models.sbatch
```

The job runs `trace compute-check --role api`, a 50-call-per-model price pilot
(`trace price-pilot`, once), re-prices the full plan from the measured tokens
(`trace plan-run`), and then runs every metered model in the roster
(`trace run --only-model ...`) into `$CANYONBENCH_DATA/runs/openrouter`. Read
`reports/price-pilot.json` and `reports/call-plan-measured.json` before relying
on the projection. The hard caps in the run config (`budget.max_requests`,
`budget.max_cost_usd`) stop the run before either is exceeded.

`trace run` issues one request at a time. To run the metered models in parallel
without multiplying the cap, `scripts/cluster/run_openrouter_parallel.py` gives
each model its own process and a share of the global cap sized from the call
plan, and refuses to start if the shares exceed it (use `--dry-run` first).

### Open-weight models (on the GPU host)

Launch an instance with the project's persistent filesystem attached. A Lambda
filesystem mounts only in its own region, so choose an instance type available
there. Then, on the instance:

```bash
export CANYONBENCH_ROOT=/lambda/canyonbench    # must be on the persistent filesystem
git clone "$REPO_URL" "$CANYONBENCH_ROOT/CanyonBench"
bash "$CANYONBENCH_ROOT/CanyonBench/scripts/gpu/bootstrap.sh"
```

`/lambda/canyonbench` is the default the GPU scripts assume; if you use another
directory, pass the same path as `LAMBDA_ROOT` to the transfer scripts below.
`bootstrap.sh` creates `hf/`, `dataset/`, `results/`, and `logs/` under it,
resolves the environment, installs vLLM, writes `$CANYONBENCH_ROOT/env.sh`, and
runs `trace compute-check --role gpu`, which checks the filesystem, free space,
the GPU, native bfloat16, and vLLM, and prints `READY` or `BLOCKED`. Do not
continue on `BLOCKED`.

From the CPU host, push the frozen dataset (source tiles and depth rasters stay
behind):

```bash
LAMBDA_HOST=ubuntu@<instance-address> bash scripts/gpu/sync_dataset.sh
```

On the instance, in one session:

```bash
source "$CANYONBENCH_ROOT/env.sh" && cd "$CANYONBENCH_HOME"
bash scripts/gpu/prefetch_weights.sh
uv run --frozen python scripts/gpu/serve_detector.py --port 8010 &
bash scripts/gpu/run_open_weight.sh
uv run --frozen canyonbench trace run configs/trace_run.frozen.yaml \
  --only-model canyonbench-independent-detector-v1 \
  --dataset-dir "$CANYONBENCH_DATASET_DIR" --output-dir "$CANYONBENCH_RESULTS_DIR"
```

- `prefetch_weights.sh` downloads weights to the persistent filesystem before
  any inference, so no GPU time is spent on network transfer. It reads the
  frozen roster by default and fetches only the self-served (unmetered,
  non-detector) models.
- `run_open_weight.sh` serves each local model in turn with vLLM under the
  profile chosen for the detected VRAM (`trace vllm-profile`), traces it, and
  releases the GPU before the next. It serves only the roster's unmetered,
  non-detector models with a localhost endpoint.
- The detector is not served by vLLM, so it is traced by the last command,
  against the service started on port 8010.
- EarthDial's published checkpoint omits the remote-code files its
  `config.json` references (`configuration_internvl_chat.py` and
  `modeling_internvl_chat.py`). The run copied them into the downloaded
  checkpoint from OpenGVLab's InternVL2-4B, whose architecture the config
  declares; vLLM implements the model natively and imports only the
  configuration classes. If a model will not serve under plain vLLM, start it
  by hand on its port and rerun with `--only-model`.

When the run finishes, fetch the log from the CPU host, then terminate the
instance (everything it wrote is on the persistent filesystem):

```bash
LAMBDA_HOST=ubuntu@<instance-address> bash scripts/gpu/fetch_results.sh
```

This writes `$CANYONBENCH_DATA/runs/lambda/predictions.jsonl`.

## 7. Merge and analyse

```bash
sbatch slurm/analyze.sbatch
```

The job merges `runs/lambda` and `runs/openrouter` (`trace merge-runs`), writes
the reference baselines, tunes CAVE on the development split and applies it
(`trace cave-tune`, `cave-apply`, `cave-ablations`), scores everything
(`trace score`), and writes tables and figures (`trace report`) to
`$CANYONBENCH_DATA/reports/final`.

The follow-up experiments in the paper (verified road removal, the cell-free
prompt, the blur test on road-free images, fixed-footprint coarsening, and the
new-biome sites) are in `experiments/`.

## 8. Release

```bash
scripts/release.sh "$CANYONBENCH_DATASET_DIR" "$CANYONBENCH_DATA/releases/v4"
canyonbench trace release-validate \
  "$CANYONBENCH_DATA/releases/v4/public" "$CANYONBENCH_DATA/releases/v4/escrow"
```

`release.sh` validates the dataset, builds the public development and
validation release with the hash-only test escrow, and builds and checks the
Python distribution. See [releasing.md](releasing.md).

## Hardware notes

### CPU jobs

The resource requests in `slurm/` are the ones that worked for the 120-site
build:

| Job | CPUs | Memory | Wall time | Notes |
|---|---:|---:|---:|---|
| `preflight.sbatch` | 2 | 8 GB | 10 min | |
| `acquire.sbatch` | 8 | 32 GB | 3 h 45 min per task | Ten array tasks, two at a time; network-bound. |
| `freeze.sbatch` | 16 | 300 GB | 2 h | Each gate evaluation holds a full-resolution site (about 4 GB); memory scales with workers. |
| `build.sbatch` | 16 | 64 GB | 20 h | About 3.4 minutes per site on 16 cores (about 7 hours for 120 sites). Not resumable, so request headroom. |
| `instruments.sbatch` | 8 | 32 GB | 4 h | |
| `api_models.sbatch` | 4 | 16 GB | 12 h | Network-bound; resubmit to continue. |
| `analyze.sbatch` | 16 | 64 GB | 6 h | |

Gate evaluation uses `SLURM_CPUS_PER_TASK` workers (or
`CANYONBENCH_GATE_WORKERS` outside SLURM).

### Storage

| Item | Size | Where |
|---|---|---|
| Source bundles for 120 sites | 100-300 GB | CPU host only |
| Frozen dataset (views, masks, interventions) | 20-40 GB | CPU host; copied once to the GPU host |
| Model weights for the self-served roster | 100-150 GB | GPU persistent filesystem (`hf/`) |
| Results and logs | Small | Both |

Plan for about 200 GB on the GPU host's persistent filesystem;
`compute-check --role gpu` fails if less is free. On shared clusters, keep the
checkout, the environment, and uv's cache on scratch storage rather than a
quota-limited home directory; `_common.sh` sets `UV_CACHE_DIR` accordingly.

### GPU

Every self-served model runs in bfloat16, because quantization changes model
behaviour and a quantized model cannot be reported under the original model's
name. Native bfloat16 needs CUDA compute capability 8.0 or newer (Ampere or
later); `compute-check --role gpu` blocks older devices such as the V100
regardless of memory.

These requirements are encoded in `canyonbench.compute.MODEL_CLASSES`:

| Model class | Weights (bf16) | Minimum VRAM |
|---|---|---|
| 7-8B VLM | about 16 GB | 24 GB |
| 12-14B VLM | about 28 GB | 40 GB |
| 26-34B VLM | about 68 GB | 80 GB |
| 70B and larger VLM | about 140 GB | 2 × 80 GB |
| Detector or segmenter | under 8 GB | 16 GB |

A single A100 40 GB holds Qwen3-VL-8B, EarthDial-4B, and the detector with room
for the KV cache; an A10 24 GB holds the 8B model and the detector. Qwen3-VL-32B
and 235B do not fit a 40 GB card in bfloat16 and are reached through the API.
The serving profile follows the detected memory (`canyonbench trace
vllm-profile`, or `--vram-gb 40` to preview one without a GPU):

| VRAM | `max_model_len` | `max_num_seqs` |
|---|---:|---:|
| under 30 GB | 8192 | 16 |
| 30-60 GB | 16384 | 64 |
| 60 GB or more | 32768 | 128 |

Two practical issues on fresh instances:

- The environment on the persistent filesystem points at a uv-managed Python
  that lives in the instance's home directory. On a new instance, run
  `uv python install 3.12` before `uv run`.
- vLLM wheels are built for a specific CUDA version. If the instance's NVIDIA
  driver is older, install the matching CUDA forward-compatibility package or a
  vLLM build for the driver's CUDA version; `compute-check` reports whether vLLM
  imports.
