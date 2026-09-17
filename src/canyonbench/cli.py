"""The ``canyonbench`` command-line interface.

Top-level commands run the real-flight tier in pipeline order: recover the
flight log, inventory and synchronize the video clips, extract and name frames,
join them to telemetry, sample, register, assemble and validate the annotated
release, then run and score model probes. The ``trace`` subcommands build,
run, score, and report CanyonBench-Trace. Each command is a thin wrapper over
library functions, so every step is also available from Python.
"""

from __future__ import annotations

import importlib.util
import json
import shlex
import shutil
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import typer

from canyonbench.eval.metrics import load_and_score
from canyonbench.eval.runner import load_run_config
from canyonbench.eval.runner import run as run_benchmark
from canyonbench.groundtruth.release import build_release as assemble_release
from canyonbench.io import read_json, write_json
from canyonbench.pipeline.clips import inventory_clips
from canyonbench.pipeline.extract import extract_clips
from canyonbench.pipeline.flight_log import audit_flight_segments, recover_operational_flight
from canyonbench.pipeline.join import build_frames_table, discover_frames
from canyonbench.pipeline.naming import materialize_frame_names, plan_frame_names
from canyonbench.pipeline.sampling import (
    add_perceptual_hashes,
    assign_geographic_splits,
    assign_segments,
    sample_frames,
)
from canyonbench.pipeline.sync import compute_anchor, load_anchor, save_anchor
from canyonbench.registration.batch import register_manifest
from canyonbench.registration.reference import ReferenceChipRequest, fetch_reference_chip
from canyonbench.validation import validate_release
from canyonbench.version import __version__

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
trace_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    help="Build, run, score, and report the procedural CanyonBench-Trace benchmark.",
)
app.add_typer(trace_app, name="trace")
# Trace commands import their modules inside the function body, so the
# real-flight commands work without the trace extra (OpenCV, rasterio, shapely).


def _version_callback(value: bool) -> bool:
    """Print the version and exit when ``--version`` is given."""
    if value:
        typer.echo(__version__)
        raise typer.Exit()
    return value


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the package version.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Prepare, register, validate, run, and score CanyonBench.

    The commands from flight-log to score form the real-flight pipeline, in
    order. CanyonBench-Trace commands are under "canyonbench trace".
    """

    del version


@app.command()
def doctor() -> None:
    """Report which optional tools and Python extras are installed."""

    checks = {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "opencv": importlib.util.find_spec("cv2") is not None,
        "rasterio": importlib.util.find_spec("rasterio") is not None,
        "statsmodels": importlib.util.find_spec("statsmodels") is not None,
    }
    for name, available in checks.items():
        typer.echo(f"{name:12} {'ok' if available else 'missing (optional until used)'}")


@app.command("flight-log")
def flight_log(
    source: Path,
    output: Path,
    audit_output: Annotated[
        Path | None,
        typer.Option("--audit-output", help="Optional CSV summary of every reset session."),
    ] = None,
) -> None:
    """Recover the operational flight from a raw flight log.

    SOURCE is the raw telemetry log, which may hold several power-cycle
    sessions. The longest session that passes through Launching, Floating, and
    Terminating in order is kept, rows without valid GPS are dropped, and the
    columns are renamed to canonical names. The result is written to the
    OUTPUT CSV.
    """

    frame = recover_operational_flight(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    if audit_output is not None:
        audit = audit_flight_segments(source)
        audit_output.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(audit_output, index=False)
        typer.echo(f"Wrote {len(audit)} reset-session audit rows to {audit_output}")
    typer.echo(f"Wrote {len(frame)} valid operational rows to {output}")


@app.command()
def clips(
    directory: Path,
    output: Path,
    order_by: Annotated[
        Literal["auto", "filename", "relative_time"],
        typer.Option(
            "--order-by",
            help="Clip order: auto, filename, or relative_time.",
        ),
    ] = "auto",
    timeline_by: Annotated[
        Literal["contiguous", "relative_mtime_end"],
        typer.Option(
            "--timeline-by",
            help="Video clock: concatenate clips or use relative mtime as each clip end.",
        ),
    ] = "contiguous",
    evict_source_cache: Annotated[
        bool,
        typer.Option(
            "--evict-source-cache",
            help="On macOS, return probed cloud files to placeholder state in batches.",
        ),
    ] = False,
    workers: Annotated[
        int,
        typer.Option(min=1, max=8, help="Concurrent ffprobe workers."),
    ] = 1,
    exclude_undecodable: Annotated[
        bool,
        typer.Option(
            "--exclude-undecodable",
            help="Audit and exclude clips with no decodable video instead of failing.",
        ),
    ] = False,
    excluded_output: Annotated[
        Path | None,
        typer.Option(
            "--excluded-output",
            help="Optional CSV audit of clips excluded as undecodable.",
        ),
    ] = None,
) -> None:
    """Inventory camera clips and place them on one video clock.

    Every .avi, .mp4, and .mov file in DIRECTORY is probed with ffprobe. Clips
    are ordered by --order-by (auto uses embedded creation times when every
    clip has one, else file modification times) and assigned start and end
    times on a continuous video clock. One row per usable clip is written to
    the OUTPUT CSV.
    """

    frame = inventory_clips(
        directory,
        order_by=order_by,
        timeline_by=timeline_by,
        evict_source_cache=evict_source_cache,
        workers=workers,
        exclude_undecodable=exclude_undecodable,
    )
    excluded = pd.DataFrame(frame.attrs.get("excluded_clips", []))
    if excluded_output is not None:
        excluded_output.parent.mkdir(parents=True, exist_ok=True)
        excluded.to_csv(excluded_output, index=False)
        typer.echo(f"Wrote {len(excluded)} excluded-clip audit rows to {excluded_output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    typer.echo(f"Wrote {len(frame)} usable clip records to {output}")


@app.command()
def sync(
    clips_csv: Path,
    output: Path,
    anchor_clip: Annotated[str, typer.Option("--anchor-clip")],
    anchor_offset_s: Annotated[float, typer.Option("--anchor-offset-s")],
    flight_elapsed_s: Annotated[int, typer.Option("--flight-elapsed-s")],
    event: Annotated[str, typer.Option()] = "verified_visual_anchor",
) -> None:
    """Anchor the video clock to the flight clock at one event.

    CLIPS_CSV is the output of "canyonbench clips". --anchor-clip names the
    clip that shows the event, --anchor-offset-s gives its time within that
    clip in seconds, and --flight-elapsed-s gives the flight-log second at
    which it happened. The resulting offset is written to the OUTPUT JSON.
    """

    anchor = compute_anchor(
        pd.read_csv(clips_csv), anchor_clip, anchor_offset_s, flight_elapsed_s, event
    )
    save_anchor(output, anchor)
    typer.echo(f"Flight offset: {anchor.flight_offset_s:.3f} s")


@app.command()
def extract(
    clips_csv: Path,
    sync_json: Path,
    output_dir: Path,
    execute: Annotated[
        bool, typer.Option("--execute", help="Run ffmpeg; default prints a plan.")
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Skip clips with a verified completion marker."),
    ] = False,
    evict_source_cache: Annotated[
        bool,
        typer.Option(
            "--evict-source-cache",
            help="On macOS, release cloud source cache after each completed batch.",
        ),
    ] = False,
    source_checksum_manifest: Annotated[
        Path | None,
        typer.Option(
            "--source-checksum-manifest",
            help="Optional JSON manifest of source clip SHA-256 values.",
        ),
    ] = None,
) -> None:
    """Extract one frame per flight second, or print the plan.

    CLIPS_CSV and SYNC_JSON are the outputs of "canyonbench clips" and
    "canyonbench sync". Frames are written to OUTPUT_DIR with the left third of
    each frame cropped away. Without --execute, the ffmpeg commands are printed
    and nothing is run.
    """

    commands = extract_clips(
        pd.read_csv(clips_csv),
        load_anchor(sync_json),
        output_dir,
        execute=execute,
        resume=resume,
        evict_source_cache=evict_source_cache,
        checksum_manifest=source_checksum_manifest,
    )
    if execute:
        typer.echo(f"Extraction complete for {len(commands)} clip records")
    else:
        for command in commands:
            typer.echo(shlex.join(command))


@app.command("name-frames")
def name_frames(
    clips_csv: Path,
    sync_json: Path,
    extracted_dir: Path,
    output_dir: Path,
    mode: Annotated[
        Literal["copy", "hardlink", "move"],
        typer.Option(help="Materialize named frames by copy, hardlink, or move."),
    ] = "copy",
) -> None:
    """Name extracted frames by flight second (img_SSSSSS.jpg).

    Frames in EXTRACTED_DIR are mapped to flight seconds with CLIPS_CSV and
    SYNC_JSON and placed in OUTPUT_DIR, together with naming_manifest.csv.
    Where clips overlap, the frame from the later clip is kept.
    """

    plan = plan_frame_names(extracted_dir, pd.read_csv(clips_csv), load_anchor(sync_json))
    materialize_frame_names(plan, output_dir, mode=mode)
    plan.to_csv(output_dir / "naming_manifest.csv", index=False)
    typer.echo(f"Named {len(plan)} frames")


@app.command("build-frames")
def build_frames(
    images_dir: Path,
    flight_csv: Path,
    output: Path,
    drop_unmatched: Annotated[
        bool,
        typer.Option(
            "--drop-unmatched",
            help="Exclude image seconds without valid telemetry instead of failing.",
        ),
    ] = False,
    unmatched_output: Annotated[
        Path | None,
        typer.Option(
            "--unmatched-output",
            help="Optional CSV audit of image seconds absent from telemetry.",
        ),
    ] = None,
) -> None:
    """Join frames to flight telemetry and measure image quality.

    Each img_SSSSSS.jpg in IMAGES_DIR is matched to the FLIGHT_CSV row with the
    same elapsed second. Frames outside the scored phases (Launching and
    Floating) are dropped, and brightness, contrast, sharpness, saturation, and
    clipping measures are added. The table is written to the OUTPUT CSV.
    """

    images = discover_frames(images_dir)
    flight = pd.read_csv(flight_csv)
    unmatched = images.loc[~images["elapsed_s"].isin(flight["elapsed_s"])].copy()
    if unmatched_output is not None:
        unmatched_output.parent.mkdir(parents=True, exist_ok=True)
        unmatched.to_csv(unmatched_output, index=False)
        typer.echo(f"Wrote {len(unmatched)} unmatched-frame audit rows to {unmatched_output}")
    frame = build_frames_table(images, flight, drop_unmatched=drop_unmatched)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    typer.echo(f"Wrote {len(frame)} joined aerial frames")


@app.command()
def sample(
    frames_csv: Path,
    output: Path,
    image_root: Annotated[Path | None, typer.Option()] = None,
    min_interval_s: Annotated[int, typer.Option()] = 60,
    distance_m: Annotated[float, typer.Option()] = 500,
    phash_distance: Annotated[int, typer.Option()] = 8,
    max_interval_s: Annotated[int | None, typer.Option()] = None,
    segment_max_duration_s: Annotated[
        int,
        typer.Option(
            min=60,
            help="Maximum contiguous trajectory-segment duration in seconds.",
        ),
    ] = 600,
) -> None:
    """Thin frames, assign segments, and assign geographic splits.

    FRAMES_CSV is the output of "canyonbench build-frames". Perceptual hashes
    are computed when missing (images are found by their image_path column or
    under --image-root). A frame is kept when at least --min-interval-s seconds
    (30 to 120) have passed since the last kept frame and the balloon has moved
    --distance-m metres or the perceptual hash has changed by more than
    --phash-distance bits; --max-interval-s, when set, forces a periodic keep.
    Kept frames are grouped into trajectory segments and assigned to splits by
    5 km geographic block, then written to the OUTPUT CSV.
    """

    frame = pd.read_csv(frames_csv)
    if "phash" not in frame:
        frame = add_perceptual_hashes(frame, image_root)
    raw_count = len(frame)
    frame = sample_frames(
        frame,
        distance_m=distance_m,
        phash_distance=phash_distance,
        min_interval_s=min_interval_s,
        max_interval_s=max_interval_s,
    )
    frame = assign_geographic_splits(assign_segments(frame, max_duration_s=segment_max_duration_s))
    frame.attrs["raw_frame_count"] = raw_count
    frame["sampling_raw_count"] = raw_count
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    typer.echo(f"Retained {len(frame)}/{raw_count} frames in {frame.segment_id.nunique()} segments")


@app.command()
def register(manifest_csv: Path, output_dir: Path, threshold_m: float) -> None:
    """Fit frame-to-map homographies and check them on held-out points.

    MANIFEST_CSV lists one frame per row with columns image and points_path,
    and optionally a per-frame threshold_m. A registration is reliable when its
    held-out RMSE, in metres, is at most the frame's threshold or, if none is
    given, THRESHOLD_M. Writes residuals.csv, and a homography JSON for every
    frame where a fit was found, to OUTPUT_DIR.
    """

    residuals = register_manifest(
        pd.read_csv(manifest_csv), output_dir=output_dir, default_threshold_m=threshold_m
    )
    typer.echo(f"Reliable registrations: {int(residuals.reliable.sum())}/{len(residuals)}")


@app.command("reference-chip")
def reference_chip(
    output: Path,
    west: Annotated[float, typer.Option(help="Western WGS84 longitude.")],
    south: Annotated[float, typer.Option(help="Southern WGS84 latitude.")],
    east: Annotated[float, typer.Option(help="Eastern WGS84 longitude.")],
    north: Annotated[float, typer.Option(help="Northern WGS84 latitude.")],
    width_px: Annotated[
        int,
        typer.Option(min=1, max=4000, help="Output width; USGS limits exports to 4000."),
    ] = 2000,
    height_px: Annotated[
        int,
        typer.Option(min=1, max=4000, help="Output height; USGS limits exports to 4000."),
    ] = 2000,
    year: Annotated[int, typer.Option(help="NAIP acquisition year to lock.")] = 2023,
    image_crs: Annotated[
        int,
        typer.Option(help="Metric output EPSG code; CanyonBench uses NAD83 / UTM zone 12N."),
    ] = 26912,
    force: Annotated[
        bool,
        typer.Option("--force", help="Replace an existing chip and provenance sidecar."),
    ] = False,
) -> None:
    """Download one USGS NAIP reference GeoTIFF with provenance.

    The chip covering the given WGS84 bounds is written to OUTPUT (.tif or
    .tiff) with a checksum and request record in OUTPUT.reference.json. An
    existing chip from an identical request is reused without a download.
    """

    request = ReferenceChipRequest(
        west=west,
        south=south,
        east=east,
        north=north,
        width_px=width_px,
        height_px=height_px,
        year=year,
        image_crs=image_crs,
    )
    metadata = fetch_reference_chip(request, output, force=force)
    action = "Using cached" if metadata["cache_hit"] else "Downloaded"
    typer.echo(f"{action} {output}")
    typer.echo(f"SHA-256: {metadata['artifact']['sha256']}")
    typer.echo(f"Provenance: {output.with_suffix(output.suffix + '.reference.json')}")


@app.command("build-release")
def build_release(frames_csv: Path, data_repository: Path, output_dir: Path) -> None:
    """Assemble the annotated frame release.

    FRAMES_CSV is the output of "canyonbench sample". DATA_REPOSITORY must hold
    adjudicated labels (labels/adjudicated/presence.jsonl and quality.jsonl,
    plus grid.jsonl for reliably registered frames), one mask PNG per frame in
    masks/adjudicated/, and registration/residuals.csv. Frames, masks,
    frames.csv, labels.jsonl, and release_manifest.json are written to
    OUTPUT_DIR.
    """

    release = assemble_release(pd.read_csv(frames_csv), data_repository, output_dir)
    typer.echo(f"Built release with {len(release)} frames")


@app.command("validate-release")
def validate_release_command(
    directory: Path,
    metadata_only: Annotated[bool, typer.Option("--metadata-only")] = False,
) -> None:
    """Validate a frame release (schemas, files, masks, leakage).

    Every issue found in the release at DIRECTORY is printed. The command exits
    with status 1 if any error is found. --metadata-only skips the checks that
    need frame and mask files on disk.
    """

    issues = validate_release(directory, require_files=not metadata_only)
    for issue in issues:
        suffix = f" [{issue.image}]" if issue.image else ""
        typer.echo(f"{issue.severity.upper()} {issue.code}: {issue.message}{suffix}")
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        raise typer.Exit(code=1)
    typer.echo("Release validation passed")


@app.command("run")
def run_command(config: Path) -> None:
    """Run the structured probes against every configured model.

    CONFIG is a run configuration YAML (see configs/run.example.yaml).
    Predictions are appended to predictions.jsonl in the configured output
    directory; requests already recorded there are skipped, so an interrupted
    run resumes where it stopped.
    """

    path = run_benchmark(load_run_config(config))
    typer.echo(f"Predictions: {path}")


@app.command()
def score(
    release_dir: Path,
    predictions: Path,
    output: Path,
    bootstrap_iterations: Annotated[int, typer.Option(min=100)] = 2000,
    seed: Annotated[int, typer.Option()] = 2026,
) -> None:
    """Score real-flight predictions with bootstrap intervals.

    PREDICTIONS is the predictions.jsonl from "canyonbench run" and RELEASE_DIR
    the release it was run on. Metrics are written to the OUTPUT JSON and
    printed.
    """

    metrics = load_and_score(
        str(release_dir / "frames.csv"),
        str(predictions),
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )
    write_json(output, metrics)
    typer.echo(json.dumps(metrics, indent=2))


@trace_app.command("discover-sites")
def trace_discover_sites(
    config: Path,
    output: Path,
    cache_dir: Annotated[
        Path,
        typer.Option(help="Reusable cache for low-resolution discovery products."),
    ] = Path("cache/site-discovery"),
) -> None:
    """Discover a quota-balanced pool of candidate site centers.

    CONFIG is the source acquisition config (configs/trace_sources.yaml). The
    candidate manifest is written to OUTPUT (YAML).
    """

    from canyonbench.trace.acquisition import discover_candidates, write_candidate_manifest
    from canyonbench.trace.config import load_source_acquisition_config

    policy = load_source_acquisition_config(config)
    candidates = discover_candidates(policy, cache_dir.resolve())
    write_candidate_manifest(output.resolve(), candidates)
    typer.echo(f"Discovered {len(candidates)} candidate sites into {output.resolve()}")


@trace_app.command("acquire-sources")
def trace_acquire_sources(
    config: Path,
    candidates: Path,
    source_root: Path,
    output_manifest: Path,
    report: Path,
    flight_source: Annotated[
        Path | None,
        typer.Option(
            help="Optional flight log whose checksum is frozen into every source manifest."
        ),
    ] = None,
    start: Annotated[int, typer.Option(min=0)] = 0,
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", help="Stop at the first remote-source failure."),
    ] = False,
) -> None:
    """Acquire aligned imagery, masks, detector layers, and terrain.

    CONFIG is the source acquisition config and CANDIDATES the manifest from
    "trace discover-sites". Site bundles are written under SOURCE_ROOT, every
    valid site is listed in OUTPUT_MANIFEST, and per-candidate progress and
    failures are recorded in the REPORT JSON. Sites already acquired are
    skipped, so the command resumes. --start and --limit select a slice of the
    candidate list for chunked runs.
    """

    from canyonbench.trace.acquisition import acquire_candidates
    from canyonbench.trace.config import (
        load_candidate_seeds,
        load_source_acquisition_config,
    )

    policy = load_source_acquisition_config(config)
    seeds = load_candidate_seeds(candidates)
    completed = acquire_candidates(
        seeds,
        policy,
        source_root.resolve(),
        output_manifest.resolve(),
        report.resolve(),
        flight_source_path=flight_source.resolve() if flight_source is not None else None,
        start=start,
        limit=limit,
        continue_on_error=not fail_fast,
        progress=typer.echo,
    )
    typer.echo(f"Materialized {len(completed)} source sites in this invocation")
    typer.echo(f"Prepared-site manifest: {output_manifest.resolve()}")
    typer.echo(f"Acquisition report: {report.resolve()}")


@trace_app.command("build")
def trace_build(
    config: Path,
    calibration: Annotated[
        Path | None,
        typer.Option(help="Override path to the frozen real-flight quality JSON."),
    ] = None,
    smoke: Annotated[
        bool,
        typer.Option(
            "--smoke", help="Allow a sub-quota site manifest for local integration tests."
        ),
    ] = False,
) -> None:
    """Render the clean and degraded views and every intervention.

    CONFIG is the project config (configs/trace.yaml). The dataset is written
    to the output root named in the config.
    """

    from canyonbench.trace.config import load_project_config, load_sites
    from canyonbench.trace.render import build_dataset

    project = load_project_config(config)
    sites = load_sites(project.dataset.site_manifest)
    output = build_dataset(
        project,
        sites,
        calibration_path=calibration,
        enforce_quota=not smoke,
    )
    typer.echo(f"Procedural dataset: {output}")


@trace_app.command("select-sites")
def trace_select_sites(
    candidates: Path,
    config: Path,
    output: Path,
    attempts: Annotated[int, typer.Option(min=1)] = 1000,
) -> None:
    """Gate candidates and select the independent 120-site cohort.

    CANDIDATES is an acquired-site manifest and CONFIG the project config.
    --attempts sets how many deterministic selection attempts are made. The
    selected sites are written to OUTPUT (YAML) and every gate result to
    OUTPUT with the suffix .gates.json.
    """

    from canyonbench.trace.config import load_project_config, load_sites
    from canyonbench.trace.selection import select_sites, write_selection

    project = load_project_config(config)
    selected, gates = select_sites(
        load_sites(candidates),
        project.dataset,
        attempts=attempts,
    )
    write_selection(output, selected, gates)
    typer.echo(f"Selected {len(selected)} independent sites into {output}")
    typer.echo(f"Candidate gate report: {output.with_suffix('.gates.json')}")


@trace_app.command("merge-sites")
def trace_merge_sites(
    output: Path,
    chunks: Annotated[list[Path], typer.Argument(help="Per-chunk acquisition manifests.")],
) -> None:
    """Combine chunked acquisition manifests into one manifest.

    A site present in several CHUNKS must be identical in each. The merged
    manifest is written to OUTPUT.
    """

    from canyonbench.trace.selection import merge_site_manifests

    report = merge_site_manifests(output, chunks)
    typer.echo(json.dumps(report, indent=2))


@trace_app.command("gate-ablations")
def trace_gate_ablations(config: Path, output: Path) -> None:
    """Re-run the site gates under each preregistered ablation.

    The ablations compare consensus with single-source masks, strict with
    relaxed date alignment, a 2 px with a 3 px road-width gate, and gating with
    and without the exclusion detector. CONFIG is the project config; the
    report is written to the OUTPUT JSON.
    """

    from canyonbench.trace.ablations import write_gate_ablation_report
    from canyonbench.trace.config import load_project_config, load_sites

    project = load_project_config(config)
    sites = load_sites(project.dataset.site_manifest)
    write_gate_ablation_report(sites, project.dataset, output)
    typer.echo(f"Gate ablations: {output}")


@trace_app.command("instrument-v1")
def trace_instrument_v1(
    image: Path,
    output_dir: Path,
    widths: Annotated[
        str,
        typer.Option(help="Comma-separated apparent widths in pixels."),
    ] = "0.5,0.75,1,1.5,2,3,4,6",
) -> None:
    """Generate the V1 positive control: synthetic roads of known width.

    A photometrically matched road is inserted into IMAGE, which should contain
    no road, once per width in --widths. The images, their masks, and
    manifest.json are written to OUTPUT_DIR.
    """

    from canyonbench.trace.instruments import build_synthetic_width_series

    parsed = [float(value.strip()) for value in widths.split(",") if value.strip()]
    rows = build_synthetic_width_series(image, output_dir, parsed)
    write_json(output_dir / "manifest.json", rows)
    typer.echo(f"V1 synthetic controls: {len(rows)} -> {output_dir}")


@trace_app.command("instrument-v1-run")
def trace_instrument_v1_run(
    config: Path,
    negative_image: Path,
    output_dir: Path,
    models: Annotated[
        list[str] | None,
        typer.Option("--model", help="Repeat to run a subset; default is the full roster."),
    ] = None,
) -> None:
    """Run and score the V1 controls through the model roster.

    CONFIG is the trace run config and NEGATIVE_IMAGE the road-free base image.
    Predictions and metrics.json are written to OUTPUT_DIR; the scores are
    also printed.
    """

    from canyonbench.trace.config import load_trace_run_config
    from canyonbench.trace.positive_control import (
        run_positive_control,
        score_positive_control,
    )

    predictions = run_positive_control(
        load_trace_run_config(config),
        negative_image,
        output_dir,
        model_ids=models,
    )
    result = score_positive_control(predictions, output_dir / "metrics.json")
    typer.echo(json.dumps(result, indent=2))


@trace_app.command("instrument-v2")
def trace_instrument_v2(dataset_dir: Path, output: Path) -> None:
    """Run the V2 audit of how detectable the intervention edits are.

    For each intervention operator (O1-O4), a group-cross-validated classifier
    tries to tell untouched, target-edited, and distractor-edited views apart
    in the dataset at DATASET_DIR. The report is written to the OUTPUT JSON and
    printed.
    """

    from canyonbench.trace.instruments import dataset_edit_detectability_audit

    report = dataset_edit_detectability_audit(dataset_dir)
    write_json(output, report)
    typer.echo(json.dumps(report, indent=2))


@trace_app.command("compute-check")
def trace_compute_check(
    role: Annotated[
        Literal["cpu", "gpu", "api"],
        typer.Option(
            help=(
                "Host role: cpu (dataset construction), gpu (self-served models), "
                "or api (models reached over OpenRouter)."
            )
        ),
    ],
    dataset_dir: Annotated[Path | None, typer.Option(help="Frozen dataset root to verify.")] = None,
    storage_root: Annotated[
        Path | None,
        typer.Option(
            help="Persistent filesystem root on a gpu host. Default: /lambda/canyonbench."
        ),
    ] = None,
    output: Annotated[Path | None, typer.Option(help="Optional JSON report path.")] = None,
) -> None:
    """Check that this host is ready for its role.

    Every role reports whether ffmpeg and gdalinfo are available; the api role
    also requires OPENROUTER_API_KEY. The gpu role checks the persistent
    filesystem, free space, CUDA devices, native bfloat16 support, and vLLM.
    With --dataset-dir, the dataset index must exist. Prints one line per check
    and exits with status 1 if a blocking check fails.
    """

    from canyonbench.compute import compute_check

    required = ("OPENROUTER_API_KEY",) if role == "api" else ()
    report = compute_check(
        role=role,
        storage_root=storage_root,
        dataset_dir=dataset_dir,
        required_env=required,
    )
    for check in report["checks"]:
        mark = "ok  " if check["ok"] else ("FAIL" if check["blocking"] else "warn")
        typer.echo(f"{mark} {check['name']:34} {check['detail']}")
    if output:
        write_json(output, report)
    typer.echo("READY" if report["ready"] else f"BLOCKED: {report['blocking_failures']}")
    if not report["ready"]:
        raise typer.Exit(code=1)


@trace_app.command("vllm-profile")
def trace_vllm_profile(
    vram_gb: Annotated[
        float | None,
        typer.Option(help="Override detected device memory, in GB."),
    ] = None,
    server_args: Annotated[
        bool, typer.Option("--server-args", help="Emit api_server flags instead of JSON.")
    ] = False,
) -> None:
    """Print the vLLM serving profile for this device.

    The profile is chosen from the memory of the smallest visible CUDA device,
    or from --vram-gb when given.
    """

    from canyonbench.compute import serving_profile

    if vram_gb is None:
        from canyonbench.compute import _device_report

        devices = _device_report()["devices"]
        if not devices:
            typer.echo("No CUDA device detected; pass --vram-gb to compute a profile.", err=True)
            raise typer.Exit(code=1)
        vram_gb = min(float(device["vram_gb"]) for device in devices)
    profile = serving_profile(vram_gb)
    if server_args:
        typer.echo(shlex.join(profile.as_server_args()))
        return
    typer.echo(json.dumps({"vram_gb": profile.vram_gb, **profile.as_vllm_kwargs()}, indent=2))


@trace_app.command("merge-runs")
def trace_merge_runs(
    predictions: Annotated[list[Path], typer.Argument(help="Per-host predictions.jsonl files.")],
    output: Annotated[Path, typer.Option(help="Merged predictions.jsonl path.")],
) -> None:
    """Merge per-host prediction logs into one file for scoring.

    Typically one log comes from the gpu host and one from the api host.
    Identical duplicate rows are dropped; the same request with different
    answers is an error. Each host's run manifest is merged beside OUTPUT.
    """

    from canyonbench.trace.merge import merge_predictions

    report = merge_predictions(predictions, output)
    typer.echo(json.dumps(report, indent=2))


@trace_app.command("fidelity-report")
def trace_fidelity_report(
    dataset_dir: Path,
    output: Annotated[Path | None, typer.Option(help="Optional JSON report path.")] = None,
) -> None:
    """Report the relief displacement that the renderer omits.

    A point dh above the reference plane is imaged radially outward by
    d = r * dh / H. The per-view values stored in the dataset at DATASET_DIR
    are aggregated into a JSON report (default:
    DATASET_DIR/relief_displacement.json), and a summary is printed.
    """

    from canyonbench.trace.fidelity import dataset_relief_report

    destination = output or dataset_dir / "relief_displacement.json"
    report = dataset_relief_report(dataset_dir, destination)
    summary = {key: value for key, value in report.items() if key != "views"}
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"Relief-displacement report: {destination}")


@trace_app.command("calibrate-quality")
def trace_calibrate_quality(
    frames_dir: Path,
    output: Path,
    pattern: Annotated[str, typer.Option(help="Recursive frame glob.")] = "*.jpg",
) -> None:
    """Measure degradation statistics from real balloon frames.

    Every file under FRAMES_DIR (recursively) matching --pattern is measured,
    and the quantiles used to sample realistic degradations are written to the
    OUTPUT JSON.
    """

    from canyonbench.trace.degradation import calibrate_from_frames

    paths = sorted(path for path in frames_dir.rglob(pattern) if path.is_file())
    calibration = calibrate_from_frames(paths)
    write_json(output, calibration.model_dump(mode="json"))
    typer.echo(f"Calibrated {len(paths)} frames into {output}")


@trace_app.command("validate")
def trace_validate(
    directory: Path,
    config: Annotated[Path | None, typer.Option(help="Optional project config.")] = None,
    skip_interventions: Annotated[bool, typer.Option("--skip-interventions")] = False,
    output: Annotated[Path | None, typer.Option(help="Optional JSON report.")] = None,
) -> None:
    """Validate a rendered dataset and its interventions.

    Checks the dataset at DIRECTORY, against the project --config when given.
    --skip-interventions skips the intervention-coverage checks. Prints the
    report and exits with status 1 if validation fails.
    """

    from canyonbench.trace.config import load_project_config
    from canyonbench.trace.validation import validate_dataset, validation_report

    project = load_project_config(config) if config else None
    report = validation_report(
        validate_dataset(
            directory,
            project=project,
            require_interventions=not skip_interventions,
        )
    )
    if output:
        write_json(output, report)
    typer.echo(json.dumps(report, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=1)


@trace_app.command("audit-sample")
def trace_audit_sample(
    dataset_dir: Path,
    output: Path,
    auditor_1: Annotated[str, typer.Option()] = "auditor_1",
    auditor_2: Annotated[str, typer.Option()] = "auditor_2",
    fraction: Annotated[float, typer.Option(min=0.05, max=0.1)] = 0.1,
) -> None:
    """Create the two-auditor audit sheet for a stratified sample.

    --fraction (0.05 to 0.1) of the clean views in DATASET_DIR are sampled
    across strata, and each is listed once per auditor in the OUTPUT CSV. The
    audit records objective checks; it is not semantic annotation.
    """

    from canyonbench.trace.audit import create_audit_sample

    path = create_audit_sample(
        dataset_dir,
        output,
        fraction=fraction,
        auditors=(auditor_1, auditor_2),
    )
    typer.echo(f"Audit sheet: {path}")


@trace_app.command("audit-summary")
def trace_audit_summary(
    source: Path,
    output: Path,
    dataset_dir: Annotated[
        Path | None,
        typer.Option(help="Frozen dataset root; adds the human extinction-band validation."),
    ] = None,
) -> None:
    """Summarize a completed audit: agreement and failure votes.

    SOURCE is the filled-in audit CSV. With --dataset-dir, the audit is also
    checked against the extinction band. The summary is written to the
    OUTPUT JSON and printed.
    """

    from canyonbench.trace.audit import extinction_band_validation, load_audit, summarize_audit

    records = load_audit(source)
    summary = summarize_audit(records)
    if dataset_dir is not None:
        summary["extinction_band_validation"] = extinction_band_validation(records, dataset_dir)
    write_json(output, summary)
    typer.echo(json.dumps(summary, indent=2))


@trace_app.command("run")
def trace_run(
    config: Path,
    only_model: Annotated[
        list[str] | None,
        typer.Option(help="Restrict this invocation to named roster models (repeatable)."),
    ] = None,
    shard: Annotated[
        str | None,
        typer.Option(
            help=(
                "Run one slice of the work as INDEX/COUNT, e.g. 0/4, so several "
                "processes can share a model. Views are partitioned whole, so a "
                "view's tiers stay together; results are keyed by content hash, "
                "so shards never duplicate a paid call."
            )
        ),
    ] = None,
    dataset_dir: Annotated[
        Path | None, typer.Option(help="Override the dataset root for this host.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Override the run output directory for this host.")
    ] = None,
) -> None:
    """Run the Tier A, B, and C model queries.

    CONFIG is the trace run config (configs/trace_run.frozen.yaml). Results are
    appended to the predictions log in the output directory, and requests
    already recorded there are skipped, so the command resumes.
    """

    from canyonbench.trace.config import load_run_config_for_host
    from canyonbench.trace.runner import run_trace

    loaded = load_run_config_for_host(config, dataset_dir=dataset_dir, output_dir=output_dir)
    parsed_shard: tuple[int, int] | None = None
    if shard is not None:
        try:
            index_text, count_text = shard.split("/", 1)
            parsed_shard = (int(index_text), int(count_text))
        except ValueError as exc:
            raise typer.BadParameter("--shard must look like 0/4") from exc
        if not 0 <= parsed_shard[0] < parsed_shard[1]:
            raise typer.BadParameter("--shard index must be less than its count")
    path = run_trace(loaded, only_models=only_model, shard=parsed_shard)
    typer.echo(f"Trace predictions: {path}")


@trace_app.command("plan-run")
def trace_plan_run(
    config: Path,
    output: Path | None = None,
    price_pilot: Annotated[
        Path | None,
        typer.Option(help="Optional price_pilot.json; re-prices the plan from measured tokens."),
    ] = None,
) -> None:
    """Count a run's paid calls and cost before starting it.

    CONFIG is the trace run config. The plan is written to --output (default:
    call_plan.json in the run output directory) and printed. Exits with status
    1 if the nominal plan exceeds the configured request cap.
    """

    from canyonbench.trace.config import load_trace_run_config
    from canyonbench.trace.planning import write_call_plan

    loaded = load_trace_run_config(config)
    destination = output or loaded.output_dir / "call_plan.json"
    observed = None
    if price_pilot is not None:
        measured = read_json(price_pilot)
        observed = measured.get("observed_tokens_per_call") or None
    plan = write_call_plan(loaded, destination, observed_tokens=observed)
    typer.echo(json.dumps(plan, indent=2))
    if not plan["nominal_fits_request_cap"]:
        raise typer.Exit(code=1)


@trace_app.command("price-pilot")
def trace_price_pilot(
    config: Path,
    calls: Annotated[int, typer.Option(min=1, help="Real calls per model.")] = 50,
    include_unmetered: Annotated[
        bool, typer.Option("--include-unmetered", help="Also smoke-test free endpoints.")
    ] = False,
    output_dir: Annotated[
        Path | None, typer.Option(help="Optional pilot output directory.")
    ] = None,
    dataset_dir: Annotated[
        Path | None, typer.Option(help="Override the dataset root for this host.")
    ] = None,
) -> None:
    """Measure per-call tokens and cost, then re-project the run.

    A small sample of real calls is made for each metered model, under a cap
    of 5 percent of the run's cost cap. Prints the report and exits with status
    1 if the re-projected run would exceed the cost cap.
    """

    from canyonbench.trace.config import load_run_config_for_host
    from canyonbench.trace.pilot import run_price_pilot

    loaded = load_run_config_for_host(config, dataset_dir=dataset_dir)
    report = run_price_pilot(
        loaded,
        calls_per_model=calls,
        include_unmetered=include_unmetered,
        output_dir=output_dir,
    )
    typer.echo(json.dumps(report, indent=2))
    if not report["authorized"]:
        raise typer.Exit(code=1)


@trace_app.command("score")
def trace_score(
    dataset_dir: Path,
    predictions: Path,
    output: Path,
    bootstrap_iterations: Annotated[int, typer.Option(min=0)] = 2000,
    seed: int = 2026,
    cave_decisions: Annotated[
        Path | None, typer.Option(help="Optional frozen CAVE decision JSONL.")
    ] = None,
    cave_ablations: Annotated[
        Path | None, typer.Option(help="Optional frozen CAVE component-ablation JSONL.")
    ] = None,
    cave_frontier: Annotated[
        Path | None,
        typer.Option(help="Optional development-only CAVE frontier JSON."),
    ] = None,
) -> None:
    """Compute performance, localization, causal, and uncertainty metrics.

    PREDICTIONS is the (merged) predictions log for the dataset at DATASET_DIR.
    Metrics are written to the OUTPUT JSON and per-prediction rows to OUTPUT
    with the suffix .rows.csv. The optional CAVE inputs add the CAVE results.
    """

    from canyonbench.trace.metrics import score_trace

    result = score_trace(
        dataset_dir,
        predictions,
        output,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
        cave_decisions=cave_decisions,
        cave_ablations=cave_ablations,
        cave_frontier_path=cave_frontier,
    )
    typer.echo(json.dumps(result, indent=2))


@trace_app.command("cave-tune")
def trace_cave_tune(
    dataset_dir: Path,
    predictions: Path,
    output: Path,
) -> None:
    """Tune CAVE thresholds on the development split only.

    The thresholds are written to the OUTPUT JSON and the tuning frontier to
    OUTPUT with the suffix .frontier.json.
    """

    from canyonbench.trace.cave_pipeline import tune_from_run

    thresholds = tune_from_run(dataset_dir, predictions, output)
    typer.echo(json.dumps(thresholds.model_dump(mode="json"), indent=2))
    typer.echo(f"Frontier: {output.with_name(f'{output.stem}.frontier.json')}")


@trace_app.command("cave-apply")
def trace_cave_apply(
    dataset_dir: Path,
    predictions: Path,
    thresholds: Path,
    output: Path,
) -> None:
    """Apply frozen CAVE thresholds to every split without re-tuning.

    THRESHOLDS is the JSON from "trace cave-tune". Decisions are written to
    OUTPUT (JSONL).
    """

    from canyonbench.io import read_json
    from canyonbench.trace.cave_pipeline import apply_from_run
    from canyonbench.trace.schemas import CaveThresholds

    config = CaveThresholds.model_validate(read_json(thresholds))
    decisions = apply_from_run(dataset_dir, predictions, config, output)
    typer.echo(f"CAVE decisions: {len(decisions)} -> {output}")


@trace_app.command("cave-ablations")
def trace_cave_ablations(
    dataset_dir: Path,
    predictions: Path,
    thresholds: Path,
    output: Path,
) -> None:
    """Apply full CAVE and each single-component variant.

    Variants are full, necessity-only, sufficiency-only, and nuisance-only,
    all with the frozen THRESHOLDS. Records are written to OUTPUT (JSONL).
    """

    from canyonbench.io import read_json
    from canyonbench.trace.cave_pipeline import component_ablations_from_run
    from canyonbench.trace.schemas import CaveThresholds

    config = CaveThresholds.model_validate(read_json(thresholds))
    records = component_ablations_from_run(
        dataset_dir,
        predictions,
        config,
        output,
    )
    typer.echo(f"CAVE component-ablation records: {len(records)} -> {output}")


@trace_app.command("reference-baselines")
def trace_reference_baselines(dataset_dir: Path, output: Path) -> None:
    """Write the V5 always, base-rate, and geographic-prior baselines.

    Baselines are fitted on the development split of the dataset at
    DATASET_DIR, and their predictions are written to the OUTPUT CSV.
    """

    from canyonbench.io import read_json
    from canyonbench.trace.baselines import deterministic_baselines

    frame = deterministic_baselines(read_json(dataset_dir / "index.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    typer.echo(f"Reference baseline rows: {len(frame)} -> {output}")


@trace_app.command("extinction-figure")
def trace_extinction_figure(dataset_dir: Path, output_dir: Path) -> None:
    """Plot ground sample distance and feature extinction by altitude.

    Writes the figure and the extinction ladder (CSV and LaTeX) for the dataset
    at DATASET_DIR to OUTPUT_DIR.
    """

    from canyonbench.trace.reporting import build_extinction_figure

    outputs = build_extinction_figure(dataset_dir, output_dir)
    typer.echo(f"Extinction artifacts: {len(outputs)} -> {output_dir}")


@trace_app.command("report")
def trace_report(
    metrics: Path,
    rows: Path,
    output_dir: Path,
    dataset_dir: Annotated[
        Path | None,
        typer.Option(help="Frozen dataset root; adds the GSD/extinction instrument figure."),
    ] = None,
) -> None:
    """Write summary tables and diagnostic figures for a scored run.

    METRICS is the JSON from "trace score" and ROWS the .rows.csv written
    beside it. Outputs go to OUTPUT_DIR.
    """

    from canyonbench.trace.reporting import build_extinction_figure, build_report

    outputs = build_report(metrics, rows, output_dir)
    if dataset_dir is not None:
        outputs.extend(build_extinction_figure(dataset_dir, output_dir))
    typer.echo(f"Report artifacts: {len(outputs)} -> {output_dir}")


@trace_app.command("release")
def trace_release(dataset_dir: Path, output_dir: Path) -> None:
    """Build the public release and the hash-only test escrow.

    Development and validation bundles from DATASET_DIR are copied into the
    public release under OUTPUT_DIR; test views are recorded only by hash.
    """

    from canyonbench.trace.release import build_release

    public, escrow = build_release(dataset_dir, output_dir)
    typer.echo(f"Public release: {public}")
    typer.echo(f"Private test escrow manifest: {escrow}")


@trace_app.command("release-validate")
def trace_release_validate(public_dir: Path, escrow_dir: Path) -> None:
    """Re-hash and validate a built public release and its escrow.

    The file inventory of PUBLIC_DIR must match the files on disk exactly, every
    path must stay inside the release, and every file must match its recorded
    SHA-256 and size. The escrow manifest in ESCROW_DIR is schema-checked.
    Prints file, view, site, and escrow counts.
    """

    from canyonbench.trace.release import validate_built_release

    result = validate_built_release(public_dir, escrow_dir)
    typer.echo(json.dumps(result, indent=2))


@trace_app.command("align-raster")
def trace_align_raster(
    source: Path,
    reference: Path,
    output: Path,
    continuous: Annotated[
        bool, typer.Option("--continuous", help="Use bilinear resampling for a DEM.")
    ] = False,
) -> None:
    """Reproject a mask, detector score, or DEM onto an imagery pixel grid.

    SOURCE is resampled onto the grid of REFERENCE and written to OUTPUT.
    Nearest-neighbour resampling is used unless --continuous is given.
    """

    from canyonbench.trace.sources import align_raster_to_reference

    align_raster_to_reference(source, reference, output, categorical=not continuous)
    typer.echo(f"Aligned raster: {output}")


@trace_app.command("rasterize-geojson")
def trace_rasterize_geojson(
    source: Path,
    reference: Path,
    output: Path,
    all_touched: Annotated[bool, typer.Option("--all-touched")] = False,
) -> None:
    """Rasterize a GeoJSON feature layer onto an imagery pixel grid.

    Features in SOURCE are burned into a binary mask on the grid of REFERENCE
    and written to OUTPUT. --all-touched marks every pixel a feature touches.
    """

    from canyonbench.io import read_json
    from canyonbench.trace.sources import rasterize_geojson

    rasterize_geojson(read_json(source), reference, output, all_touched=all_touched)
    typer.echo(f"Rasterized mask: {output}")


if __name__ == "__main__":
    app()
