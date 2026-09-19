"""Does a model's grounding commute with the imaging transform? (App. Equivariance under the
Imaging Transform.)

Two views of one site are related by a homography that is composed rather than estimated: each
view's ``PixelWindow.homography`` comes from ``camera_window``, so ``a_to_b`` is exact and
carries no registration error. That is what makes the question answerable on rendered views
and not on collected imagery.

For each pair, the cells a model named in view A are carried into view B through that transform
and their overlap with the cells it named in view B is scored. ``lift`` is the overlap minus a
matched-size random baseline, so a model cannot score by naming half the frame; ``lift`` is the
number to report. Pairs are either a viewpoint change (same altitude, other geometry) or a
scale change (same geometry, other altitude).

This analysis uses the main run, not the follow-up data: the rendered dataset (with its
``../sources/<site>/imagery.tif`` rasters) and the main-run predictions. Writes the report and a
``.records.json`` file with every scored pair next to it.

Usage:
    python -m experiments.analysis.equivariance_report --dataset-dir DATASET_DIR \
        --predictions PREDICTIONS.jsonl --output EQUIVARIANCE.json
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path
from typing import Any

from canyonbench.io import iter_jsonl, read_json, write_json
from canyonbench.trace.equivariance import CellGrid, ViewPair, grounding_equivariance
from canyonbench.trace.geometry import camera_window
from canyonbench.trace.schemas import CameraSpec

CAMERA_FIELDS = (
    "longitude",
    "latitude",
    "altitude_agl_m",
    "horizontal_fov_deg",
    "width_px",
    "height_px",
    "pitch_deg",
    "yaw_deg",
    "source_crs",
)


def _altitude(view_id: str) -> str:
    parts = view_id.split("_")
    return parts[1] if len(parts) > 1 else "?"


def _geometry(view_id: str) -> str:
    return "oblique" if view_id.endswith("oblique") else "nadir"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-draws", type=int, default=256)
    arguments = parser.parse_args()

    dataset = arguments.dataset_dir
    index = read_json(dataset / "index.json")
    manifest_of = {(r["site_id"], r["view_id"]): r["manifest_path"] for r in index}

    # Answers keyed by the view, so a pair is a lookup rather than a scan.
    answers: dict[tuple[str, str, str, int], dict[str, list[str]]] = collections.defaultdict(dict)
    for row in iter_jsonl(arguments.predictions):
        request = row.get("request") or {}
        response = row.get("response")
        if not response or row.get("format_failure"):
            continue
        cells = response.get("evidence_cells") or []
        if not cells:
            continue
        key = (
            str(request.get("model")),
            str(request.get("site_id")),
            str(request.get("target_class")),
            int(request.get("grid_size") or 0),
        )
        answers[key][str(request.get("view_id"))] = [str(c) for c in cells]

    import rasterio

    homographies: dict[tuple[str, str], Any] = {}
    grids: dict[tuple[str, str, int], CellGrid] = {}
    rasters: dict[str, Any] = {}

    def window_for(site: str, view: str, grid_size: int) -> tuple[Any, CellGrid] | None:
        if (site, view) not in homographies:
            path = manifest_of.get((site, view))
            if path is None:
                return None
            camera_raw = read_json(dataset / path)["camera"]
            camera = CameraSpec(**{k: camera_raw[k] for k in CAMERA_FIELDS if k in camera_raw})
            source = dataset.parent / "sources" / site / "imagery.tif"
            if not source.is_file():
                return None
            if site not in rasters:
                rasters[site] = rasterio.open(source)
            homographies[(site, view)] = camera_window(rasters[site], camera).homography
            grids[(site, view, grid_size)] = CellGrid(grid_size, camera.width_px, camera.height_px)
        if (site, view, grid_size) not in grids:
            camera_raw = read_json(dataset / manifest_of[(site, view)])["camera"]
            grids[(site, view, grid_size)] = CellGrid(
                grid_size, int(camera_raw["width_px"]), int(camera_raw["height_px"])
            )
        return homographies[(site, view)], grids[(site, view, grid_size)]

    records: list[dict[str, Any]] = []
    skipped = 0
    for (model, site, target_class, grid_size), by_view in answers.items():
        views = sorted(by_view)
        for i, view_a in enumerate(views):
            for view_b in views[i + 1 :]:
                # Two kinds of transform: same altitude / different geometry is a
                # pure viewpoint change; same geometry / different altitude is a
                # pure scale change. Mixed pairs confound the two.
                same_alt = _altitude(view_a) == _altitude(view_b)
                same_geom = _geometry(view_a) == _geometry(view_b)
                if same_alt == same_geom:
                    continue
                kind = "viewpoint" if same_alt else "scale"
                first = window_for(site, view_a, grid_size)
                second = window_for(site, view_b, grid_size)
                if first is None or second is None:
                    skipped += 1
                    continue
                pair = ViewPair(source_to_a=first[0], source_to_b=second[0])
                scores = grounding_equivariance(
                    by_view[view_a],
                    by_view[view_b],
                    pair,
                    first[1],
                    second[1],
                    baseline_draws=arguments.baseline_draws,
                )
                records.append(
                    {
                        "model": model,
                        "site_id": site,
                        "target_class": target_class,
                        "grid_size": grid_size,
                        "view_a": view_a,
                        "view_b": view_b,
                        "pair_kind": kind,
                        **scores,
                    }
                )

    for handle in rasters.values():
        handle.close()

    def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
        lifts = [r["lift"] for r in rows if r["lift"] == r["lift"]]
        eq = [r["equivariance"] for r in rows]
        return {
            "pairs": float(len(rows)),
            "mean_equivariance": float(statistics.fmean(eq)) if eq else float("nan"),
            "mean_lift": float(statistics.fmean(lifts)) if lifts else float("nan"),
            "median_lift": float(statistics.median(lifts)) if lifts else float("nan"),
            "mean_cells_left_frame": float(statistics.fmean([r["cells_left_frame"] for r in rows]))
            if rows
            else float("nan"),
        }

    by_model: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_model_kind: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        by_model[record["model"]].append(record)
        by_model_kind[f"{record['model']}|{record['pair_kind']}"].append(record)

    report = {
        "schema_version": "4.2.0",
        "pairs_scored": len(records),
        "pairs_skipped_missing_source": skipped,
        "note": (
            "lift = equivariance minus a matched-size random-cell baseline; the "
            "view-to-view homography is composed from both camera windows, never "
            "estimated, so no registration error enters the measurement"
        ),
        "by_model": {model: summarise(rows) for model, rows in sorted(by_model.items())},
        "by_model_and_pair_kind": {
            key: summarise(rows) for key, rows in sorted(by_model_kind.items())
        },
    }
    write_json(arguments.output, report)
    write_json(arguments.output.with_suffix(".records.json"), records)
    print(json.dumps({k: v for k, v in report.items() if k != "by_model_and_pair_kind"}, indent=2))
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
