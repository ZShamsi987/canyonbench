"""Shared helpers for the follow-up experiment scripts.

Every script reads a checkout of the ``canyonbench-data`` repository, called the data root. It is
taken from ``--data-root``, else from the ``CANYONBENCH_DATA`` environment variable, else from a
``canyonbench-data`` directory next to this repository. The follow-up files live under
``<data root>/followup`` and the blinded human audit under ``<data root>/audit``; both layouts
are described in their README files.

This module holds only code that several scripts share verbatim: data-root resolution, file
loading, the Wilson interval, AUROC, the evidence-cell helpers, and the randomised-tie
threshold used by the guard analyses.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

Row = dict[str, Any]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT_ENV = "CANYONBENCH_DATA"

GRID = 6
"""The evidence grid is GRID x GRID cells, written "row,column" and zero-indexed."""

NEUTRAL_PROMPT = "neutral_presence_v4"

MODELS = (
    "anthropic/claude-opus-5",
    "google/gemini-3.1-pro-preview",
    "openai/gpt-5.6-sol",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "qwen/qwen3.8-max-0902",
    "qwen/qwen3-vl-8b-instruct",
)
"""Follow-up roster in the order prediction files are read: the API-served models by name, then
the self-served Qwen3-VL-8B. Several cluster bootstraps visit sites in first-seen order, so this
order is part of what makes the published numbers reproducible."""

PROPRIETARY = ("gpt-5.6-sol", "claude-opus-5", "gemini-3.1-pro-preview", "qwen3.8-max-0902")
OPEN_WEIGHT = ("qwen3-vl-235b-a22b-instruct", "qwen3-vl-8b-instruct")

AUDIT_REMOVED = ("A_removed_24km", "B_removed_3-8km")
AUDIT_ROADFREE = "D_roadfree_3km"


# ------------------------------------------------------------------------------ data root
def add_data_root_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--data-root`` option."""

    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help=(
            "checkout of the canyonbench-data repository (default: $CANYONBENCH_DATA, "
            "else ../canyonbench-data next to this repository)"
        ),
    )


def resolve_data_root(value: Path | None) -> Path:
    """Return the data root from the CLI value, the environment, or the default location."""

    if value is not None:
        root = value
    elif os.environ.get(DATA_ROOT_ENV):
        root = Path(os.environ[DATA_ROOT_ENV])
    else:
        root = REPO_ROOT.parent / "canyonbench-data"
    if not (root / "followup").is_dir():
        raise SystemExit(f"{root} is not a canyonbench-data checkout (no followup/ directory)")
    return root


@dataclass(frozen=True)
class Layout:
    """Paths inside a canyonbench-data checkout."""

    root: Path

    @property
    def followup(self) -> Path:
        return self.root / "followup"

    @property
    def manifests(self) -> Path:
        return self.followup / "manifests"

    @property
    def predictions(self) -> Path:
        return self.followup / "predictions"

    @property
    def reference(self) -> Path:
        return self.followup / "reference"

    @property
    def masks(self) -> Path:
        return self.followup / "masks"

    @property
    def analysis(self) -> Path:
        return self.followup / "analysis"

    @property
    def audit(self) -> Path:
        return self.root / "audit"

    def prediction_file(self, experiment: str, model: str) -> Path:
        """``predictions/<experiment>/<provider>_<model>.jsonl``."""

        return self.predictions / experiment / f"{model.replace('/', '_')}.jsonl"


def layout_from_args(args: argparse.Namespace) -> Layout:
    return Layout(resolve_data_root(args.data_root))


# ----------------------------------------------------------------------------- file access
def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1))


def read_jsonl(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_predictions(layout: Layout, experiment: str, models: Sequence[str] = MODELS) -> list[Row]:
    """Rows of ``predictions/<experiment>/`` for the given models, in roster order."""

    rows: list[Row] = []
    for model in models:
        path = layout.prediction_file(experiment, model)
        if path.exists():
            rows += read_jsonl(path)
    return rows


def short_name(model: str) -> str:
    """``provider/name`` -> ``name``."""

    return model.split("/")[1]


def altitude(view_id: str) -> str:
    """``view_a24km_nadir`` -> ``a24km``."""

    return view_id.split("_")[1]


def frozen_removal(rows: Iterable[Row]) -> list[Row]:
    """Removal-set rows on the 16 follow-up road sites under the neutral prompt."""

    return [
        r
        for r in rows
        if r["set"] == "removal" and "region_id" not in r and r["prompt_id"] == NEUTRAL_PROMPT
    ]


def outer_ring_z(layout: Layout) -> dict[str, float | None]:
    """Matched-filter z with the 5-10 px reference ring, keyed ``site|view|condition``.

    Computed by ``analysis/removal_checks.py`` from the rendered removal set.
    """

    z: dict[str, float | None] = read_json(layout.analysis / "removal_checks.json")["outer_z"]
    return z


# ------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (NaN when n = 0)."""

    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(score_pos > score_neg) + 0.5 P(tie); None when either side is empty."""

    if not pos or not neg:
        return None
    p = np.asarray(pos, float)[:, None]
    n = np.asarray(neg, float)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def keep_rule(train: Sequence[float], q: float = 0.10) -> Callable[[float], float]:
    """Threshold that flags the lowest share ``q`` of ``train``, breaking ties at random.

    Returns the expected flag rate of a score: 1 below the threshold, 0 above it, and at the
    threshold the probability that keeps exactly a share ``1 - q`` of ``train`` unflagged.
    """

    x = np.sort(np.asarray(train))
    n = len(x)
    need = q * n
    t = x[min(int(np.ceil(need)) - 1, n - 1)] if need > 0 else -np.inf
    below = (x < t).sum()
    eq = (x == t).sum()
    p = 0.0 if eq == 0 else float(np.clip((need - below) / eq, 0, 1))
    return lambda s: 1.0 if s < t else (p if s == t else 0.0)


# ---------------------------------------------------------------------------- grid cells
def mask_path(mask_dir: Path, site: str, view: str) -> Path:
    """Road mask of a view (degraded views share the clean view's mask)."""

    return mask_dir / site / view.replace("_degraded", "") / "road_mask.png"


def cells_of_mask(mask: np.ndarray, grid: int = GRID) -> set[str]:
    """Grid cells that contain at least one mask pixel."""

    h, w = mask.shape
    return {
        f"{i},{j}"
        for i in range(grid)
        for j in range(grid)
        if mask[i * h // grid : (i + 1) * h // grid, j * w // grid : (j + 1) * w // grid].any()
    }


class RoadCells:
    """Cached map from (site, view) to the grid cells the mapped road touches."""

    def __init__(self, mask_dir: Path) -> None:
        self.mask_dir = mask_dir
        self._cache: dict[tuple[str, str], set[str] | None] = {}

    def get(self, site: str, view: str) -> set[str] | None:
        """Road cells, or None when the view has no mask in ``mask_dir``."""

        key = (site, view)
        if key not in self._cache:
            path = mask_path(self.mask_dir, site, view)
            if path.exists():
                mask = np.asarray(Image.open(path).convert("L")) > 127
                self._cache[key] = cells_of_mask(mask)
            else:
                self._cache[key] = None
        return self._cache[key]

    def __call__(self, site: str, view: str) -> set[str]:
        cells = self.get(site, view)
        if cells is None:
            raise FileNotFoundError(mask_path(self.mask_dir, site, view))
        return cells


def parse_cells(cells: Iterable[Any] | None, one_based: bool = False) -> list[str]:
    """Cited cells as zero-based "row,column" strings inside the grid.

    Unparseable cells are dropped. With ``one_based`` every cell is shifted back by one row and
    one column first, and cells that leave the grid are dropped.
    """

    out = []
    for c in cells or []:
        try:
            i, j = (int(x) for x in str(c).split(","))
        except Exception:
            continue
        if one_based:
            i, j = i - 1, j - 1
        if 0 <= i < GRID and 0 <= j < GRID:
            out.append(f"{i},{j}")
    return out


def apf1(predicted: Iterable[str], truth: set[str]) -> float:
    """Area-penalised F1 of cited cells against the road cells (App. Metric Definitions)."""

    pred = set(predicted)
    if not pred or not truth:
        return 0.0
    tp = len(pred & truth)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(pred), tp / len(truth)
    f1 = 2 * precision * recall / (precision + recall)
    return f1 * max(0, 1 - len(pred) / GRID**2)


# ---------------------------------------------------------------------------- human audit
def load_audit_key(layout: Layout) -> dict[str, dict[str, str]]:
    """``audit/key.csv`` keyed by image ID, in file order (sorted by image ID)."""

    with (layout.audit / "key.csv").open(newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def load_audit_answers(layout: Layout) -> list[dict[str, tuple[str, str]]]:
    """Per auditor (1, 2): image ID -> (Q1, Q2), stripped and lower-cased."""

    answers: list[dict[str, tuple[str, str]]] = [{}, {}]
    with (layout.audit / "responses.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            answers[int(r["auditor"]) - 1][r["image_id"]] = (
                r["q1"].strip().lower(),
                r["q2"].strip().lower(),
            )
    return answers
