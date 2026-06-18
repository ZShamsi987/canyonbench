"""Rename per-clip extraction output to one file per flight second.

``extract`` writes ``clip_CCCC_NNNNNNNNNN.jpg`` (clip index, frame number).
This module maps each to its flight second and gives it the canonical name
``img_SSSSSS.jpg`` used by every later stage.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Literal

import pandas as pd

from canyonbench.exceptions import DataValidationError
from canyonbench.pipeline.sync import SyncAnchor, clip_flight_start

EXTRACTED_PATTERN = re.compile(r"^clip_(\d{4})_(\d+)\.jpg$")


def plan_frame_names(
    extracted_dir: str | Path, clips: pd.DataFrame, anchor: SyncAnchor
) -> pd.DataFrame:
    """Plan the flight-second name for every extracted frame.

    Frames before flight second 0 are skipped. Where clips overlap and two
    frames map to the same second, the frame from the later clip is kept.

    Returns:
        One row per output frame with its source path, new name, flight
        second, clip index, and frame number within the clip, sorted by
        second.

    Raises:
        DataValidationError: If a frame refers to a clip index not in ``clips``.
    """
    root = Path(extracted_dir)
    rows: list[dict[str, object]] = []
    by_index = {int(row["clip_index"]): row for _, row in clips.iterrows()}
    for path in sorted(root.glob("clip_*.jpg")):
        match = EXTRACTED_PATTERN.match(path.name)
        if match is None:
            continue
        clip_index, output_index = (int(value) for value in match.groups())
        if clip_index not in by_index:
            raise DataValidationError(f"Extracted frame refers to unknown clip index: {path.name}")
        # ffmpeg image sequences begin at 1; the first sampled second is offset 0.
        flight_second = round(clip_flight_start(by_index[clip_index], anchor) + output_index - 1)
        if flight_second < 0:
            continue
        rows.append(
            {
                "source": str(path),
                "image": f"img_{flight_second:06d}.jpg",
                "elapsed_s": flight_second,
                "clip_index": clip_index,
                "clip_frame_index": output_index,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    duplicated = frame[frame.duplicated("elapsed_s", keep=False)]
    if not duplicated.empty:
        # Clips can overlap; keeping the later clip makes the choice deterministic.
        frame = frame.sort_values(["elapsed_s", "clip_index"]).drop_duplicates(
            "elapsed_s", keep="last"
        )
    return frame.sort_values("elapsed_s").reset_index(drop=True)


def materialize_frame_names(
    plan: pd.DataFrame,
    destination: str | Path,
    *,
    mode: Literal["copy", "hardlink", "move"] = "copy",
) -> None:
    """Create the planned files in ``destination`` by copy, hard link, or move.

    Raises:
        DataValidationError: If ``mode`` is unknown or a target file already
            exists; existing frames are never overwritten.
    """
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    if mode not in {"copy", "hardlink", "move"}:
        raise DataValidationError(f"Unsupported frame materialization mode: {mode}")
    for row in plan.to_dict(orient="records"):
        source = Path(str(row["source"]))
        target = output / str(row["image"])
        if target.exists():
            raise DataValidationError(f"Refusing to overwrite existing frame: {target}")
        if mode == "hardlink":
            os.link(source, target)
        elif mode == "move":
            shutil.move(source, target)
        else:
            shutil.copy2(source, target)
