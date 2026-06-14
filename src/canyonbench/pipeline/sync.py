"""Synchronize the video clock to the flight clock with one anchor event.

The camera's own clock is unreliable, so one event visible in the video and
logged in telemetry (such as launch) fixes a single offset between the
continuous video clock built by ``clips`` and flight elapsed time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from canyonbench.exceptions import DataValidationError
from canyonbench.io import read_json, write_json


@dataclass(frozen=True)
class SyncAnchor:
    """The anchor event and the offset it implies.

    Attributes:
        clip: Clip in which the event is visible.
        anchor_offset_s: Time of the event within that clip.
        flight_elapsed_s: Flight-log second at which the event occurred.
        event: Short description of the event.
        video_elapsed_s: Time of the event on the continuous video clock.
        flight_offset_s: Flight time minus video time; add it to a video time
            to get flight time.
    """

    clip: str
    anchor_offset_s: float
    flight_elapsed_s: int
    event: str
    video_elapsed_s: float
    flight_offset_s: float

    def to_dict(self) -> dict[str, Any]:
        """Return the anchor as a plain dict."""
        return asdict(self)


def compute_anchor(
    clips: pd.DataFrame,
    clip: str,
    anchor_offset_s: float,
    flight_elapsed_s: int,
    event: str,
) -> SyncAnchor:
    """Compute the video-to-flight offset from one observed event.

    Args:
        clips: Clip inventory from ``inventory_clips``.
        clip: Name of the clip that shows the event.
        anchor_offset_s: Time of the event within that clip.
        flight_elapsed_s: Flight-log second of the event.
        event: Short description, recorded with the anchor.

    Raises:
        DataValidationError: If the clip is not listed exactly once or the
            offset lies outside the clip.
    """
    matches = clips.loc[clips["clip"] == clip]
    if len(matches) != 1:
        raise DataValidationError(f"Anchor clip must match exactly once: {clip}")
    row = matches.iloc[0]
    if not 0 <= anchor_offset_s <= float(row["duration_s"]):
        raise DataValidationError("Anchor offset lies outside the selected clip")
    video_elapsed_s = float(row["video_start_s"]) + anchor_offset_s
    return SyncAnchor(
        clip=clip,
        anchor_offset_s=anchor_offset_s,
        flight_elapsed_s=flight_elapsed_s,
        event=event,
        video_elapsed_s=video_elapsed_s,
        flight_offset_s=flight_elapsed_s - video_elapsed_s,
    )


def save_anchor(path: str | Path, anchor: SyncAnchor) -> None:
    """Write an anchor to JSON."""
    write_json(path, anchor.to_dict())


def load_anchor(path: str | Path) -> SyncAnchor:
    """Read an anchor written by ``save_anchor``.

    Raises:
        DataValidationError: If the file is unreadable or has the wrong fields.
    """
    value = read_json(path)
    try:
        return SyncAnchor(**value)
    except TypeError as exc:
        raise DataValidationError(f"Invalid synchronization file {path}: {exc}") from exc


def clip_flight_start(clip_row: pd.Series, anchor: SyncAnchor) -> float:
    """Return the flight time, in seconds, at which a clip starts."""
    return float(clip_row["video_start_s"]) + anchor.flight_offset_s
