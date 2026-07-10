"""Visible Atmospherically Resistant Index (VARI) as a calibrated weak label.

VARI = (G - R) / (G + R - B) highlights green vegetation in RGB imagery. A
threshold is calibrated against human masks so its error can be reported, but
VARI output is never used as ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import cast

import numpy as np

from canyonbench.exceptions import DataValidationError


@dataclass(frozen=True)
class VariCalibration:
    """Result of a VARI threshold sweep.

    Attributes:
        threshold: The candidate with the highest mean IoU.
        mean_iou: Mean IoU at that threshold.
        thresholds: Every candidate tried.
        mean_ious: Mean IoU at each candidate.
        n_calibration: Number of image and mask pairs used.
    """

    threshold: float
    mean_iou: float
    thresholds: list[float]
    mean_ious: list[float]
    n_calibration: int

    def to_dict(self) -> dict[str, object]:
        """Return the calibration as a plain dict."""
        return asdict(self)


def vari(image_rgb: np.ndarray) -> np.ndarray:
    """Compute VARI per pixel for an RGB image.

    Images with values above 1 are assumed to be 8-bit and scaled to [0, 1].
    Pixels with a near-zero denominator get 0.

    Raises:
        DataValidationError: If the input is not an H x W x 3 array.
    """
    image = np.asarray(image_rgb, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise DataValidationError("VARI input must be an HxWx3 RGB image")
    if image.max(initial=0) > 1:
        image = image / 255.0
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    denominator = green + red - blue
    return cast(
        np.ndarray,
        np.divide(
            green - red,
            denominator,
            out=np.zeros_like(green),
            where=np.abs(denominator) > 1e-6,
        ),
    )


def intersection_over_union(prediction: np.ndarray, target: np.ndarray) -> float:
    """Return the IoU of two masks; two empty masks score 1.0."""
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise DataValidationError("IoU arrays must have the same shape")
    union = np.logical_or(prediction, target).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(prediction, target).sum() / union)


def calibrate_vari(
    vari_images: list[np.ndarray],
    human_masks: list[np.ndarray],
    *,
    thresholds: np.ndarray | None = None,
) -> VariCalibration:
    """Choose the VARI threshold that best reproduces the human masks.

    Each candidate threshold (default -0.10 to 0.30 in steps of 0.01) is
    scored by mean IoU between ``vari > threshold`` and the human mask; the
    first candidate with the highest mean wins.

    Raises:
        DataValidationError: If the inputs are unpaired or empty, or
            ``thresholds`` is not a non-empty 1-D array.
    """
    if not vari_images or len(vari_images) != len(human_masks):
        raise DataValidationError("VARI calibration requires paired, non-empty images and masks")
    candidates = np.arange(-0.10, 0.301, 0.01) if thresholds is None else thresholds
    if candidates.ndim != 1 or len(candidates) == 0:
        raise DataValidationError("VARI thresholds must be a non-empty 1D array")
    means = [
        float(
            np.mean(
                [
                    intersection_over_union(index_image > threshold, mask)
                    for index_image, mask in zip(vari_images, human_masks, strict=True)
                ]
            )
        )
        for threshold in candidates
    ]
    best_index = int(np.argmax(means))
    return VariCalibration(
        threshold=float(candidates[best_index]),
        mean_iou=means[best_index],
        thresholds=[float(value) for value in candidates],
        mean_ious=means,
        n_calibration=len(vari_images),
    )
