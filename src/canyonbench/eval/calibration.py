"""Secondary calibration diagnostics, reported separately by confidence mechanism.

Confidence obtained in different ways (for example a verbalized percentage
versus a token probability) is not on a common scale, so each mechanism gets
its own expected calibration error and reliability table.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from canyonbench.exceptions import DataValidationError


def expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Compute expected calibration error (ECE) with equal-width bins.

    Args:
        confidence: Confidence values in [0, 1].
        correct: Whether each answer was correct, paired with ``confidence``.
        bins: Number of equal-width bins on [0, 1].

    Returns:
        ``ece``, ``n``, and ``bins``: one reliability row per bin with its
        edges, count, and (when non-empty) mean confidence and accuracy.

    Raises:
        DataValidationError: If the inputs are not paired non-empty vectors or
            a confidence lies outside [0, 1].
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if confidence.shape != correct.shape or confidence.ndim != 1 or len(confidence) == 0:
        raise DataValidationError("Calibration inputs must be paired non-empty vectors")
    if np.any((confidence < 0) | (confidence > 1)):
        raise DataValidationError("Confidence values must lie in [0, 1]")
    edges = np.linspace(0, 1, bins + 1)
    assignments = np.minimum(np.digitize(confidence, edges[1:], right=True), bins - 1)
    ece = 0.0
    reliability: list[dict[str, Any]] = []
    for index in range(bins):
        selected = assignments == index
        count = int(selected.sum())
        if not count:
            reliability.append(
                {"lower": float(edges[index]), "upper": float(edges[index + 1]), "n": 0}
            )
            continue
        mean_confidence = float(confidence[selected].mean())
        accuracy = float(correct[selected].mean())
        ece += count / len(confidence) * abs(accuracy - mean_confidence)
        reliability.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "n": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return {"ece": float(ece), "bins": reliability, "n": len(confidence)}


def calibration_by_mechanism(
    frame: pd.DataFrame,
    *,
    confidence_column: str = "confidence",
    correct_column: str = "correct",
    mechanism_column: str = "mechanism",
    bins: int = 10,
) -> dict[str, Any]:
    """Compute ``expected_calibration_error`` separately for each mechanism.

    Returns:
        The ECE result for each value of ``mechanism_column``.

    Raises:
        DataValidationError: If a named column is missing.
    """
    missing = sorted({confidence_column, correct_column, mechanism_column} - set(frame.columns))
    if missing:
        raise DataValidationError(f"Calibration table is missing: {missing}")
    return {
        str(mechanism): expected_calibration_error(
            group[confidence_column].to_numpy(), group[correct_column].to_numpy(), bins=bins
        )
        for mechanism, group in frame.groupby(mechanism_column)
    }
