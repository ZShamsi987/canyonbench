"""Flatten nested benchmark metrics into tidy tables for analysis and papers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def flatten_metrics(metrics: dict[str, Any]) -> pd.DataFrame:
    """Turn ``score_benchmark`` output into one row per model, probe, variant, and metric.

    Only scalar metrics are kept; nested values such as confidence-interval
    dicts and per-feature breakdowns are skipped.
    """
    rows: list[dict[str, Any]] = []
    for model, sections in metrics.get("models", {}).items():
        for probe_variant, values in sections.items():
            probe, _, variant = probe_variant.partition(":")
            for metric, value in values.items():
                if isinstance(value, (str, int, float)) or value is None:
                    rows.append(
                        {
                            "model": model,
                            "probe": probe,
                            "variant": variant,
                            "metric": metric,
                            "value": value,
                        }
                    )
    return pd.DataFrame(rows)
