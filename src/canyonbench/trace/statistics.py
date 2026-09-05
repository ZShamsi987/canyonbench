"""Site-aware uncertainty, paired tests, multiplicity correction, and mixed effects.

Pipeline stage: metrics/statistics. ``metrics.score_trace`` uses these routines
to attach confidence intervals, paired within-site comparisons,
Benjamini-Hochberg adjusted p-values, and the preregistered mixed-effects fit to
the scored predictions. The site, not the view, is the unit of independence
throughout.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore[import-untyped]


def hierarchical_bootstrap(
    frame: pd.DataFrame,
    metric: Callable[[pd.DataFrame], float],
    *,
    iterations: int = 2000,
    seed: int = 2026,
) -> dict[str, float | int]:
    """Return a percentile 95% interval from a two-level group-then-site bootstrap.

    Each replicate resamples geographic groups with replacement, then sites with
    replacement within each drawn group, and keeps every view of a drawn site.
    Views are never resampled on their own. Each drawn site copy gets a distinct
    ``_bootstrap_site`` label so that ``metric`` can treat duplicates as separate
    units. Replicates where ``metric`` is not finite are dropped.

    Args:
        frame: Rows to score; must contain ``site_id`` and ``group``.
        metric: Statistic computed on the full frame and on each replicate.

    Returns:
        ``estimate``, ``ci_low``, ``ci_high``, the number of finite
        ``bootstrap_iterations``, ``independent_sites``, and
        ``geographic_groups``. The interval is NaN when no replicate is finite.

    Raises:
        ValueError: If ``site_id`` or ``group`` is missing or no group is present.
    """

    required = {"site_id", "group"}
    if not required.issubset(frame):
        raise ValueError(f"hierarchical bootstrap requires {sorted(required)}")
    generator = np.random.default_rng(seed)
    groups = sorted(frame["group"].dropna().unique())
    if not groups:
        raise ValueError("no geographic groups to bootstrap")
    estimates: list[float] = []
    for _ in range(iterations):
        sampled_groups = generator.choice(groups, size=len(groups), replace=True)
        pieces: list[pd.DataFrame] = []
        for group_index, group in enumerate(sampled_groups):
            subset = frame.loc[frame["group"] == group]
            sites = sorted(subset["site_id"].unique())
            sampled_sites = generator.choice(sites, size=len(sites), replace=True)
            for site_index, site in enumerate(sampled_sites):
                piece = subset.loc[subset["site_id"] == site].copy()
                piece["_bootstrap_site"] = f"{group_index}:{site_index}:{site}"
                pieces.append(piece)
        value = metric(pd.concat(pieces, ignore_index=True))
        if np.isfinite(value):
            estimates.append(float(value))
    point = float(metric(frame))
    if not estimates:
        return {
            "estimate": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "bootstrap_iterations": 0,
            "independent_sites": int(frame["site_id"].nunique()),
            "geographic_groups": len(groups),
        }
    return {
        "estimate": point,
        "ci_low": float(np.quantile(estimates, 0.025)),
        "ci_high": float(np.quantile(estimates, 0.975)),
        "bootstrap_iterations": len(estimates),
        "independent_sites": int(frame["site_id"].nunique()),
        "geographic_groups": len(groups),
    }


def paired_site_comparison(
    frame: pd.DataFrame,
    *,
    value: str,
    condition: str,
    first: str,
    second: str,
) -> dict[str, float | int]:
    """Compare two conditions with a paired t-test on per-site means.

    ``value`` is averaged within each (site, condition) pair, and only sites
    observed under both ``first`` and ``second`` are kept.

    Returns:
        ``n_sites``, ``mean_difference`` (first minus second),
        ``standard_error``, and ``p_value``. With fewer than two paired sites,
        only ``n_sites`` and NaN ``mean_difference`` and ``p_value`` are returned.
    """

    pivot = (
        frame.groupby(["site_id", condition], observed=True)[value]
        .mean()
        .unstack(condition)
        .dropna(subset=[first, second])
    )
    if len(pivot) < 2:
        return {"n_sites": len(pivot), "mean_difference": float("nan"), "p_value": float("nan")}
    differences = pivot[first] - pivot[second]
    result = stats.ttest_rel(pivot[first], pivot[second])
    return {
        "n_sites": len(pivot),
        "mean_difference": float(differences.mean()),
        "standard_error": float(stats.sem(differences)),
        "p_value": float(result.pvalue),
    }


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    """Return Benjamini-Hochberg adjusted p-values, keyed like the input.

    Non-finite p-values are left out of the family and come back as NaN.
    """

    finite = [(name, value) for name, value in p_values.items() if np.isfinite(value)]
    ordered = sorted(finite, key=lambda item: item[1])
    count = len(ordered)
    adjusted: dict[str, float] = {name: float("nan") for name in p_values}
    running = 1.0
    for rank, (name, value) in reversed(list(enumerate(ordered, start=1))):
        running = min(running, value * count / rank)
        adjusted[name] = float(min(1, running))
    return adjusted


def fit_mixed_effects(frame: pd.DataFrame, *, outcome: str) -> dict[str, Any]:
    """Fit the preregistered mixed logistic model with site, group, and class effects.

    Fixed effects are the registered covariates present in ``frame`` with more
    than one distinct value; object and categorical columns enter as categorical
    terms. Site, geographic group, and feature class are variance components. The
    model is ``statsmodels`` ``BinomialBayesMixedGLM`` fitted by variational Bayes.

    Args:
        frame: One row per scored prediction.
        outcome: Name of the binary outcome column.

    Returns:
        The formula, fixed-effect names, and posterior means and standard
        deviations of the fixed effects and variance components.

    Raises:
        ValueError: If no registered fixed-effect column varies.
    """

    import statsmodels.api as sm  # type: ignore[import-untyped]

    fixed = [
        column
        for column in (
            "log_gsd",
            "apparent_width_px",
            "feature_area_fraction",
            "oblique",
            "quality_condition",
            "prompt_type",
            "intervention_type",
            "model_class",
        )
        if column in frame and frame[column].nunique(dropna=True) > 1
    ]
    if not fixed:
        raise ValueError("no registered fixed-effect columns are present")
    terms = [
        f"C({column})"
        if frame[column].dtype == object or str(frame[column].dtype).startswith("category")
        else column
        for column in fixed
    ]
    formula = f"{outcome} ~ " + " + ".join(terms)
    # BinomialBayesMixedGLM supports crossed variance components through formulas.
    variance = {
        "site": "0 + C(site_id)",
        "group": "0 + C(group)",
        "feature": "0 + C(target_class)",
    }
    model = sm.BinomialBayesMixedGLM.from_formula(formula, variance, frame)
    result = model.fit_vb()
    return {
        "formula": formula,
        "fixed_effect_names": model.exog_names,
        "fixed_effect_mean": result.fe_mean.tolist(),
        "fixed_effect_sd": result.fe_sd.tolist(),
        "variance_component_mean": result.vcp_mean.tolist(),
        "variance_component_sd": result.vcp_sd.tolist(),
        "n_observations": len(frame),
    }
