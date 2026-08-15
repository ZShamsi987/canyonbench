"""Cohort quota checks, split assignment, and cross-split leakage audits.

Pipeline stage: gates. ``selection`` uses ``validate_quota`` and
``independence_issues`` to check the frozen cohort, and ``render`` repeats
those checks, plus ``leakage_issues``, before it generates any view, calling
``assign_splits`` only when sites have no split yet. The site is the unit of
independence: every view and intervention derived from a site stays in its
split.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import cast

import numpy as np

from canyonbench.exceptions import DataValidationError
from canyonbench.trace.schemas import DatasetConfig, SiteSpec, SplitName


def distance_m(first: SiteSpec, second: SiteSpec) -> float:
    """Return the great-circle distance in metres between two site centres.

    Used as a conservative proxy for the separation of the sites' footprints.
    """

    radius = 6_371_008.8
    first_latitude, second_latitude = np.radians([first.latitude, second.latitude])
    delta_latitude = second_latitude - first_latitude
    delta_longitude = np.radians(second.longitude - first.longitude)
    value = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(first_latitude) * np.cos(second_latitude) * np.sin(delta_longitude / 2) ** 2
    )
    return float(2 * radius * np.arcsin(np.sqrt(value)))


def assign_splits(sites: list[SiteSpec], *, seed: int = 2026) -> list[SiteSpec]:
    """Assign 20/20/60 development/validation/test splits within each stratum.

    Sites are stratified by group, target class, and case type and shuffled with
    ``seed``; split sizes are rounded per stratum. Unlike
    ``selection.select_sites``, this ignores shared sources and footprints, so
    callers must audit the result with ``independence_issues``.

    Returns:
        Copies of the sites with ``split`` set, sorted by site ID.
    """

    groups: dict[tuple[str, str, str], list[SiteSpec]] = defaultdict(list)
    for site in sites:
        groups[(site.group, site.target_class, site.case_type)].append(site)
    generator = np.random.default_rng(seed)
    output: list[SiteSpec] = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda site: site.site_id)
        order = generator.permutation(len(rows))
        development = round(len(rows) * 0.2)
        validation = round(len(rows) * 0.2)
        assignments = cast(
            list[SplitName],
            ["development"] * development
            + ["validation"] * validation
            + ["test"] * (len(rows) - development - validation),
        )
        for position, index in enumerate(order):
            output.append(rows[int(index)].model_copy(update={"split": assignments[position]}))
    return sorted(output, key=lambda site: site.site_id)


def validate_quota(sites: list[SiteSpec], config: DatasetConfig) -> None:
    """Check the exact site count per group and class and its positive/negative split.

    Extinction cases count as positives.

    Raises:
        DataValidationError: If the total, a group/class count, or a
            positive/negative composition differs from ``config``.
    """

    if len(sites) != config.site_count:
        raise DataValidationError(f"Expected {config.site_count} sites; found {len(sites)}")
    quota = {row.group: row.per_class for row in config.quotas}
    counts = Counter((site.group, site.target_class) for site in sites)
    for group, per_class in quota.items():
        for feature in ("water", "road", "field"):
            if counts[(group, feature)] != per_class:
                raise DataValidationError(
                    f"Expected {per_class} {group}/{feature} sites; "
                    f"found {counts[(group, feature)]}"
                )
    rows = {row.group: row for row in config.quotas}
    for key in counts:
        relevant = [site for site in sites if (site.group, site.target_class) == key]
        positives = sum(site.case_type in {"positive", "extinction"} for site in relevant)
        negatives = sum(site.case_type == "negative" for site in relevant)
        row = rows[key[0]]
        expected_positive = row.positives(key[1])
        expected_negative = row.negatives(key[1])
        if (positives, negatives) != (expected_positive, expected_negative):
            raise DataValidationError(
                f"{key[0]}/{key[1]} composition is {positives} positive vs {negatives} "
                f"negative; expected {expected_positive} vs {expected_negative}"
            )


def leakage_issues(sites: list[SiteSpec]) -> list[str]:
    """Return identifiers that appear in more than one split.

    Checks source tile IDs, feature IDs, and site coordinates rounded to five
    decimal places. Sites without a split are ignored.

    Returns:
        Sorted, human-readable issues; empty when nothing leaks.
    """

    issues: list[str] = []
    for field in ("source_tile_ids", "feature_ids"):
        owners: dict[str, set[str]] = defaultdict(set)
        site_owners: dict[str, set[str]] = defaultdict(set)
        for site in sites:
            if site.split is None:
                continue
            for identifier in getattr(site, field):
                owners[identifier].add(site.split)
                site_owners[identifier].add(site.site_id)
        for identifier, splits in owners.items():
            if len(splits) > 1:
                issues.append(
                    f"{field}:{identifier} crosses {sorted(splits)} at "
                    f"{sorted(site_owners[identifier])}"
                )
    coordinates: dict[tuple[float, float], set[str]] = defaultdict(set)
    for site in sites:
        if site.split:
            coordinates[(round(site.latitude, 5), round(site.longitude, 5))].add(site.split)
    for coordinate, splits in coordinates.items():
        if len(splits) > 1:
            issues.append(f"coordinate:{coordinate} crosses {sorted(splits)}")
    return sorted(issues)


def independence_issues(sites: list[SiteSpec], *, minimum_site_separation_m: float) -> list[str]:
    """Return violations of site independence across different splits.

    Two sites in different splits violate independence if they share a source
    tile or feature ID, or if their centres are closer than
    ``minimum_site_separation_m``.

    Returns:
        Sorted, human-readable issues; empty when the cohort is independent.
    """

    issues: list[str] = []
    owners: dict[tuple[str, str], list[SiteSpec]] = defaultdict(list)
    for site in sites:
        for identifier in site.source_tile_ids:
            owners[("source_tile", identifier)].append(site)
        for identifier in site.feature_ids:
            owners[("feature", identifier)].append(site)
    for (kind, identifier), relevant in owners.items():
        splits = {site.split for site in relevant if site.split is not None}
        if len(splits) > 1:
            issues.append(
                f"{kind}:{identifier} crosses {sorted(splits)} at "
                f"{sorted(site.site_id for site in relevant)}"
            )
    ordered = sorted(sites, key=lambda site: site.site_id)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if first.split is None or second.split is None or first.split == second.split:
                continue
            separation = distance_m(first, second)
            if separation < minimum_site_separation_m:
                issues.append(
                    f"footprints:{first.site_id}({first.split})/"
                    f"{second.site_id}({second.split}) centres are "
                    f"{separation:.1f} m apart (< {minimum_site_separation_m:.1f} m)"
                )
    return sorted(issues)
