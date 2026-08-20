"""Registered gate ablations.

Pipeline stage: gates. ``gate_ablation_report`` re-evaluates the target class of
every site with ``render.evaluate_site`` under the registered gate settings and
four variants, and reports acceptance overall and by stratum.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from canyonbench.io import write_json
from canyonbench.trace.render import evaluate_site
from canyonbench.trace.schemas import DatasetConfig, GateResult, SiteSpec


def gate_ablation_report(
    sites: list[SiteSpec],
    config: DatasetConfig,
) -> dict[str, Any]:
    """Report target-class gate acceptance under the registered setting and four variants.

    The variants are ``single_source`` (the primary mask doubles as the
    secondary, so G2 compares a source with itself), ``relaxed_dates`` (both
    date-gap limits doubled), ``road_3px`` (minimum road apparent width of
    3 px), and ``without_exclusion_detector`` (no G4 detector rasters).

    Returns:
        Per scenario: accepted and total counts, the acceptance rate, the same
        by ``group/target_class/case_type`` stratum, and the gate results.
    """

    scenarios: dict[str, tuple[list[SiteSpec], DatasetConfig]] = {
        "registered_consensus_strict_road2_detector": (sites, config),
        "single_source": (
            [
                site.model_copy(update={"secondary_mask_paths": site.primary_mask_paths.copy()})
                for site in sites
            ],
            config,
        ),
        "relaxed_dates": (
            sites,
            config.model_copy(
                update={
                    "gates": config.gates.model_copy(
                        update={
                            "maximum_date_gap_days": config.gates.maximum_date_gap_days * 2,
                            "field_maximum_date_gap_days": (
                                config.gates.field_maximum_date_gap_days * 2
                            ),
                        }
                    )
                }
            ),
        ),
        "road_3px": (
            sites,
            config.model_copy(
                update={
                    "gates": config.gates.model_copy(update={"road_minimum_apparent_width_px": 3.0})
                }
            ),
        ),
        "without_exclusion_detector": (
            [site.model_copy(update={"detector_score_paths": {}}) for site in sites],
            config,
        ),
    }
    output: dict[str, Any] = {}
    for scenario, (scenario_sites, scenario_config) in scenarios.items():
        target_results: list[GateResult] = []
        by_stratum: dict[str, list[bool]] = defaultdict(list)
        for site in scenario_sites:
            result = next(
                row
                for row in evaluate_site(site, scenario_config)
                if row.feature == site.target_class
            )
            target_results.append(result)
            by_stratum[f"{site.group}/{site.target_class}/{site.case_type}"].append(result.accepted)
        output[scenario] = {
            "accepted": sum(row.accepted for row in target_results),
            "total": len(target_results),
            "acceptance_rate": (
                sum(row.accepted for row in target_results) / len(target_results)
                if target_results
                else 0
            ),
            "by_stratum": {
                name: {
                    "accepted": sum(values),
                    "total": len(values),
                    "acceptance_rate": sum(values) / len(values),
                }
                for name, values in sorted(by_stratum.items())
            },
            "results": [row.model_dump(mode="json") for row in target_results],
        }
    return output


def write_gate_ablation_report(
    sites: list[SiteSpec],
    config: DatasetConfig,
    output: Path,
) -> None:
    """Write ``gate_ablation_report`` for the sites to ``output`` as JSON."""

    write_json(output, gate_ablation_report(sites, config))
