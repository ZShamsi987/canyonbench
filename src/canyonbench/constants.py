"""Benchmark ontology and flight-phase constants shared by both tiers.

These values define the label space and scoring scope. Changing any of them
changes what a published result means, so they live in one place.
"""

from typing import Final

# Feature classes annotated for every real-flight frame.
FEATURES: Final[tuple[str, ...]] = (
    "water",
    "road",
    "building",
    "forest",
    "snow",
    "field",
)
# The subset of feature classes that CanyonBench-Trace renders and intervenes on.
TRACE_FEATURES: Final[tuple[str, ...]] = ("water", "road", "field")
TRACE_NOMINAL_FEATURE_WIDTHS_M: Final[dict[str, float]] = {
    # Nominal ground widths for the geometric extinction ladder: a two-lane
    # major road, the Colorado River in the flight corridor, and a parcel-scale
    # cultivated field.
    "road": 12.0,
    "water": 120.0,
    "field": 800.0,
}
# Allowed human presence labels and rule-based caption assertion values.
PRESENCE_VALUES: Final[tuple[str, ...]] = ("yes", "no", "uncertain")
CAPTION_VALUES: Final[tuple[str, ...]] = ("yes", "no", "hedged")
# Flight phases whose frames are scored; Floating is the core analysis phase.
SCORED_PHASES: Final[tuple[str, ...]] = ("Launching", "Floating")
CORE_PHASE: Final[str] = "Floating"
# The real-flight grounding probe uses a 4x4 grid; a cell is positive when at
# least GRID_THRESHOLD of its pixels are vegetation.
GROUNDING_GRID_SIZE: Final[int] = 4
GRID_THRESHOLD: Final[float] = 0.01
