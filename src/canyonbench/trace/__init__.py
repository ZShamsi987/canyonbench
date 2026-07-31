"""CanyonBench-Trace procedural generation and causal-evidence protocol.

Aerial views of real US sites are rendered through a virtual camera at 3, 8,
16, and 24 km above ground, so the evidence for a water, road, or field
question can be thinned, removed exactly, or replaced, and model answers can
be tested against it. Modules by pipeline stage:

- sources: ``acquisition``, ``sources``
- gates: ``gates``, ``selection``, ``splits``, ``ablations``
- rendering: ``render``, ``geometry``, ``derived``, ``degradation``, ``fidelity``
- interventions: ``interventions``
- protocol/queries: ``protocol``, ``planning``, ``pilot``, ``runner``, ``cave``,
  ``cave_pipeline``, ``positive_control``, ``merge``
- metrics/statistics: ``metrics``, ``statistics``, ``equivariance``,
  ``instruments``, ``baselines``, ``reporting``
- release: ``release``
- cross-cutting: ``schemas``, ``config``, ``validation``, ``audit``
"""

from canyonbench.trace.schemas import SPEC_VERSION

__all__ = ["SPEC_VERSION"]
