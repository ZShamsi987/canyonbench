"""CanyonBench: evidence-controlled aerial benchmarks for vision-language models.

The package has two tiers. The real-flight tier (``pipeline``, ``registration``,
``groundtruth``, ``eval``, ``reporting``) turns a high-altitude balloon flight
into a validated, annotated frame release and scores structured model probes on
it. CanyonBench-Trace (``trace``) renders aerial views of real sites through a
virtual camera so that the evidence for a feature can be thinned, removed, or
replaced exactly, and tests whether model answers follow that evidence. The
``canyonbench`` command-line interface in ``cli`` drives both.
"""

from canyonbench.version import __version__

__all__ = ["__version__"]
