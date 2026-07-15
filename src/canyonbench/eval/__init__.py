"""Model inference and scoring shared by both benchmark tiers.

``adapters`` and ``budget`` are used by every run, including CanyonBench-Trace.
``probes``, ``runner``, and ``metrics`` run and score the real-flight probes;
``bootstrap``, ``calibration``, ``judge``, and ``statistics`` hold the
supporting statistics and secondary analyses.
"""
