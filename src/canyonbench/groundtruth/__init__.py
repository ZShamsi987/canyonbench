"""Human ground truth for the real-flight release.

Loads and validates human annotations, measures inter-annotator agreement,
derives vegetation cover and grounding grids from masks, assembles the
release table, and evaluates automatic weak labels (such as VARI) against the
human masks without ever substituting them for human labels.
"""
