# CanyonBench-Trace

A procedural benchmark for testing whether vision-language models answer from visual
evidence in high-altitude aerial imagery. A virtual camera renders the same site at 3, 8,
16 and 24 km above ground, in nadir and oblique geometry, and pushes the image and its
independent map layers through one transform. Every target location is therefore exact,
and a feature's apparent width follows from camera geometry, so the evidence for "is there
a road here?" can be thinned, removed exactly, or replaced without hand annotation.

The earlier real-flight tooling (frame extraction, registration, annotation) stays in the
package. Frames from our balloon flight now calibrate the benchmark's photometric
degradations instead of serving as labels.

## Status

Source acquisition, the gates, and the camera geometry are in place. Rendering, the
interventions and the query protocol are in progress.

## Install

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --extra trace --extra dev
uv run pytest
uv run canyonbench --help
```
