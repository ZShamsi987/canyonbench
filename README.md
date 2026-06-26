# CanyonBench

Tools for turning high-altitude balloon video into a georeferenced, quality-controlled
frame dataset for testing vision-language models on aerial imagery.

The frames come from the downward camera of our NASA TechRise payload, flown on a
high-altitude balloon over the Glen and Marble Canyon corridor in Arizona to about 24 km.
This package recovers the operational flight segment from the payload log, orders the
camera clips, aligns video time to the flight clock, extracts one frame per second, joins
every frame to telemetry with objective quality measures, and draws geographically
separated splits.

## Install

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --extra dev
uv run pytest
```

## Command line

```bash
uv run canyonbench --help
uv run canyonbench flight-log WORLD10.txt flight.csv
```

Status: early development.
