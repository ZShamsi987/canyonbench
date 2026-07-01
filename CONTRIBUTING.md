# Contributing

Thank you for your interest in CanyonBench-Trace. Bug reports, fixes, and new
site groups or feature classes are welcome.

## Development setup

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone "$REPO_URL" canyonbench && cd canyonbench   # REPO_URL: this repository's clone URL
uv sync --frozen --extra trace --extra dev
uv run canyonbench doctor
```

`uv.lock` pins the exact environment. Regenerate it with `uv lock` only when you
intentionally change a dependency in `pyproject.toml`, and commit both files
together.

## Checks

Run the same checks as CI before opening a pull request:

```bash
scripts/check.sh
```

It verifies the lockfile, then runs `ruff check`, `ruff format --check`,
`mypy src` (strict), and the test suite with coverage (at least 80%).

## Style

- Python: formatted and linted with ruff (line length 100), fully typed, and
  checked with strict mypy. Public functions have docstrings that say what they
  do, not how.
- Shell: `bash -n` must pass; prefer `set -euo pipefail`, quote every
  expansion, and keep defaults overridable through environment variables.
- Documentation: plain, precise English. Every command, file name, and config
  key in `docs/` must match the code.

## Tests

The suite is offline and free. It needs no network, no API keys, no private
imagery, and no GPU: it builds synthetic GeoTIFFs, renders the full altitude and
geometry lattice for a smoke site, generates interventions, runs a fixture
model, and scores it. New tests must keep it that way; mock any network call.

## Changes to the benchmark

Open an issue before changing a public schema, a gate, the camera transform, an
intervention operator, or a metric. These define what the benchmark measures,
and a change can invalidate existing results. Such changes need tests,
documentation, and a `CHANGELOG.md` entry. Anything that alters generated
views also needs a note on whether the dataset must be regenerated.

## What must not be committed

Raw imagery, flight telemetry and video, credentials or API keys, model
outputs, held-out test coordinates and seeds, and anything that identifies an
auditor. Local data belongs under the ignored data root (see
[docs/reproducing.md](docs/reproducing.md)).

Commit under your own Git identity.
