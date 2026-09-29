# Releasing

A release has two parts: the code and small manifests in this repository, and
the generated dataset, which is too large for Git and is published through a
dataset host with an archival DOI. This page is the checklist for both.

## Before the dataset freeze

1. `trace validate` passes on exactly 120 sites with the registered group,
   class, and case composition.
2. Every source's redistribution status and attribution are confirmed
   ([data-sources.md](data-sources.md#licences-and-attribution)).
3. Source manifests (dates, versions, URLs, licences, tile IDs, feature IDs,
   and SHA-256 values) are frozen, as are `configs/trace.yaml` and
   `configs/preregistration.yaml`.
4. The 960 clean and 240 singly degraded views are generated, and G1-G4, pixel
   alignment, hashes, quotas, and split leakage are validated.
5. The O1-O4 target and distractor sequences are generated, with every
   matching standardized mean difference reported and every unmatched view
   recorded.
6. V1 and V2 are complete, and the two-auditor audit is scored
   ([audit-protocol.md](audit-protocol.md)).
7. If generator behaviour changes after the freeze, regenerate the dataset and
   restart every model run. Never patch individual artifacts.

## Before the results freeze

1. The roster is frozen with provider prices: between six and nine models (the
   registered target is nine), with every required role present
   ([evaluation.md](evaluation.md#running-models)).
2. Tier A is complete for every model before any Tier B or C result is used.
3. Request and cost manifests and format-failure accounting are checked.
4. The registered ablations are run: source consensus, date gate, road width,
   detector, operators, distractor type, grid, cell budget, CAVE components,
   geographic groups, and clean against degraded.
5. CAVE is tuned on the development split only.
6. Site and group intervals and the Benjamini-Hochberg-adjusted primary
   comparisons are computed.
7. Held-out test results are recorded once. The test split is never used to
   tune prompts, thresholds, operators, or exclusions.

## Build the package

```bash
scripts/release.sh "$CANYONBENCH_DATASET_DIR" "$CANYONBENCH_DATA/releases/v4"
canyonbench trace release-validate \
  "$CANYONBENCH_DATA/releases/v4/public" "$CANYONBENCH_DATA/releases/v4/escrow"
scripts/check.sh
```

`scripts/release.sh` runs `trace validate`, then `trace release`, then builds
the Python sdist and wheel and checks them with twine. `trace release`:

- refuses to write into a non-empty output directory;
- refuses to publish any site whose source manifest records a source with
  redistribution other than `allowed`;
- copies the development and validation views to `public/`: clean views with
  everything in their bundle (interventions included), other variants with the
  files directly in their view directory, plus each site's
  `source_manifest.json` and `gate_results.json`, and a public `index.json`;
- writes `escrow/held_out_hashes.json` with only opaque identifiers and hashes
  for the 60% test split, so the frozen test set can be verified later without
  disclosing its coordinates, camera and degradation seeds, or intervention
  masks.

`trace release-validate` re-hashes every public file against the release
manifest and checks the escrow manifest.

## Publish

- GitHub holds the code, configs, and small manifests.
- Upload the public release to a dataset host that issues an archival DOI,
  validate the uploaded archive, and record its checksum.
- Update `CITATION.cff` and the DOI only from the frozen release.
- Keep the escrow manifest with the release; keep the test-split bundles
  private.
