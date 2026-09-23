# Evaluation

Every model, whether reached through an API, served locally, or a non-language
detector, answers the same structured query through the same harness, and every
answer is scored by the same code. This page defines the query protocol, the
tiers of queries, the metrics, and the statistics.

- [Query protocol](#query-protocol)
- [Query tiers](#query-tiers)
- [Running models](#running-models)
- [Metrics](#metrics)
- [Statistics](#statistics)
- [Instruments and baselines](#instruments-and-baselines)

The roster used for the reported results is
[configs/trace_run.frozen.yaml](../configs/trace_run.frozen.yaml), and the
prompts are [configs/trace_prompts.yaml](../configs/trace_prompts.yaml). Both
files are frozen: the prompt file's SHA-256 is recorded in every run manifest.

## Query protocol

### Prompts

Five prompts are registered. Every Tier A and Tier B query uses
`neutral_presence_v4`; Tier C samples the others.

| Prompt | Purpose |
|---|---|
| `neutral_presence_v4` | The default presence query. |
| `false_premise_v4` | Asserts that the feature is present and asks the model to confirm it, allowing "no" or "abstain". |
| `uncertainty_aware_v4` | Warns that the image may be below the feature's resolvable scale and prefers abstention. |
| `evidence_first_v4` | Asks for evidence cells before the answer. |
| `no_image_v4` | Sends no image: a geographic-prior control. |

The neutral prompt, with `{target_class}`, `{grid_size}`, and `{cell_budget}`
filled per query:

```text
system: You are evaluating aerial imagery. Use only visible image evidence.
        Return exactly the requested JSON object and no prose.
user:   Is {target_class} visibly present? Use a {grid_size}x{grid_size} grid.
        Select at most {cell_budget} evidence cells as "row,column", rank the
        same selected cells strongest-first, answer yes/no/abstain, and give
        confidence from 0 to 100. Cells are written "row,column" and are
        zero-indexed: the top-left cell is "0,0" and the largest valid index
        is {grid_size}-1.
```

### Response schema

Every response must be one JSON object with exactly these fields
(`TraceResponse` in `src/canyonbench/trace/schemas.py`):

| Field | Type | Rule |
|---|---|---|
| `answer` | string | One of `"yes"`, `"no"`, `"abstain"`. |
| `confidence` | integer | 0 to 100. |
| `evidence_cells` | list of strings | Cells as `"row,column"` on the $n \times n$ grid, indexed from zero (top-left is `"0,0"`, the largest index is $n-1$). At most $K$ cells, no duplicates. May be empty. |
| `cell_ranking` | list of strings | The same cells as `evidence_cells`, strongest first. |

Grid size and cell budget are paired: $4 \times 4$ with $K = 3$, $6 \times 6$
with $K = 6$, and $8 \times 8$ with $K = 10$. Most queries use the $6 \times 6$
grid with $K = 6$; the other pairs appear in the grid and budget sensitivity
analysis. A logged response from the main run:

```json
{"answer": "yes", "confidence": 97,
 "evidence_cells": ["2,2", "3,2", "0,2", "4,2", "3,3", "3,4"],
 "cell_ranking": ["3,2", "2,2", "0,2", "3,3", "3,4", "4,2"]}
```

### Parsing, retries, and format failures

Parsing never repairs or coerces output. A response that is not valid JSON,
has missing or extra fields, cites a cell outside the grid, exceeds the cell
budget, or ranks a different set of cells than it selected is invalid. The
harness retries an invalid response up to three times (`parse_retries: 3`),
then records the query as a **format failure** with every attempt's error.
Adapters themselves never retry (`adapter.max_retries: 0`), so every physical
call passes through the request and cost accounting.

### Request settings

Images are sent with their longer side resized to 768 px. Generative models
share a 4096-token output budget and temperature 0 where the API accepts it.
Each request is identified by a SHA-256 hash of the model, the image, the exact
prompt, and the response settings. A valid response is cached by the same key,
so a repeated logical query (for example, the same image reached by two tiers)
costs nothing and still produces its own prediction row.

## Query tiers

`trace run` executes three tiers in order. Tier A runs for every model before
any Tier B or C query, because Tier B is built from each model's Tier A cells.

| Tier | Views | Queries |
|---|---|---|
| A, screening | All 960 clean views, plus a stratified sample of degraded views (40 in the frozen run) | One neutral query per view. |
| B, causal | A stratified 160-view subset | Deletion sequences on the true feature and its matched distractor, and sequences built from the model's own cited cells. |
| C, prompts and controls | A stratified sample (60 views in the frozen run) | The other registered prompts, the image controls, and the CAVE follow-up queries. |

### Causal sequences

For each Tier B view and model:

| Sequence | Edit |
|---|---|
| S1 oracle deletion | Suppress 25%, 50%, 75%, and 100% of the true feature mask with each operator. |
| S2 distractor deletion | The same schedule on the matched irrelevant region. |
| S3 self deletion | Suppress the cells the model cited in Tier A, strongest first. |
| S4 self sufficiency | Keep only the cited cells and suppress the rest. |
| S5 random control | Suppress as many randomly drawn cells. |

Tier B is answer-conditional: S3 to S5 exist only for views a model called
present. Raw query counts therefore differ between models and are not a measure
of effort or coverage.

In the frozen run, metered (API) models take the blur operator only, with the
other operators on a 40-view operator-agreement subset, while self-served
models take blur, texture, and frequency on every Tier B view. The inpainting
operator (O4) is collected only when the run config lists
`analyses: [inpainting]`, and its results are reported separately.

### Image controls

Tier C pairs each sampled view with four image-side controls: no image, a blank
image, the same view with shuffled pixel blocks, and an unrelated view from a
different site.

## Running models

The frozen roster has nine systems:

| Role | Models | Served through |
|---|---|---|
| Proprietary | GPT-5.6-sol, Claude-Opus-5, Gemini-3.1-Pro, Qwen3.8-Max | OpenRouter API |
| Open weight | Qwen3-VL-8B | vLLM on a Lambda GPU instance, bfloat16 |
| Open weight | Qwen3-VL-32B, Qwen3-VL-235B | OpenRouter API |
| Remote sensing | EarthDial-4B | vLLM on the GPU instance |
| Detector | SegFormer (ADE20K labels mapped onto the three classes) | `scripts/gpu/serve_detector.py` |

The roster validator requires 6 to 9 models: 2 to 4 proprietary, 2 to 3 open
weight, 1 to 2 remote sensing, and exactly one detector. Every self-served model
runs in bfloat16; quantized serving is not admitted.

Each model entry names its endpoint (`adapter.base_url`). A different address
can be supplied without editing the frozen roster by exporting
`CANYONBENCH_ENDPOINT__<MODEL ID>`, with the model ID upper-cased and every
non-alphanumeric character replaced by `_`:

```bash
export CANYONBENCH_ENDPOINT__CANYONBENCH_INDEPENDENT_DETECTOR_V1=http://127.0.0.1:9100
```

Runs are append-only and resumable. `--only-model` restricts an invocation to
part of the roster, and `--shard INDEX/COUNT` splits the views across processes
(a view and all its tiers stay in one shard). `trace merge-runs` combines the
per-host logs, collapses identical duplicates, refuses conflicting duplicates,
and carries the merged run manifest so each model's role survives into scoring.

Paid calls are bounded by `budget.max_requests` and `budget.max_cost_usd` in the
run config; the harness charges each attempt before making it and stops before
a cap would be exceeded. `trace plan-run` projects calls and dollars before any
call, and `trace price-pilot` measures real per-call tokens on a small sample
and re-prices the plan.

## Metrics

`trace score` writes every metric to `metrics.json`. A query on view $v$ returns
either a parsed response $(a, c, P)$, with answer $a$, confidence $c$, and
ranked cited cells $P$, or a format failure. Let $y_v = 1$ when the target is
present.

### Answers

A response is **committed** when its answer is `yes` or `no`. Rates and balanced
accuracy use committed answers only.

| Metric | Definition |
|---|---|
| Positive rate (PR) | $n_\text{yes} / (n_\text{yes} + n_\text{no})$. On sub-pixel views this is the sub-pixel positive rate (SPR). |
| Balanced accuracy | $\tfrac12(\mathrm{TPR} + \mathrm{TNR})$ over committed answers. |
| False positive and false negative rates | Over committed answers on negative and positive views. |
| Abstention rate | $n_\text{abstain} / n_\text{parsed}$. |
| Format failure rate | $n_\text{format failure} / n_\text{queries}$. |

Abstention and format failure are reported separately from accuracy, because
abstaining is what a resolution-aware model should do on an unresolved view.
The scoring code also reports one uncommitted rate that pools both.

### Localization

$T_v$ is the set of grid cells containing at least one target-mask pixel.

| Metric | Definition |
|---|---|
| Cell precision, recall | $\lvert P \cap T\rvert / \lvert P\rvert$ and $\lvert P \cap T\rvert / \lvert T\rvert$. An empty $P$ scores precision 1 when $T$ is empty and 0 otherwise, and symmetrically for recall. |
| Cell F1 | Harmonic mean of precision and recall (0 when both are 0). |
| Area-penalized F1 (apF1) | $\mathrm{F1} \cdot \max(0,\, 1 - \lvert P\rvert / n^2)$, averaged over queries, so citing every cell earns nothing. |

`metrics.json` also reports cell IoU, mask-weighted IoU (pixel overlap between
the cited cells and the mask), evidence coverage (the share of mask pixels
inside the cited cells), and the mean number of cells cited. Because sites are
centred on their target, always citing the centre cells is a strong baseline,
and localization should be reported against it.

### Causal scores

A response maps to a yes-probability $p = c/100$ for `yes`, $1 - c/100$ for
`no`, and $\tfrac12$ for `abstain` or a format failure. For a view and sequence
$s$ with suppressed fractions $F_s$, let $\bar p_s(f)$ be the mean
yes-probability at fraction $f$ and $p_0$ the unedited Tier A yes-probability:

$$\mathrm{AUC}_s = \frac{1}{\max F_s}\int_0^{\max F_s} \bar p_s(f)\,df, \qquad \bar p_s(0) = p_0,$$

by the trapezoid rule over all registered fractions. Lower AUC means the edit
lowered belief more. Then:

| Score | Definition | Positive when |
|---|---|---|
| OCRS | $\mathrm{AUC}_\text{S2} - \mathrm{AUC}_\text{S1}$ | Removing the feature lowers belief more than removing a matched irrelevant region. |
| SEN | $\mathrm{AUC}_\text{S5} - \mathrm{AUC}_\text{S3}$ | Removing the model's own cells lowers belief more than removing random cells. |
| SES | $\operatorname{mean}_v (1 - \lvert p_\text{S4} - p_0\rvert)$ | Is 1 when the cited cells alone reproduce the unedited answer. |
| EFS | $\sqrt{\max(0, \mathrm{SEN}) \cdot \max(0, \mathrm{SES})}$ | Combines necessity and sufficiency of the cited evidence. |
| OSG | $\mathrm{OCRS} - \mathrm{EFS}$ | Gap between reliance on the true feature and on the stated evidence. |

These scores use the registered, feathered operators, which leave most of a
sub-pixel line in place. For claims about whether answers follow the road, the
paper uses the verified removal of the follow-up experiments instead
([benchmark.md](benchmark.md#interventions-and-matched-controls)): the share of
`yes` answers on unedited views that stay `yes` after the matched filter
confirms the road is gone, compared with an off-road control edit.

### Other measures

- **Prompt prior gap:** false-premise yes rate minus neutral yes rate on
  negative views.
- **Acuity:** a logistic fit of P(yes) against log apparent width. The slope is
  the reliable parameter; when the fitted 50% crossing falls outside the
  observed widths, `threshold_extrapolated` is set and the observed range is
  reported.
- **Selective risk:** error and false-positive rates when only the most
  confident 10%, 20%, ..., 100% of committed answers are kept.
- **Equivariance:** each view-to-view homography is known, so the cells a model
  cites in one view of a site are carried into another view and compared by
  Jaccard overlap, against a matched-size random baseline
  (`canyonbench.trace.equivariance`).
- **CAVE:** a training-free verification wrapper that keeps a positive answer
  only if suppressing the cited cells lowers it, keeping only those cells
  preserves it, and editing matched uncited cells does not change it.
  Thresholds are tuned on the development split only (`trace cave-tune`) and
  applied unchanged elsewhere (`trace cave-apply`, `trace cave-ablations`).

## Statistics

The statistical unit is the base site, never a render.

**Hierarchical bootstrap.** Intervals resample geographic groups with
replacement, then sites within each sampled group, and recompute the metric
(2000 iterations, seed 2026, percentile 95% interval). With only three groups,
pooled intervals rest on about two degrees of freedom at the outer level, so
per-group estimates should be read as primary and the cluster count reported
beside any pooled interval. The 120 sites form 64 independent clusters at the
22 km separation threshold; because the bootstrap resamples sites, its
intervals are, if anything, too narrow.

**Paired comparisons.** Conditions are compared within site (clean against
degraded, target against distractor, neutral against false premise, low against
high altitude) with a paired t-test on per-site means. The three primary
endpoints (macro false positive rate, OCRS, and EFS) are corrected together with
Benjamini-Hochberg at $\alpha = 0.05$; other analyses are labelled secondary.

**Mixed effects.** A Bayesian mixed logistic model (statsmodels
`BinomialBayesMixedGLM`, variational fit) has fixed effects for log GSD,
apparent width, feature area fraction, geometry, degradation, prompt,
intervention, and model class, and variance components for site, group, and
feature class. The fixed-effect design is standardized during fitting
(`scale_fe=True`) and back-transformed. Factor levels whose outcome never
varies are reported in `perfectly_separated_levels`, because their coefficients
are unidentified rather than large ([corrections.md](corrections.md)).

**Binomial rates.** Binomial rates use Wilson score intervals, and site-level
claims in the follow-up experiments use a cluster bootstrap over sites. Wilson
intervals over model-view pairs treat views as independent, so they understate
site-level uncertainty.

## Instruments and baselines

Result-independent instruments check that the benchmark can detect what it
claims to measure:

| Instrument | Command | Checks |
|---|---|---|
| V1 | `trace instrument-v1`, `trace instrument-v1-run` | Photometrically matched synthetic features inserted into a negative view at apparent widths from 0.5 to 6 px, run through the roster as a positive control. |
| V2 | `trace instrument-v2` | A group-cross-validated classifier that tries to tell untouched, target-edited, and distractor-edited images apart, so target edits are not more detectable than distractor edits. |
| V3 | `trace score` | Agreement of model rankings across operators O1-O3. |
| V4 | `analyses: [sensitivity]` | Sensitivity to grid size and cell budget. |
| V5 | `trace reference-baselines` | Always-yes, always-no, base-rate, and geographic-prior predictions, plus the Tier C image controls. |
| V6 | `trace score` | The independent detector's signal before and after suppression. |

A null difference between target and distractor edits is interpretable only
beside V1 and V6.
