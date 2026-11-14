# Follow-up experiments

Code for the follow-up experiments of the CanyonBench-Trace paper: fixed-footprint coarsening,
verified removal of the mapped road, a cell-free prompt, camera-like optical blur, a blur test on
road-free images, road sites from new biomes, and the blinded human audit of the follow-up
images. It builds the image sets, queries the models with the frozen protocol, retrains the
in-domain U-Net reference, runs every analysis the paper quotes, and writes the LaTeX tables.

The data live in the companion `canyonbench-data` repository: `followup/` (manifests, model
responses, reference outputs, analysis results) and `audit/` (the blinded audit). Their README
files describe every file and the row schema of the model responses.

## Layout

```
experiments/
  common.py                       data-root resolution, file loading, Wilson interval, AUROC,
                                  grid-cell helpers, randomised-tie threshold, audit loading
  followup/                       building the image sets and querying the models
    build_sets.py                 coarsening and removal sets, per-site widths, 2-6 px filter
    build_sweep_oblique.py        coarsening of the 3 km oblique views
    matched_filter.py             matched filter with a configurable reference ring (5-10 px)
    query_models.py               one model on one or more sets, frozen protocol, resumable
    prompts/                      frozen prompts (identical to configs/trace_prompts.yaml), the
                                  cell-free prompt, and the JSON response schema
    unet_reference.py             in-domain U-Net retrain and scores on the follow-up sets
    build_optical_blur_sets.py    coarsening with a camera-like point spread
    build_context_blur_sets.py    blur-test images for the 41 audit-clean road-free images
    build_regions.py              new-biome road sites through the benchmark pipeline
    acquisition_fallbacks.py      NAIP, CDL and URL-signing fallbacks used by build_regions.py
    collect_regions.py            merge per-region outputs into the query manifest
    road_width_crops.py           NAIP crops with a ruler for reading road widths by hand
    run_gpu_session.sh            the GPU session (sets, vLLM, queries, U-Net); it ran on one
                                  Lambda Cloud A100
  audit/                          the blinded human audit
    select_images.py              choose and render the 128 images, write the key
    build_workbooks.py            the two auditors' workbooks (requires openpyxl)
    export_workbooks.py           returned workbooks -> images/ and responses.csv
    check_quality.py              the four quality criteria fixed before scoring
    score.py                      per-group rates, intervals, and kappa
    join_model_answers.py         model answers on the images both auditors judge road-free
  analysis/                       analyses of the responses and reference outputs
    summarize_qwen8b.py           every coarsening and removal cell for Qwen3-VL-8B
    summarize_models.py           per-model coarsening, removal, and new-biome summaries
    removal_checks.py             5-10 px filter on every removal image; guards AUROC; baselines
    guard_operating_points.py     guards at a 90% keep rate; discrimination at k = 1; U-Net views
    guards_and_localization.py    detection by altitude; leave-one-site-out guards; apF1
    verified_removal.py           kept-after-removal on filter-verified views
    audit_graded_guards.py        removal and guards graded by the human audit
    paired_guards.py              paired before/after guard evaluation
    bands_indexing_context.py     bands, coarsening by class and width, cell indexing, context
    fitted_indexing.py            cell-based numbers under each model's fitted indexing
    mainrun_qwen8b_indexing.py    main-run Qwen3-VL-8B apF1 under both readings
    context_blur_analysis.py      the blur test
    optical_blur_analysis.py      optical blur against block averaging
    plain_prompt_summary.py       the cell-free prompt
    equivariance_report.py        equivariance under the imaging transform (main run)
  tables/                         LaTeX tables
    followup_tables.py            tab:sweep, tab:removal, tab:regions, tab:guards, numbers.json
    format_failures_table.py      tab:ff
    guard_pairs_tables.py         tab:guardpairs, tab:guardpairsfull
    audit_tables.py               tab:audit (and a superseded human-graded guard table)
```

## Running

Run every script from the repository root as a module, for example
`python -m experiments.analysis.paired_guards --help`. Each script states its inputs and
outputs in its docstring and in `--help`.

The data root is a checkout of `canyonbench-data`. It is taken from `--data-root`, else from the
`CANYONBENCH_DATA` environment variable, else from `../canyonbench-data` next to this
repository. Analysis scripts write to `followup/analysis/` (audit scripts to `audit/`) in the
data root unless `--out` is given; table scripts write to `--out-dir`.

Requirements: the package with its `trace` extra (numpy, scipy, pandas, pillow, opencv,
rasterio) covers every analysis, audit and table script. Building the region sites also needs the
package's acquisition dependencies; `unet_reference.py` needs torch, `build_workbooks.py`
openpyxl, `road_width_crops.py` pyproj, and `query_models.py` httpx and pyyaml.

### Reproducing the analyses and tables from the published data

Everything below reads only the data repository and reproduces the published files:

```bash
export CANYONBENCH_DATA=../canyonbench-data
for s in summarize_qwen8b summarize_models guard_operating_points guards_and_localization \
         verified_removal audit_graded_guards paired_guards bands_indexing_context \
         fitted_indexing context_blur_analysis optical_blur_analysis plain_prompt_summary; do
  python -m experiments.analysis.$s
done
python -m experiments.audit.check_quality
python -m experiments.audit.score
python -m experiments.audit.join_model_answers
for t in followup_tables format_failures_table guard_pairs_tables audit_tables; do
  python -m experiments.tables.$t --out-dir tables
done
```

`removal_checks.py` must run first when starting from new image sets, because the 5-10 px ring
z it writes (`outer_z`) is the detection test of every later analysis; the published
`removal_checks.json` makes that step unnecessary for the analyses above.

The analysis and audit scripts overwrite their outputs in the data root. Run in a git checkout of
the data repository, `git status` afterwards lists at most `followup/analysis/model_summary.json`
and `followup/analysis/audit_graded_guards.json` as changed (every other regenerated file is
byte-identical), for the reasons below; `git checkout` restores the published versions.

Notes on exact reproduction:

* `summarize_models.py` also scores cited cells on the new-biome sites in the published file;
  that needs the new-biome road masks, which are part of the rendered region set and not of the
  data repository. Without them those `cells` entries are omitted; everything else matches.
* `audit_graded_guards.py` iterates over Python sets of image IDs, so up to three of its means
  can differ from the published file in the last bit (about 1e-16) depending on string-hash
  order; set `PYTHONHASHSEED` for a fixed order.
* The camera-ready tables were typeset from the generated `.tex` files by hand: captions and
  column layout were edited, the Qwen3-VL cell entries use the fitted indexing of
  `fitted_indexing.json`, and Table `tab:ff` gained a block for the blur test and the optical
  blur. The generated files keep the earlier captions.

### Rebuilding the image sets and responses

These steps need the rendered benchmark (and, for the new-biome sites, network access to the
public data services), model API access, or a GPU:

```bash
python -m experiments.followup.build_sets DATASET_DIR SETS_DIR
python -m experiments.followup.build_sweep_oblique DATASET_DIR SETS_DIR
python -m experiments.followup.query_models SETS_DIR OUT.jsonl --base-url URL --model NAME \
    --api-key-env VAR --sets sweep,removal --max-cost 10
WORK_ROOT=... bash experiments/followup/run_gpu_session.sh build   # also vllm, query, unet
python -m experiments.analysis.removal_checks --sets-dir SETS_DIR
python -m experiments.followup.build_optical_blur_sets SRC_DIR SWEEP_MANIFEST SETS_DIR 1 8 32
python -m experiments.followup.build_context_blur_sets SETS_DIR
python -m experiments.followup.build_regions REGIONS_DIR southeast_piedmont
python -m experiments.followup.collect_regions REGIONS_DIR
```

## From the paper to the code

Paths under `followup/` and `audit/` are in the data repository. Labels are the LaTeX labels of
the paper source.

### Main text

| paper item | script | reads | writes |
|---|---|---|---|
| Sec. Experimental Setup: follow-up sets, protocol | `followup/build_sets.py`, `build_sweep_oblique.py`, `query_models.py`, `run_gpu_session.sh` | rendered benchmark | `followup/manifests/`, `followup/predictions/core/` |
| Fig. `fig:removal` | figure inputs | `followup/figure_inputs/removal/`, `manifests/removal.json`, `predictions/core/` | |
| Sec. Results (RQ1) "Verified removal": 155 of 160 undetectable, median \|z\| 0.6 against 6.7, control unchanged | `analysis/removal_checks.py` | rendered sets, `manifests/removal.json`, `masks/` | `analysis/removal_checks.json` (`mf_outer_ring`) |
| kept 97-100% (3-8 km), 90-95% (16 km), 72-92% (24 km) on 128 verified views | `analysis/verified_removal.py` | `removal_checks.json`, `predictions/core/` | `analysis/verified_removal.json` |
| U-Net loses 11 of 26 detections at 3-8 km; every model keeps every "yes" there | `analysis/guards_and_localization.py`, `analysis/audit_graded_guards.py` | `reference/unet.json`, `predictions/core/` | `guards_and_localization.json` (`unet_3_8`), `audit_graded_guards.json` (`unet_flip`) |
| U-Net still finds a road on 16 of 34 removed views; 17% false-positive rate | `analysis/guards_and_localization.py` | `reference/unet.json` | `guards_and_localization.json` (`unet_3_8`) |
| "Road-free images": auditors, 41 audit-clean images | `audit/score.py`, `audit/join_model_answers.py` | `audit/key.csv`, `audit/responses.csv`, `predictions/core/` | `audit/scores.json`, `audit/model_answers.json` |
| VLMs "yes" on 54-92% of the 24 road-free scenes; U-Net 1 of 13 | `analysis/guards_and_localization.py`, `analysis/guard_operating_points.py` | `predictions/core/`, `reference/unet.json` | `guards_and_localization.json` (`roadfree_k1`), `guard_operating_points.json` (`discrimination_k1`) |
| 50-79% "yes" over parsed answers on the 41 images | `analysis/paired_guards.py` | as above | `paired_guards.json` (`yes_over_parsed_41`) |
| Table `tab:audit` | `tables/audit_tables.py` | `audit/model_answers.json`, `audit/scores.json`, `analysis/audit_graded_guards.json` | `tab_audit.tex` |
| Fig. `fig:headline` (a), (b), (c) | figure inputs | `verified_removal.json`, `guards_and_localization.json` (a); `audit/model_answers.json` (b); `model_summary.json` (`cells`) and `fitted_indexing.json` (`cells24`) (c) | |
| "The pointing moves": cells on the road before and after removal; cell-free prompt | `analysis/summarize_models.py`, `analysis/plain_prompt_summary.py` | `predictions/core/`, `predictions/plain_prompt/`, `masks/` | `model_summary.json` (`cells`), `analysis/plain_prompt.json` |
| Sec. Results (RQ2), Fig. `fig:results` (a) bands, (b) width bins | `analysis/bands_indexing_context.py` | `predictions/core/`, `manifests/`, `removal_checks.json`, `reference/unet.json` | `bands_indexing_context.json` (`bands_roads`, `sweep_width`) |
| Table `tab:sweep` | `tables/followup_tables.py` | `analysis/model_summary.json` | `tab_sweep.tex` |
| Table `tab:regions` | `tables/followup_tables.py`, `analysis/verified_removal.py` | `model_summary.json` (`regions`), `verified_removal.json` (`regions_subpixel_orig_z`) | `tab_regions.tex` |
| Sec. Checking Spatial Claims with Geometry, Table `tab:guardpairs` | `analysis/paired_guards.py`, `analysis/fitted_indexing.py`, `tables/guard_pairs_tables.py` | `removal_checks.json`, `audit/`, `predictions/core/`, `masks/` | `paired_guards.json`, `fitted_indexing.json` (`paired`, Qwen3-VL rows), `tab_guard_pairs.tex` |
| Sec. What the Answers Rest On: blur test, chain shape, line content | `followup/build_context_blur_sets.py`, `analysis/context_blur_analysis.py`, `analysis/fitted_indexing.py`, `analysis/bands_indexing_context.py` | `audit/images/`, `predictions/context_blur/`, `predictions/core/` | `manifests/context_blur.json`, `context_blur.json`, `fitted_indexing.json` (`chain`), `bands_indexing_context.json` (`context_lines`) |

### Appendix

| paper item | script | reads | writes |
|---|---|---|---|
| Fig. `fig:pipeline` (site 0115) | figure inputs | `figure_inputs/site_0115/`, `figure_inputs/removal/site_0115/`, `predictions/core/` | |
| Fig. `fig:gallery` | figure inputs | `figure_inputs/subpixel_gallery/` | |
| Fig. `fig:sweep`, Table `tab:sweepfull` | `analysis/summarize_qwen8b.py` | `predictions/core/` (Qwen3-VL-8B) | `qwen8b_summary.json` (`sweep`) |
| Table `tab:ff` | `tables/format_failures_table.py` | `predictions/core/`, `plain_prompt/`, `regions/` | `tab_ff.tex` (the blur rows were added by hand from `predictions/context_blur/` and `optical_blur/`) |
| Apparent width for the follow-up sets | `followup/build_sets.py` (printed summary) | rendered benchmark | `reference/analytic_width.json` |
| Removal operator; verification (14 of 160 at +1 px, none at +3 px, largest \|z\| 2.25, control 139 of 160) | `followup/build_sets.py` | rendered benchmark | `manifests/removal.json` (`mf_z`) |
| Table `tab:removal` | `tables/followup_tables.py` | `model_summary.json`, `reference/unet.json`, `removal_checks.json`, `guards_and_localization.json`, `verified_removal.json` | `tab_removal.tex`; Qwen3-VL cells and cell AUROC from `fitted_indexing.json` |
| Table `tab:removalfull` | `analysis/summarize_qwen8b.py` | `predictions/core/`, `manifests/removal.json`, `reference/unet.json` | `qwen8b_summary.json` (`removal`) |
| Fig. `fig:revgallery` | figure inputs | `figure_inputs/sweep/`, `figure_inputs/removal/`, `removal_checks.json` (`outer_z`) | |
| "U-Net retrain" | `followup/unet_reference.py` | rendered benchmark and sets | `reference/unet.json` |
| "Is the matched-filter check circular?" | `analysis/removal_checks.py` | rendered sets | `removal_checks.json` (`mf_outer_ring`) |
| "Views whose road is undetectable": 80 of 80 on 14 views; coarsened views; 12 of 78 resolved roads missed | `analysis/removal_checks.py`, `analysis/guard_operating_points.py` | | `removal_checks.json` (`undetectable_24km`, `undetectable_coarsened`), `guard_operating_points.json` (`mf_miss_resolved`) |
| the same under the 2-6 px ring (47 of 47 on 8 views) | direct count, no script: committed answers on unedited 24 km views with \|`mf_z`\| < 3 | `manifests/removal.json`, `predictions/core/` | |
| "Cited-cell baselines" | `analysis/removal_checks.py` | | `removal_checks.json` (`cells_baselines`) |
| "Removal beyond the reference detector" | `analysis/guard_operating_points.py` | | `guard_operating_points.json` (`kept16`, `kept_unet_noroad`, `unet_noroad_views`) |
| mean confidence on "yes" before and after removal | `analysis/summarize_models.py` | | `model_summary.json` (`removal`: the yes-weighted average of `mean_conf_yes` over the three altitude groups) |
| "A cell-free prompt" | `analysis/plain_prompt_summary.py` | `predictions/plain_prompt/` | `analysis/plain_prompt.json` |
| Table `tab:guards` | `analysis/guards_and_localization.py`, `tables/followup_tables.py` | | `guards_and_localization.json` (`guards_loso`), `tab_guards.tex`; Qwen3-VL cell rows from `fitted_indexing.json` |
| Table `tab:guardpairsfull` | `tables/guard_pairs_tables.py` | `paired_guards.json` | `tab_guard_pairs_full.tex` |
| "Guards and intervals" (AUROC intervals) | `analysis/removal_checks.py`, `analysis/fitted_indexing.py` | | `removal_checks.json` (`guards`), `fitted_indexing.json` (`auroc_cells`) |
| Table `tab:roadbands`; 14 views with 80 "yes" | `analysis/bands_indexing_context.py`, `analysis/removal_checks.py` | | `bands_indexing_context.json` (`bands_roads`, `band_views`), `removal_checks.json` |
| Table `tab:classwidth` | `analysis/bands_indexing_context.py` | `manifests/sweep.json`, `predictions/core/` | `bands_indexing_context.json` (`sweep_width`) |
| Table `tab:psf` | `followup/build_optical_blur_sets.py`, `analysis/optical_blur_analysis.py` | `predictions/optical_blur/`, `predictions/core/` | `optical_blur.json`; filter row from `reference/optical_blur_matched_filter.json` (blur) and `removal_checks.json` (`sweep_mf`, block) |
| App. Measured Road Widths, Fig. `fig:widths` | `followup/road_width_crops.py` | 3 km nadir cameras and masks, Planetary Computer NAIP | crops and contact sheets; `reference/road_widths_measured.json` holds the hand readings, `road_width_naip_items.json` the items |
| App. Cell Indexing, Table `tab:indexing` | `analysis/bands_indexing_context.py` | | `bands_indexing_context.json` (`indexing`) |
| main-run Qwen3-VL-8B apF1 0.148 to 0.170 | `analysis/mainrun_qwen8b_indexing.py` | main-run dataset and Qwen3-VL-8B shards | `mainrun_qwen8b_indexing.json` |
| App. What the Models Cite on Road-Free Images: chain shape, line content, Table `tab:blurtest`, Fig. `fig:roadfree` | `analysis/fitted_indexing.py`, `analysis/bands_indexing_context.py`, `analysis/context_blur_analysis.py` | `audit/images/`, `predictions/core/`, `predictions/context_blur/` | `fitted_indexing.json` (`chain`), `bands_indexing_context.json` (`context_lines`), `context_blur.json` |
| App. New-Biome Sites (19 candidates, 5 admitted), Fig. `fig:regions` | `followup/build_regions.py`, `acquisition_fallbacks.py`, `collect_regions.py` | public map and imagery services | `manifests/regions/`; the region renders are not in the data repository |
| App. Equivariance under the Imaging Transform | `analysis/equivariance_report.py` | main-run dataset and predictions | equivariance report |
| App. Blinded Audit of the Follow-Up Images: design | `audit/select_images.py`, `audit/build_workbooks.py`, `audit/export_workbooks.py` | rendered sets, `removal_checks.json` | `audit/key.csv`, `audit/images/`, `audit/responses.csv` |
| quality criteria (both auditors pass) | `audit/check_quality.py` | `audit/key.csv`, `audit/responses.csv` | printed |
| Table `tab:auditfull` | `audit/score.py`, `audit/join_model_answers.py` | `audit/` | `audit/scores.json`, `audit/model_answers.json` (`agreement_q1`) |
| "unsure" counts; Q1 and Q2 sensitivity (22 of 41 images, 45-68%) | `analysis/audit_graded_guards.py` | `audit/`, `predictions/core/` | `audit_graded_guards.json` (`audit_ci`, `strict_q1q2`) |

The figure-drawing code is not part of this directory; the inputs of each figure are listed
above.
