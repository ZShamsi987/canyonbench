<h1 align="center">CanyonBench-Trace</h1>

<p align="center">
  <b>A causal benchmark for spatial grounding in aerial vision-language models</b>
</p>

<p align="center">
  A virtual camera renders 1,200 views of 120 US sites with pixel-exact map masks, so the
  evidence behind every answer can be thinned, removed exactly, or replaced, and each answer
  checked against the pixels. 46,841 queries to nine systems.
</p>

<p align="center">
  <b>Zafir Shamsi</b><br>
  <sub>Benchmark design, code, data, and experiments · AAAI-27 GSR-VLM Workshop</sub>
</p>

<p align="center">
  <a href="https://github.com/ZShamsi987/canyonbench/actions/workflows/ci.yml"><img src="https://github.com/ZShamsi987/canyonbench/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB" alt="Python 3.11 | 3.12">
  <img src="https://img.shields.io/badge/types-mypy%20strict-2A6DB2" alt="mypy strict">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <a href="paper/CanyonBench-Trace_AAAI27-GSR-VLM.pdf"><img src="https://img.shields.io/badge/paper-PDF-B31B1B" alt="Paper PDF"></a>
  <a href="https://github.com/ZShamsi987/canyonbench-data"><img src="https://img.shields.io/badge/data-canyonbench--data-6E40C9" alt="Data repository"></a>
</p>

<p align="center">
  <img src="docs/media/hero.gif" width="92%" alt="One Arizona site rendered from 3 km to 24 km. The road's apparent width falls from 5.6 pixels to 0.7 pixels, yet the vision-language models keep answering that a road is visible, including after the mapped road is removed.">
</p>
<p align="center"><sub>One site, rendered by the benchmark from 3 km to 24 km above ground. The road falls from 5.6 px to 0.7 px wide, and every model that committed to an answer kept saying "yes, a road is visible". At 3 km, after the mapped road is removed so a matched filter can no longer find it, all six still say yes. The answers are the models' recorded answers for this site.</sub></p>

<p align="center">
  <a href="paper/CanyonBench-Trace_AAAI27-GSR-VLM.pdf"><b>Paper</b></a> ·
  <a href="paper/poster/poster.pdf"><b>Poster</b></a> ·
  <a href="https://github.com/ZShamsi987/canyonbench-data"><b>Data</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="docs/reproducing.md"><b>Reproduce</b></a> ·
  <a href="#citation"><b>Cite</b></a>
</p>

---

## In short

Altitude decides how many pixels a road gets. A virtual camera renders every view of a real
US site together with its map layers, so a road's apparent width is known in closed form,
and the road can be removed exactly where the map puts it, without hand annotation. We sent
**36,545 queries to nine systems** and **10,296 more to six VLMs**
(GPT-5.6-sol, Claude-Opus-5, Gemini-3.1-Pro, Qwen3.8-Max, Qwen3-VL-235B, Qwen3-VL-8B).

- **The answer survives removal of the road.** On the 128 views where a matched filter
  verifies that the mapped road is gone, the VLMs keep **72–100% of their "yes" answers**.
- **They see roads that are not there.** On 41 images that two blinded auditors judge free
  of any road, track, or path, the VLMs still answer "road present" on **50–79%** of parsed
  answers. Blurring the cells they point to cuts the proprietary models' "yes" from 79% to
  49%; blurring as many other cells leaves 88%.
- **Road answers barely track resolvability.** Every VLM says "yes" on every committed
  follow-up road view in every resolvability band, including 58 views where the road is
  under one pixel wide. An in-domain U-Net falls from 85% to 26%, and the proprietary
  models' *water* answers do fall as the same scenes are coarsened.
- **Pointing tells models apart; accuracy does not.** Balanced-accuracy intervals overlap,
  but only the proprietary models localise the road better than always citing the image
  centre, and their cited cells move off a removed road while their answers stay.
- **Geometry the system already knows catches part of it.** Checking the proprietary
  models' cited cells against a road map flags 5–19% of their "yes" answers before removal
  and 32–59% after; mean confidence on "yes" falls by only 1–6 points.

## Why this matters

Vision-language models are being pointed at aerial and satellite imagery for mapping,
disaster response, and monitoring, and they answer in fluent, confident sentences. A road
detector's mistakes can be checked pixel by pixel. A VLM's "yes, there is a road here" cannot,
unless you control the evidence. Accuracy alone cannot tell a model that sees the road from
one that guesses it from scene context, map priors, or the base rate of the question.

CanyonBench-Trace makes that difference measurable. Because it renders every view, it can
hold the scene fixed while the evidence thins below what the imagery can resolve, delete
exactly the mapped pixels, and verify the deletion against the pixels themselves. The
finding is uncomfortable and useful: in the models we tested, a context-driven guess and a
real detection arrive as the same confident "yes" with the same kind of cited cells, so a
downstream system cannot tell them apart. The paper ends with concrete checks that work
today, and the benchmark is a generator, so it extends to new sites and classes wherever
map sources agree.

The project started with a NASA TechRise high-altitude balloon payload that our team built
and flew. Looking at our own flight video raised the question this benchmark answers: from
tens of kilometres up, what can a model actually see? Frames from that flight still
calibrate the benchmark's photometric degradations.

## How it works

<p align="center">
  <img src="docs/media/overview.png" width="100%" alt="Camera footprints at four altitudes, renders with the mapped road mask, apparent width against altitude, one stretch of road shown pixel by pixel at each altitude, edits of the 3 km view with a model's answers, and how cited cells are scored">
</p>

A camera at altitude $h$ with horizontal field of view $\theta = 40^\circ$ and sensor width
$W = 1024$ px has ground sample distance

$$
\mathrm{GSD}(h) = \frac{2h\tan(\theta/2)}{W}, \qquad w_{\mathrm{app}} = \frac{w_{\mathrm{true}}}{\mathrm{GSD}(h)},
$$

so a feature of width $w$ drops below one pixel above $h^\star = wW / (2\tan(\theta/2))$:
19.0 km for a 13.5 m road at the render, and 14.2 km at the models' 768 px input.

1. **Acquire** a USDA NAIP orthophoto and independent map layers for each site (water from
   NHD, roads from Census TIGER/Line and OpenStreetMap, fields from the Cropland Data Layer),
   with full provenance and hashes.
2. **Gate** each site: G1 time alignment between imagery and map vintages, G2 cross-source
   consensus (two sources must agree on a positive; a negative needs absence in every source
   plus a buffer), G3 resolvability, G4 a detector that can only exclude.
3. **Render** 120 sites at 3, 8, 16 and 24 km in nadir and oblique geometry: crop, resample
   and one planar homography, applied identically to the image and every mask. Every
   altitude is a *downsample* of a 2 m working grid, so no detail is invented, and image and
   masks never misalign. 960 clean views plus 240 degraded ones, with degradations sampled
   from the real balloon flight.
4. **Intervene** with matched pairs: remove, blur, or replace the mapped feature, and apply
   the same edit to a matched off-target region as a control. Removal is verified by a
   location-informed matched filter that pools the road's contrast along its length.
5. **Query** every model through one protocol: constrained JSON with an answer in
   {yes, no, abstain}, a confidence, and up to six cited cells on a 6×6 grid. Malformed output
   is retried three times, then recorded as a format failure, never coerced.
6. **Score** committed answers, abstentions and failures separately; localisation by cell F1
   and area-penalised apF1; intervals from a hierarchical bootstrap over geographic groups
   and sites.

The details are in [docs/benchmark.md](docs/benchmark.md) and
[docs/evaluation.md](docs/evaluation.md).

## Results

### Removing the mapped road leaves the answer in place

<p align="center">
  <img src="docs/media/removal.png" width="100%" alt="Two views before and after verified removal of the mapped road, with the six models' answers">
</p>

<p align="center">
  <img src="docs/media/headline.png" width="100%" alt="Share of yes answers kept after removal, yes on road-free images, and share of cited cells on the road before and after removal">
</p>

(a) Of the views each VLM answers "yes" unedited, the share still "yes" after verified removal
(128 views; the axis starts at 50%). (b) "Yes" on images both blinded auditors judge road-free.
(c) Share of cited cells on the road at 24 km, before and after removal; dashed lines are
always citing the four centre cells (66%) and uniform citing (29%).

### Road answers barely track resolvability

<p align="center">
  <img src="docs/media/resolvability.png" width="100%" alt="Yes rates by resolvability band for six VLMs, the U-Net and the matched filter, and yes rates under fixed-footprint coarsening for roads, water and fields">
</p>

(a) The 160 unedited follow-up road views by band: every VLM answers "yes" on every committed
view, while the held-out U-Net and the matched filter fall off below one pixel. (b) Holding
the scene fixed and coarsening it by k×k block averaging, road answers barely move while
water answers fall.

### Pointing separates models that accuracy does not

| Model | Balanced accuracy [95% CI] | apF1 | Road apF1 |
|:--|:-:|:-:|:-:|
| GPT-5.6-sol | 0.778 [0.709, 0.867] | 0.382 | 0.51 |
| Claude-Opus-5 | 0.850 [0.797, 0.903] | 0.387 | 0.51 |
| Gemini-3.1-Pro | 0.830 [0.765, 0.910] | 0.389 | **0.54** |
| Qwen3.8-Max | 0.820 [0.764, 0.884] | 0.342 | 0.48 |
| Qwen3-VL-235B | 0.703 [0.565, 0.823] | 0.242 | 0.36&dagger; |
| Qwen3-VL-32B | 0.852 [0.788, 0.922] | 0.246 | – |
| Qwen3-VL-8B | 0.849 [0.784, 0.920] | 0.148 | 0.31&dagger; |
| SegFormer (out of domain) | 0.535 [0.477, 0.619] | 0.041 | – |
| U-Net (in domain, roads) | 0.836 | – | – |
| *Always cite the 4 centre cells* | – | – | *0.34* |

<sub>Balanced accuracy and apF1 from the main run, with every model's cells read as prompted. Road apF1 on the 122 unedited follow-up road views at 8–24 km, with the cell offset each model fits on its 3 km answers (&dagger; shifted back by one cell: the Qwen3-VL models' cells fit the road better counted from one). The U-Net's balanced accuracy is on resolved road views only.</sub>

### What the answers rest on

<p align="center">
  <img src="docs/media/roadfree.png" width="100%" alt="Road-free scenes with the cells the models cite, many forming elongated chains along dry washes and ridges">
</p>

With no image at all, road queries draw 4 "yes" answers out of 79, so the answer needs an
image, but not the queried site's own road: sub-pixel road queries re-issued on matched
views of other sites with no mapped road still draw 54% "yes". On road-free images, 20 of the
37 proprietary "yes" answers that cite three or more cells cite a connected, elongated chain,
the shape a road takes, along dry washes, ridges, and tonal boundaries. Blurring exactly those
cells removes many of the answers. The models read road-like landforms as roads.

### What we recommend

- **Evaluating:** control resolvability through camera geometry, report localisation against
  a centre-cell baseline, and fit each model's grid indexing on views with known evidence.
- **Deploying:** where a road map exists, check a positive answer's cited cells against it;
  route queries whose feature is under one pixel at the model's input resolution to
  verification; treat a per-model confidence threshold as a weak filter; do not count on
  self-abstention.

The paper's limitations section is worth reading before relying on any number here: removal
and the audit rest on 160 road views of 16 sites, 13 of them in drylands; the audit has two
auditors; all imagery is US NAIP.

## Quickstart

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ZShamsi987/canyonbench.git
cd canyonbench
uv sync --frozen --extra trace --extra dev
uv run python examples/quickstart.py --out quickstart-output
```

The quickstart needs no downloads, API keys, or GPU. In about 15 seconds it writes a
synthetic georeferenced site, renders it through the camera at all four altitudes and both
geometries with the gates and every intervention, queries a stub model through the same
structured-output runner the real models use, and scores it:

```text
view                 GSD (m/px)  road width (px)
view_a3km_nadir             8.5             4.69
view_a8km_nadir            22.7             1.76
view_a16km_nadir           45.5             0.88
view_a24km_nadir           68.2             0.59
...
Scored 8 queries from a model that always answers yes:
  false-negative rate   0.00
  localisation (apF1)   0.40
```

Then explore the command line, which covers the whole pipeline from source acquisition to
the public release:

```bash
uv run canyonbench --help          # flight-data tier, registration, runs, scoring
uv run canyonbench trace --help    # the CanyonBench-Trace generator and protocol
uv run pytest                      # offline, free, about two minutes
```

## Reproducing the paper

- **The benchmark** is regenerated from public sources by `canyonbench trace discover-sites`,
  `acquire-sources`, `select-sites` and `build`; the frozen configuration is in
  [configs/](configs/). Dataset construction ran on a SLURM CPU cluster
  ([slurm/](slurm/), [scripts/cluster/](scripts/cluster/)).
- **Model runs** use `canyonbench trace run`: open-weight models served with vLLM in
  bfloat16 on a Lambda Cloud A100 ([scripts/gpu/](scripts/gpu/)), proprietary models through
  the OpenRouter API, with hard request and dollar budgets, resumable at the exact request.
- **The follow-up experiments** (verified removal, the cell-free prompt, the blur test,
  fixed-footprint coarsening with and without optical blur, new-biome sites) and the human
  audit are in [experiments/](experiments/); their inputs and outputs, including every model
  answer, are in [canyonbench-data](https://github.com/ZShamsi987/canyonbench-data).

The step-by-step guide is [docs/reproducing.md](docs/reproducing.md), and
[docs/corrections.md](docs/corrections.md) records the instrument defects we found and fixed
along the way.

## Engineering

The code is written so that a wrong benchmark fails loudly rather than producing numbers.

- **Strict schemas everywhere.** Sites, sources, cameras, gates, interventions, prompts,
  predictions and audits are pydantic models with `extra="forbid"`; every artifact is
  validated on write and on read.
- **Fail-closed, hashed builds.** The dataset build refuses missing sources, gate failures,
  pixel misalignment between image and masks, split leakage, or manifest mismatch, and
  writes a SHA-256 for every view.
- **A runner you can leave unattended.** Resumable at the exact request, hard request and
  dollar caps that hold when the run is parallelised, up to three parse retries, explicit
  format failures, and a price pilot that re-prices the whole plan from measured tokens
  before any production spend.
- **Statistics with the site as the unit.** Hierarchical bootstrap over groups and sites,
  Wilson intervals, Bayesian mixed effects, Benjamini-Hochberg correction.
- **Tested and typed.** 170+ offline tests (synthetic GeoTIFFs rendered end to end),
  `mypy --strict`, ruff, and coverage of at least 80% enforced in CI on Python 3.11 and 3.12.

```text
src/canyonbench/
  trace/          the benchmark: sources, gates, rendering, interventions, protocol,
                  runner, metrics, statistics, CAVE verification, release
  eval/           model adapters (OpenAI-compatible, vLLM, HTTP detector, fixtures),
                  budgets, probes, bootstrap and calibration
  pipeline/       real-flight tier: clip ordering, clock sync, frame extraction, quality
  registration/   frame-to-map homographies and overlays
  groundtruth/    label, mask and agreement tooling for the real-flight tier
  cli.py          the `canyonbench` command line
configs/          frozen benchmark, source, prompt and run configuration
experiments/      the paper's follow-up experiments, audit, analyses and tables
examples/         the offline quickstart
scripts/          cluster and GPU drivers, release and check scripts
slurm/            SLURM jobs for acquisition, build, analysis
docs/             benchmark, evaluation, data sources, reproduction, corrections
paper/            the paper and the poster
tests/            offline test suite
```

## Data

[**canyonbench-data**](https://github.com/ZShamsi987/canyonbench-data) holds the dataset card,
JSON schemas, site and source manifests, sample views, every follow-up model answer with its
manifest, the matched-filter and U-Net references, and the blinded human audit (images,
answers, key, and scores). Source imagery and map layers are public (USDA NAIP, USGS NHD and
3DEP, Census TIGER/Line, USDA CDL, OpenStreetMap); their licences and attribution are listed
there and in [docs/data-sources.md](docs/data-sources.md).

## Paper and poster

<p align="center">
  <a href="paper/poster/poster.pdf"><img src="docs/media/poster.jpg" width="88%" alt="Conference poster for CanyonBench-Trace"></a>
</p>

**CanyonBench-Trace: Testing Spatial Grounding in Aerial Vision–Language Models under
Controlled Camera Geometry.** Zafir Shamsi, Atharva Vignesh, Kunsh Mittal, Samuel Asefa,
Pranav Gentela, Prabhav Kongara, Pranav Yogeswaran, Krish Saravana kumar. South Brunswick
High School and SBHS Aerospace Club. AAAI-27 GSR-VLM Workshop (poster).
[PDF](paper/CanyonBench-Trace_AAAI27-GSR-VLM.pdf) · [Poster](paper/poster/poster.pdf)

## Citation

```bibtex
@inproceedings{shamsi2027canyonbench,
  title     = {{CanyonBench-Trace}: Testing Spatial Grounding in Aerial Vision--Language
               Models under Controlled Camera Geometry},
  author    = {Shamsi, Zafir and Vignesh, Atharva and Mittal, Kunsh and Asefa, Samuel and
               Gentela, Pranav and Kongara, Prabhav and Yogeswaran, Pranav and
               {Saravana kumar}, Krish},
  booktitle = {AAAI-27 Workshop on GSR-VLM},
  year      = {2027}
}
```

## Acknowledgements

Students from South Brunswick High School were selected as winners of NASA's TechRise
Student Challenge. As one of the 60 winning teams, we received NASA support for the
development and demonstration of our payload, including its test flight on a high-altitude
balloon, and this support paid for the compute and model access used in this work. We thank
our NASA mentors, Claire Bengtson and Ani Williams, for their guidance, our advisor,
Ms. Shumaila Chishti, and the South Brunswick Aerospace Club. Any opinions, findings, and
conclusions here are the authors' own and do not necessarily reflect the views of NASA.

## License

Code is released under the [MIT License](LICENSE). Data, model outputs, and the audit are
licensed separately in [canyonbench-data](https://github.com/ZShamsi987/canyonbench-data).
