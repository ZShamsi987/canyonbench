# Audit protocol

Two human audits check claims that rest on automatic tests. Neither produces a
label: every label in the benchmark comes from projected map masks. Auditors
are identified only as AUD-A and AUD-B (auditor 1 and auditor 2).

- [Audit 1: quality control of the main set](#audit-1-quality-control-of-the-main-set)
- [Audit 2: blinded audit of the follow-up images](#audit-2-blinded-audit-of-the-follow-up-images)

## Audit 1: quality control of the main set

### Purpose and timing

The first audit checks that the generated views match the maps that labelled
them. It ran after the dataset was built and before any model was queried, so
that a problem could still lead to sites being regenerated or dropped. Auditors
saw no model output.

### Sample

`canyonbench trace audit-sample` draws a stratified 10% sample of views (the
registered range is 5% to 10%), stratified by group, class, and case type, and
writes one CSV row per view per auditor. The main-set audit covered 96 views,
192 rows. Both auditors received the same views.

```bash
canyonbench trace audit-sample "$CANYONBENCH_DATASET_DIR" "$CANYONBENCH_DATA/audits/audit.csv" \
  --auditor-1 AUD-A --auditor-2 AUD-B --fraction 0.1
python scripts/cluster/package_audit.py "$CANYONBENCH_DATA/audits/audit.csv"
```

`package_audit.py` refuses to package a sample with a missing or unreadable
review sheet, different view lists for the two auditors, answer cells already
filled in, or fewer than all four altitudes, and then writes one zip with the
CSV, the sheets, and this document.

### What auditors saw

Each view has one review sheet, `audit_assets/<site>__<view>.png`: panels of
1024 × 1024 px in two columns, each under a printed label, with up to four rows:

| Row | Left | Right |
|---|---|---|
| 1 | `clean RGB`: the view exactly as rendered | `target overlay: <class>`: the same view with the mapped feature in red |
| 2 | `blur: target` | `blur: distractor` |
| 3 | `texture: target` | `texture: distractor` |
| 4 | `frequency: target` | `frequency: distractor` |

Rows 2 to 4 show the feature, and a matched irrelevant region, suppressed at
100% by each operator. Most sheets have only row 1: negative views have no
feature to edit, and some positives cannot host a matched distractor.

The CSV names the site, the view, the auditor, and the `target_class`. Each
class is narrower than the everyday word:

| Class | Marked | Not marked |
|---|---|---|
| `road` | Major roads: interstates, US highways, state routes | Local streets, farm tracks, dirt roads, driveways |
| `water` | Mapped surface water: lakes, reservoirs, rivers | Playas, washes, and marsh |
| `field` | Actively cultivated cropland | Pasture, bare rock, scrub, farmyards, treelines |

### Rules

- Work alone, and do not compare answers until both sheets are submitted. The
  agreement rate between auditors is a reported result.
- View sheets at 100% zoom (one image pixel per screen pixel) and never beyond:
  question 2 is about what is visible at the image's own resolution.
- Answer every question with `yes` or `no`. A blank cell is rejected by the
  loader. `notes` is optional and only for objective failure details.
- Do not reorder, rename, add, or delete rows or columns, and do not edit the
  other auditor's rows.
- If the packet itself is broken (a missing sheet or an image that will not
  open), report it rather than working around it.

### The four questions

| Column | Question | Answer `yes` when | Notes |
|---|---|---|---|
| `overlay_aligned` | Does the red overlay sit on the mapped feature? | The red follows the visible feature, or the feature cannot be seen but the red is in a plausible place that nothing in the image contradicts. | `no` only when the feature and the red are visibly in different places (offset, rotated, or on something else). Small differences in extent are expected from map generalisation. |
| `feature_resolvable` | Can you see the feature in the clean panel, unmarked, at 100%? | You could point at it with the overlay hidden and would bet on being right. | A measurement, not a check: both answers are correct. Use the overlay only to know where to look. |
| `obvious_edit_artifact` | Does any edited panel look pasted in? | There is a hard rectangular boundary, a straight seam that follows nothing in the scene, a colour from another image, or a repeated tile. | Blur and softness are the intended edit, not artifacts. `no` when the sheet has no edited panels. |
| `source_mismatch` | Do the image and the map plainly disagree? | The image refutes the map: a road painted across open desert with no road, a lake over dry ground, a field over bare rock. | Not seeing a feature is question 2, not a mismatch. Reserve `yes` for cases you would defend. |

### Scoring

```bash
canyonbench trace audit-summary "$CANYONBENCH_DATA/audits/audit.csv" \
  "$CANYONBENCH_DATA/reports/audit-summary.json" --dataset-dir "$CANYONBENCH_DATASET_DIR"
```

`audit-summary` validates every row, requires exactly two records per sampled
view, and reports per-question agreement, failure votes, and prevalence. With
`--dataset-dir` it joins the `feature_resolvable` votes onto each view's derived
flags. The preregistered kill criterion: if more than 10% of audited views are
flagged as a source mismatch, the affected classes or regions are narrowed and
the gates tightened.

### Results

| Measure | Value |
|---|---|
| Agreement on `overlay_aligned` | 1.00 |
| Agreement on `feature_resolvable` | 0.979 |
| Agreement on `source_mismatch` | 0.969 |
| Agreement on `obvious_edit_artifact` | 0.958 |
| Source-mismatch prevalence | 2.6% (kill criterion: 10%) |
| Audited positive views judged resolvable | 91.7% |
| Audited negative views judged absent | 97.9% |

`feature_resolvable` was also registered as the human criterion of the
extinction band ([benchmark.md](benchmark.md#apparent-width-and-the-sub-pixel-band)).
The sample was drawn before the width estimator was corrected, when the band was
empty, so it contains no band-targeted views and that criterion remains
unevaluated ([corrections.md](corrections.md)).

## Audit 2: blinded audit of the follow-up images

### Purpose

The follow-up experiments rest two claims on automatic checks: that a removed
road is gone (verified by a matched filter), and that a scene with no mapped
road has no road. The second audit tests both directly.

### Images

128 images, each exactly as the models received it (768 px on the longer side,
JPEG quality 90), in five groups:

| Group | Images | Content |
|---|---:|---|
| A | 40 | All removed road views at 24 km |
| B | 40 | Removed road views at 3 and 8 km, sampled at random (20 each) |
| C | 14 | Unedited 24 km road views whose road the matched filter cannot detect |
| D | 24 | 3 km scenes where no map source shows a road |
| E | 10 | Unedited 3 and 8 km views with a clearly detectable road ($\lvert z\rvert > 5$), as decoys |

Images carry opaque identifiers (`IMG-101` onward); the mapping to group, site,
and view is kept in a private key.

### Procedure

Two auditors who did not build the benchmark worked from a spreadsheet with
the images embedded, each in an independent random order, without group labels
and without discussion. For each image they answered two questions with `yes`,
`no`, or `unsure`:

- **Q1:** Is any road, track, or path visible anywhere in the image?
- **Q2:** Is there a strip or scar where a road seems to have been?

### Quality criteria

Fixed before any group result was examined: an auditor's sheet is used only if
both questions are answered on at least 95% of rows, Q1 is `yes` on at least 8
of the 10 decoys, neither question has a single answer on more than 95% of
rows, and the image order is unchanged. Both auditors passed: 128 of 128 rows
complete, decoys 10/10 and 9/10, a largest single-answer share of 70%, and the
order intact.

### Results for Q1

| Group | "yes" (AUD-A, AUD-B) | Pooled "yes" rate [95% CI] | Both "no" | Agree | Cohen's κ |
|---|---|---|---:|---:|---:|
| A: removed, 24 km (40) | 21, 19 | 50% [30, 70] | 15 | 30 | 0.50 |
| B: removed, 3-8 km (40) | 29, 26 | 69% [51, 83] | 7 | 29 | 0.36 |
| C: unedited, filter cannot detect (14) | 14, 9 | 82% [62, 97] | 0 | 9 | n/a |
| D: no mapped road (24) | 1, 3 | 8% [2, 17] | 19 | 19 | -0.07 |
| E: decoys (10) | 10, 9 | 95% [86, 100] | 0 | 9 | n/a |

Intervals are site-cluster bootstrap intervals. κ is omitted where an auditor
did not vary; in group D agreement is high but almost all on "no", so κ is near
zero.

Q1 behaved as intended. It confirms 19 of the 24 road-free scenes, shows that
most roads the filter cannot detect at 24 km are visible to a person, and shows
that removing the mapped road often leaves other tracks in view. The 41 images
that both auditors judge free of any road, track, or path (22 removed views and
the 19 confirmed road-free scenes) are the set on which the paper calls a
model's "yes" unsupported.

Q2 did not work: agreement was near chance (κ ≤ 0.12), and one auditor marked
a scar on 8 of the 10 unedited decoys. It is used only as a stricter filter
(excluding images either auditor marks with a scar leaves 22 of the 41).

The scripts that select the images, build the auditor workbooks, and score the
returned sheets are with the follow-up experiments in `experiments/`.
