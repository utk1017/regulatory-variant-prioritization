# v1.1: gap-rule designs

v1 is frozen as the reported baseline. v1.1 adds two variants of how the model treats lab results
and AlphaGenome predictions for the same mechanism, built as configuration switches on the v1
code. They use v1's data and AlphaGenome calls unchanged.

The question all designs answer differently: **when a variant has both a lab result and an
AlphaGenome prediction for the same mechanism, how much does each count?**

| Design | Run config | AlphaGenome where a lab result exists | Coded lab results (SpliceVarDB) | ZRS MPRA |
|---|---|---|---|---|
| 1 Strict (v1) | `run_v1.yaml` | hidden | read as 1 / 0.5 / 0 | in the score |
| 2 Calibrated | `run_v1_1_calibrated.yaml` | hidden | regression-calibrated | out (cannot observe the mechanism) |
| 3 Off | `run_v1_1_off.yaml` | combined by stage 1 | regression-calibrated | out (cannot observe the mechanism) |

Designs 2 and 3 differ only in `measurement.gap_rule`, so comparing them tests "replace" against
"combine" directly. A later v2 (AlphaGenome-anchored, with separate computational and
functional points) is not built here.

## Why: what failed in v1

Re-scoring v1's saved fits showed that the evidence-rich drop (AUROC 0.834 vs 0.936 sparse) came
from the gap rule:

- **Scale.** Stage 1 learned a sensible conversion for SpliceVarDB (loading ~0.4, so
  "splice-altering" points to ~2.8 on the splicing scale). Its fixed standard error (0.25) made
  the reading imprecise, so the population prior pulled it down to ~1.6. AlphaGenome puts the same
  variants at ~2.5, and stage 2 learned its splicing slope mostly from AlphaGenome-scale effects.
  The 36 pathogenic splice-altering variants therefore looked benign next to other genes'
  variants.
- **Mechanism.** Pathogenic ZRS variants cause ectopic anterior SHH expression in the limb bud.
  The MPRA measures how active the enhancer is in NIH3T3 cells co-transfected with limb
  transcription factors, not where it fires. Trusting it fully gave SHH an AUROC of 0.54.

## What changed in the code

| Switch | Where | What it does |
|---|---|---|
| `measurement.gap_rule: strict / off` | `l4_measurement/gap_rule.py`, `measurements.alphagenome_measurements` | `off` lets every AlphaGenome record of a scored variant into its score. Training variants and variants with a failed lab query are still not scored. |
| `curated.unobservable_assays` | `configs/curated/unobservable_assays.tsv`, `gap_rule.py` | Results of a listed assay stay in the stage-1 fit but leave the score. Where they were the only lab result, AlphaGenome fills in as for a gap. From 2026-12-05 the variants such an assay tested also get no benign points in Layer 6 (`gap_rule.unobservable_variants`, flag `mechanism_unobservable`). One row: SHH / MPRA. |
| `calibration.posterior_from: full_fit / bootstrap_median` | `l6_calibration/calibrate.py` (`assign`) | Log LR and posterior (`RV_POST`) from the single full-data fit (v1) or the median over the bootstrap fits. Added 2026-12-05; see [Layer 6 and 7](#layer-6-and-7-2026-11-30-fixed-2026-12-05). |
| `calibration.monotone_points` | `calibrate.py` (`monotone`) | Points never fall as the score rises: one-sided thresholds over the calibration samples' score range. Added 2026-12-05. |
| `model.stage1.calibrated_lab_groups` | `l5_model/lab_calibration.py`, `pipeline.py` | Regression calibration (below). |
| `upstream_run` | `config.RunConfig.run_for` | Layers 0–3 and the regional extracts are read from that run. `regvar l0`–`l3` and `fetch-regions` refuse to run for such a config. |
| `regvar compare` | `evaluation/compare.py` | Paired bootstrap comparison of runs (below). `--baselines` adds the baselines on the same variants and resamples. |
| New baselines | `evaluation/baselines.py` | `logistic_no_lab` and `lightgbm_no_lab` (no lab columns), and `lightgbm_tested_only` (lab columns replaced by tested / not-tested flags). See [Against the baselines](#against-the-baselines). |

The evidence strata are not changed: they say which assays tested a variant, not how the model
uses the results.

### Regression calibration of coded assays

A coded assay says which class a variant falls in, not how large its effect is. Regression
calibration (Carroll et al., *Measurement Error in Nonlinear Models*, ch. 4) replaces a coarse
measurement by the expected true value given it, estimated where both are seen:

- **The estimate.** E[F | code] is the mean AlphaGenome-only stage-1 effect of variants with the
  same code in **other genes**. The variance is that of the mixture: mean(sd²) + var(mean).
- **Where it applies.** Only where coded results are a variant's only scored evidence for that
  mechanism. Under `off`, AlphaGenome also enters, and stage 1 already puts the code on the right
  scale.
- **No circularity through AlphaGenome or labels.** AlphaGenome is only the ruler: it never enters
  the variant's own score, and the ruler for a variant never uses its own gene. No labels are used.
- **Why not the population prior.** Variants an assay tested were pre-selected (SpliceVarDB
  collects suspected splice variants). The population prior is the wrong prior for them, and
  that is why "normal" maps to ~0.8, not 0.
- **Rescoring.** The ruler is saved with the fit (`l5/stage1_ruler.parquet`). Rescoring (masking,
  ledger) applies it the same way.

A dry run with v1's stage-1 fits (2026-11-28, in memory) built the ruler from all 50 SpliceVarDB
variants. Unlabelled variants count, since no labels are used. Mean AlphaGenome-only splicing
effect:
- normal: 1.02 (8 variants, 6 genes);
- low-frequency: 1.47 (3 variants, 3 genes);
- splice-altering: 2.51 (39 variants, 9 genes).

The per-variant calibrated values, which leave the variant's own gene out, averaged 1.11 / 1.47 /
2.53, against 0.56 / 0.94 / 1.58 in v1. "Normal" maps to ~1, not 0: the variants SpliceVarDB
tested and found normal still carry moderate AlphaGenome splicing predictions. The low classes
rest on very few variants.

The same dry run checked the scoring flags against v1's measurement table:
- v1's config through the new code: 0 of 519,939 records changed.
- Calibrated: only SHH changes (2,910 MPRA records leave the score, 5,820 AlphaGenome activity
  records enter).
- Off: AlphaGenome enters for the five MPRA genes, 30 genes with eQTL or 3′UTR-MPRA results and
  12 SpliceVarDB genes.

## Pre-registered comparison (written 2026-11-28, before any v1.1 refit)

Proxy results exist (v1's stage-1 fits with a stand-in stage 2). They motivated these designs, so
the comparison below is not blind to them. It is fixed now, before the real refits.

**Runs.** v1, v1_1_calibrated and v1_1_off: same data and seed, so the same gene folds and
leave-one-gene-out splits.

**Command.** `regvar compare configs/run_v1.yaml configs/run_v1_1_calibrated.yaml configs/run_v1_1_off.yaml`.
It reports AUROC with paired-bootstrap differences (2,000 resamples), from v1 as the reference.
The calibrated vs off difference comes from rerunning with `run_v1_1_calibrated.yaml` first.

**Groups.**
- In scope, rich (81 P / 41 B) and sparse (253 P / 4,378 B).
- Rich without splicing-assay variants: the circularity check. SpliceVarDB's class nearly equals
  the ClinVar label: splice-altering 36 P / 1 B; low-frequency 1 P / 2 B; normal 0 P / 4 B.
- Splicing-assay variants.
- Each in-scope gene with at least 5 labels of each class: 20 genes, including LDLR and SHH.

**Intervals.** Pooled groups also get a gene-cluster bootstrap interval. It is the one to quote
when variant-level and gene-level intervals disagree.

**Primary comparisons:**
1. Calibrated vs strict, in the rich stratum: does repairing scale and mechanism fix v1's failure?
2. Off vs calibrated, in the rich stratum and within genes: does combining beat replacing?

**Secondary.**
- The same comparisons without splicing-assay variants.
- The sparse stratum, which should not get worse: it changes only through eQTL variants under
  `off` and through the stage-2 refit.

**Reading the results.**
- If off beats calibrated within genes (a paired interval above 0 in LDLR, or in the rich
  stratum), combining adds information the gap rule throws away. That motivates v2, which
  combines but keeps computational and lab points separate.
- If the two are within ±0.01 with intervals covering 0, the calibrated gap rule is enough, and
  v2 becomes optional.
- All results are reported either way.

**Proxy expectations (rich AUROC):** strict 0.876, calibrated 0.931, off 0.935; LDLR 0.626 /
0.687 / 0.788; SHH 0.473 / 0.714 / 0.725. These came from v1's stage-1 parameters with a stand-in
logistic stage 2, and off's proxy had no calibration. The within-gene and splice-group samples
are small (7 benign splice-assay variants).

**Disclosed as post hoc:**
- the SHH MPRA entry in `unobservable_assays.tsv`;
- the choice of SpliceVarDB for calibration.

Both were made after seeing v1's results.

## Results (2026-11-29)

L4 and L5 ran for both designs.
- **The fits behaved as designed.** The SpliceVarDB ruler matched the dry run: 1.01 / 1.48 / 2.51.
  It calibrated all 50 SpliceVarDB variants under `calibrated` and none under `off`, where
  AlphaGenome enters for them. Both runs have the 1,455 SHH gap outputs.
- **Outputs:**
  - `data/comparisons/v1_vs_v1_1_calibrated_vs_v1_1_off/` (pre-registered);
  - `data/comparisons/v1_1_calibrated_vs_v1_1_off/`;
  - `data/comparisons/v1_vs_v1_1_calibrated_vs_v1_1_off_with_baselines/`.

### Pre-registered comparison

AUROC; differences are paired, with the variant-level interval first and the gene-cluster interval
as "gene".

| Group | v1 | calibrated | off |
|---|---|---|---|
| In scope (334 P / 4,419 B, 33 genes) | 0.929 | 0.944 | 0.938 |
| Rich (81 P / 41 B, 16 genes) | 0.834 | 0.929 | 0.933 |
| Sparse (253 P / 4,378 B) | 0.935 | 0.937 | 0.936 |
| Rich without splicing-assay variants (44 P / 34 B, 8 genes) | 0.900 | 0.914 | 0.934 |
| Splicing-assay variants (37 P / 7 B) | 0.919 | 0.900 | 0.958 |

**Primary 1, calibrated vs strict, rich: +0.095.**
- Variant-level interval [+0.044, +0.154]; gene-level [−0.004, +0.203].
- The gene-level interval is the one to quote when they disagree, and it just touches 0. So this is
  a large gain, borderline at gene level, with only 16 genes in the stratum.
- In scope, the gain is +0.015, and both intervals exclude 0 (gene [+0.005, +0.030]).

**Primary 2, off vs calibrated: no difference.**
- Rich: +0.004 [−0.042, +0.048], gene [−0.041, +0.054].
- LDLR: +0.006 [−0.008, +0.026].
- Both are within ±0.01 with intervals covering 0. **By the pre-registered rule, the calibrated
  gap rule is enough and v2 becomes optional.**

**Secondary.**
- **Without splicing-assay variants:**
  - calibrated vs strict: +0.015 [−0.005, +0.041];
  - off vs strict: +0.035 [+0.005, +0.074], gene [+0.000, +0.139];
  - off vs calibrated: +0.020 [−0.001, +0.052], gene [+0.000, +0.072].
- **Sparse did not get worse:**
  - calibrated vs strict: +0.002 [+0.001, +0.003];
  - off vs calibrated: −0.001 [−0.002, −0.000].

### Where the gains come from (exploratory)

- **The scale repair works across genes.** In v1, SpliceVarDB-confirmed pathogenic variants sat at
  the 76th percentile of rich benigns (median); under both designs they sit at the top. Rich P–B
  pairs from different genes (3,088 of 3,321) were ordered correctly in 0.849 of cases in v1 and
  0.942 in both designs. Pairs with a splicing-assay pathogenic variant went from 0.742 to 0.955
  (calibrated). Most of the rich gain is this.
- **The mechanism repair works within SHH.** On SHH's rich variants (7 P / 13 B), AUROC was 0.549 /
  0.758 / 0.780; calibrated vs strict +0.209 [+0.013, +0.407]. This gain does not involve
  SpliceVarDB.
- **Off and calibrated win in different places.**
  - **Within-gene rich pairs (233): off is ahead.** They were ordered correctly in 0.639 / 0.755 /
    0.820 of cases, mostly LDLR and SHH pairs. On LDLR's rich variants (9 P / 11 B), AUROC was
    0.626 / 0.687 / 0.778; off vs calibrated +0.091 [−0.044, +0.293].
  - **Where a lab result is decisive: calibrated is ahead.** In ABCA4, off lets AlphaGenome pull
    two SpliceVarDB-confirmed pathogenic variants down to ranks 186 and 96 of 282 (21 and 11 under
    calibrated). ABCA4 AUROC was 0.946 / 0.989 / 0.938; off vs calibrated −0.051 [−0.136, +0.001].
  - Combining helps continuous, noisy assays (MPRA) and hurts where a decisive lab result
    disagrees with AlphaGenome. This is the per-variant trust v2 would model. It was found in
    these results, so it is a hypothesis for v2, not a finding of v1.1.

### Deviations and disclosures

- **The gene rows measure a different subset from the proxy.** The proxy's LDLR and SHH
  expectations were AUROCs over each gene's *rich* variants. The pre-registered gene rows cover all
  of the gene's labelled variants, mostly sparse and almost unchanged: for example, LDLR 0.939 /
  0.946 / 0.952.
  - On the proxy's subset, the proxy was close: LDLR 0.626 / 0.687 / 0.778 against 0.626 / 0.687 /
    0.788 expected; SHH 0.549 / 0.758 / 0.780 against 0.473 / 0.714 / 0.725.
  - The pooled rich proxy was also close: 0.929 / 0.933 against 0.931 / 0.935 for the two designs.
  - The decision does not depend on the definition: LDLR's off vs calibrated interval covers 0
    under both.
- **Circularity.** Much of the rich gain rests on SpliceVarDB variants, whose class nearly equals
  the ClinVar label. Without them, calibrated gains only +0.015 (not significant). The parts that
  do not depend on SpliceVarDB are the SHH gain and the in-scope gain.
- **Post hoc.** The two post hoc choices disclosed above (SHH MPRA, SpliceVarDB calibration) apply
  to every number here.

### Against the baselines

Added after the design results above, so these comparisons are descriptive, not pre-registered.
Baselines ignore the gap rule, so they are the same for all three designs. They are scored
leave-one-gene-out on the same labelled variants as the designs and compared with the same paired
resamples (`regvar compare ... --baselines`; tables `comparison.tsv` and `contrasts.tsv`).

| Method | In scope | Rich | Sparse | Rich w/o splicing assay | Splicing assay |
|---|---|---|---|---|---|
| v1 (strict) | 0.929 | 0.834 | 0.935 | 0.900 | 0.919 |
| **v1.1 calibrated** | **0.944** | 0.929 | 0.937 | 0.914 | 0.900 |
| v1.1 off | 0.938 | **0.933** | 0.936 | **0.934** | 0.958 |
| AlphaGenome alone (largest effect) | 0.930 | 0.886 | 0.936 | 0.838 | 0.977 |
| AVI (circular: allele-frequency labels) | 0.936 | 0.888 | 0.935 | 0.914 | 0.938 |
| CADD | 0.874 | 0.795 | 0.876 | 0.860 | 0.761 |
| Conservation (phyloP) | 0.689 | 0.678 | 0.671 | 0.827 | 0.467 |
| Logistic, no lab | 0.908 | 0.905 | 0.929 | 0.870 | 0.954 |
| LightGBM, no lab | 0.939 | 0.903 | 0.945 | 0.874 | 0.950 |
| Logistic (lab values) | 0.928 | 0.932 | 0.933 | 0.895 | 0.996 |
| LightGBM, missingness hidden (lab values) | 0.958 | 0.935 | 0.955 | 0.905 | 0.973 |
| LightGBM, missingness visible (lab values) | 0.957 | 0.877 | 0.952 | 0.802 | 0.958 |
| LightGBM, tested / not-tested flags only | 0.959 | 0.917 | 0.953 | 0.918 | 0.919 |

**The LightGBM models with lab columns score highly from testing status.**
- `lightgbm_tested_only` knows only which variants each lab tested, and it scores 0.959 in
  scope, as high as LightGBM with the measured values (0.958).
- Testing status is informative because of how labs pick variants: eQTLs exist only for common
  variants, which are mostly benign, and SpliceVarDB collects suspected splice variants.
- A one-off paired check (2,000 resamples, in scope):
  - values vs no lab: +0.019 [+0.010, +0.030];
  - flags vs no lab: +0.020 [+0.010, +0.031];
  - values vs flags: −0.001 [−0.006, +0.004].
- Hiding missingness (untested = 0) does not stop this, because real measurements are never
  exactly 0. Their accuracy is therefore not evidence of better use of the lab results.
- regvar has no testing-status feature: a lab result enters only as a measurement of the effect.

**Fair comparators: the designs match the best of them, and beat the weaker ones.**
- **In scope, calibrated vs:**
  - LightGBM without lab: +0.005 [−0.009, +0.019];
  - AlphaGenome alone: +0.014 [−0.002, +0.029];
  - AVI: +0.008 [−0.008, +0.025].
- **Calibrated beats these clearly:**
  - logistic without lab: +0.036 [+0.019, +0.054];
  - CADD: +0.070 [+0.045, +0.097];
  - conservation: +0.255.
- **Rich:** calibrated and off lead AlphaGenome alone by +0.043 [−0.015, +0.104] and +0.047
  [−0.003, +0.102]. They lead LightGBM without lab by +0.026 and +0.030; all four intervals
  cover 0.
- **Rich without splicing-assay variants** (lab-tested, mostly by MPRA or eQTL):
  - off vs AlphaGenome alone: +0.096 [+0.025, +0.179], gene [+0.003, +0.256];
  - calibrated vs AlphaGenome alone: +0.076 [−0.001, +0.158], gene [+0.003, +0.225];
  - off vs LightGBM without lab: +0.060 [−0.004, +0.129], gene [+0.003, +0.095].
  - This is the clearest sign in the data that lab results combined with AlphaGenome rank
    lab-tested variants better than AlphaGenome does alone. It rests on 78 variants in 8 genes.
- **Sparse:** all close to AlphaGenome alone (0.936). Sparse variants' evidence is mostly
  AlphaGenome.

**The flexible baselines are now reproducible.** `evidence_features` now sorts its columns.
Before, the column order varied between runs, and LightGBM breaks ties by column. Because of this,
`lightgbm_visible` reads 0.957 here against 0.955 in v1's evaluation table.

### Decision

- **Calibrated is the v1.1 headline**, as the pre-registered rule says. It is also the simpler
  design, keeps lab results first, and scores best in scope.
- **Off is reported as the sensitivity analysis.**
- **v2 is optional.** The off-vs-calibrated pattern above motivates its per-variant trust and
  would need its own pre-registration.
- **Next:** `regvar l6`, `evaluate` and `l7` for the calibrated run, for ACMG points. `evaluate`
  now includes the three new baselines by default. Done 2026-11-30; see below.

## Layer 6 and 7 (2026-11-30, fixed 2026-12-05)

### First run

`regvar l6`, `evaluate` and `l7` ran for the calibrated design (data quality OK). The evaluation
reproduces the comparison: AUROC rich 0.929, sparse 0.937, in scope 0.944. Against v1:

- **Rich variants can now get benign evidence.** v1 gave none in the rich stratum. 2,954 rich
  variants moved from indeterminate to benign supporting, mostly saturation-mutagenesis variants
  with an MPRA null result (PKLR 1,145, LDLR 611, F9 422), plus 738 SHH ZRS variants.
- **First strong pathogenic calls:** 54, in the F9 and HBB promoters / 5′UTRs plus one APC
  variant. All 13 labelled ones are pathogenic, but those labels also fitted the calibration.
- **Fewer indeterminate calls:** 9,167 → 5,996. Sparse calls barely moved.
- **The VUS ranking is stable:** 48 of the top 50 are shared with v1 (Spearman 0.998).
- **Masking:** AUROC 0.929 with lab evidence vs 0.927 without (v1: 0.834 vs 0.930). Lab evidence no
  longer hurts, but for ranking it adds nothing beyond AlphaGenome.

### Four problems, and the fixes

1. **Benign points AlphaGenome cannot justify (ZRS).**
   - The ZRS MPRA left the score because it cannot see ectopic limb expression. AlphaGenome filled
     in, but it cannot see that either.
   - 738 ZRS variants got benign supporting, including 3 of the 7 ClinVar-pathogenic ones. Within
     the ZRS the cutoff does not separate the labels: 3/7 pathogenic and 8/13 benign fall below it
     (LR ≈ 0.7).
   - **Fix:** the variants an unobservable assay tested never get benign points. Pathogenic points
     stay possible, since a large predicted effect still says something changed. The L7 flag
     `mechanism_unobservable` says why.
2. **Sparse posteriors capped at 0.475.**
   - The single full-data fit put 4.5% of the benign weight in its top component, so the LR never
     passed ~20 (e^2.98) whatever the score. Most bootstrap fits did not: their median log LR at
     score 4 was 5.35 (v1: 5.54). The full fit sat in their lowest ~8%.
   - The cap was not a worse optimum: on the calibrated data the capped fit's likelihood beats v1's
     fit (−26,952 vs −26,990). With three skew-normal components the top tail is weakly identified.
   - Points were unaffected (they use the bootstrap 5th percentile), and so were ranks (stage 2).
   - **Fix:** `posterior_from: bootstrap_median`.
3. **Points dipped at the top of the rich stratum.**
   - The six highest-scoring rich variants (all F9) got 4 and 3 points, while lower scores got 5.
     Few calibration samples lie that high, so the bootstrap fits spread out. v1 had the same
     shape (1, 2, 1).
   - **Fix:** `monotone_points`. ClinGen thresholds are one-sided (score ≥ t): a strength reached at
     some score counts for every higher score (benign: every lower score). This is evaluated over
     the calibration samples' score range, and scores beyond it get the end values. If a fit puts
     benign evidence above pathogenic evidence, the scores in between get 0.
4. **The model card did not name the design.** It now lists the run's gap rule, coded-assay
   reading, unobservable assays and calibration rules, read from the config.

All three Layer 6 rules are config switches. v1's config keeps v1's behaviour, and a test checks
this. The mixture fits do not change, so `regvar l6 --reuse-fits` applies the fixes without the
13-hour refit.

### Effect (re-run 2026-12-05)

`regvar l6 --reuse-fits`, `evaluate` and `l7` were re-run for the calibrated design (data quality
OK; code hash fa8d266b149a). The numbers match an in-memory dry run made before the re-run:

| | First run | Fixed |
|---|---|---|
| ZRS variants (1,455): benign supporting / indeterminate | 738 / 717 | 0 / 1,455 |
| Labelled pathogenic rich variants with benign points | 8 | 5 (4 LDLR, 1 F7) |
| Sparse: highest posterior | 0.475 | 0.928 |
| Sparse Brier (labelled) | 0.032 | 0.026 (v1: 0.026) |
| In-scope Brier (labelled) | 0.039 | 0.032 (v1: 0.036) |
| Rich: score for 5 points | 3.36–4.70, then 4 and 3 | 3.36 and above |
| Rich pathogenic strong / moderate | 54 / 234 | 57 / 231 |
| Rich benign supporting / indeterminate | 2,954 / 1,767 | 2,216 / 2,505 |

- Sparse posteriors now follow the observed rates across the range. Per decile of labelled
  variants (25–50 each above the first), predicted vs observed is 0.55 vs 0.56 and 0.91 vs 0.92;
  the largest gap is 0.36 vs 0.48.
- The rich Brier (0.315 → 0.265) still cannot be compared with v1: the labelled set is 66%
  pathogenic, while the prior is 4.41%.
- Sparse points are unchanged.
- **Still open, disclosed but not changed:** 4 labelled-pathogenic LDLR promoter / 5′UTR variants
  keep benign supporting from MPRA nulls. A translation effect that a transcription assay cannot
  see is possible, but it is not established, so LDLR is not listed as unobservable.

- AUROC and the VUS ranking are unchanged, as expected: the fixes touch only the posterior and
  the points.
- The masking experiment's points agreement rises from 0.834 to 0.863: the ZRS variants now get
  0 points with or without lab evidence.
- All 1,455 ZRS variants carry the `mechanism_unobservable` flag. The model card names the
  design, and the VCF's highest sparse `RV_POST` is 0.928.

## How to run

From the project folder in WSL, with the same memory cap as v1. Use these commands, not
`pixi run pipeline`: the Snakefile would rebuild Layers 0–3 inside the new run's folder.

```bash
CAP="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0"
for run in run_v1_1_calibrated run_v1_1_off; do
  pixi run regvar l4 --config configs/$run.yaml          # minutes
  $CAP pixi run regvar l5 --config configs/$run.yaml     # ~2 h (as v1)
done
pixi run regvar compare configs/run_v1.yaml configs/run_v1_1_calibrated.yaml configs/run_v1_1_off.yaml
pixi run regvar compare configs/run_v1_1_calibrated.yaml configs/run_v1_1_off.yaml
$CAP pixi run regvar compare configs/run_v1.yaml configs/run_v1_1_calibrated.yaml configs/run_v1_1_off.yaml --baselines  # ~2 min
```

L4 + L5 + compare answer the design question. For ACMG points and the full evaluation of a design,
continue with `regvar l6` (~13 h), `regvar evaluate` (fast here: model ablations and the label
shuffle are off in the v1.1 configs) and `regvar l7`. Outputs go to `data/runs/v1_1_*/` and
`data/comparisons/`.

After the 2026-12-05 Layer 6 fixes, re-run the calibrated design's last three steps. The fits are
reused, so there is no 13-hour refit:

```bash
$CAP pixi run regvar l6 --config configs/run_v1_1_calibrated.yaml --reuse-fits
$CAP pixi run regvar evaluate --config configs/run_v1_1_calibrated.yaml
$CAP pixi run regvar l7 --config configs/run_v1_1_calibrated.yaml
```
