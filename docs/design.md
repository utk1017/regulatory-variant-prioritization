# Design

This is the reference for what each layer must do and why.

It implements the original framework document:
- provenance-aware fusion of regulatory evidence;
- AlphaGenome as a gap-filler;
- Bayesian fusion;
- ACMG calibration;
- evaluation stratified by evidence availability.

The details below were agreed in November 2026. [`changes_from_original.md`](changes_from_original.md) lists everything that changed from the original document, and why.

**Scope decision ("option B", 22 Nov 2026).** The variants in scope are non-coding SNVs acting through:
- transcription (promoters, enhancers);
- splicing (intronic variants);
- mRNA level (UTRs).

Each mechanism has its own lab evidence, which AlphaGenome completes where it is missing.

**Exclusions:**
- Splice-adjacent positions (within 20 bp of an internal exon boundary) are left to protein-truncation rules.
- Any position that is coding or splice-adjacent in any gene's MANE transcript is excluded. This removes coding changes in neighbouring genes.
- 5'UTR translation effects (uORFs, iron-responsive elements) have no matching lab or computational modality. They stay in, reported per region class, as a stated limitation.

## Research question

Can incomplete regulatory evidence for non-coding variants be completed with sequence-model
(AlphaGenome) predictions, and fused into a calibrated, interpretable pathogenicity ranking?

The key result is performance on **evidence-sparse** variants, measured on top of conservation.

## Layers

| Layer | What it does |
|---|---|
| **L0 Intake** | **Panel:** Mendelian-only, 20–40 gene–disease pairs. The core is the Kircher saturation-MPRA Mendelian regions (F9, LDLR, HBB, HBG1, PKLR, HNF4A, GP1BB, TERT, ZRS). The rest are ClinGen definitive/strong genes with ClinVar non-coding P/LP variants and a known Gene2Phenotype mechanism. **Variant sets:** labelled (ClinVar P/LP and B/LB, ≥1★, germline); population (gnomAD sample, unlabelled); saturation (all Kircher SNVs in panel regions, unlabelled); VUS. **Per variant:** region class from MANE Select, distance to TSS, circularity flags. **Gene context:** mechanism, inheritance, dosage sensitivity, constraint, curated disease tissue, expression. SNVs only in v1 |
| **L1 Evidence** | One `EvidenceRecord` per variant × modality × channel × context. Effects are signed and oriented alt vs ref, with SE, n, p-value and power inputs. Contexts are ontology CURIEs with species. Status is `observed_positive`, `tested_null` or `absent` (+ reason). **Lab modalities by mechanism:** transcription: Kircher MPRA, eQTL (eQTL Catalogue full statistics), CRISPRi (element-level); splicing: SpliceVarDB (UCSC Genome Browser copy of the Nov 2024 release) and sQTL (empty: eQTL Catalogue release 8 publishes no full statistics for splicing); mRNA level: Griesemer 3'UTR MPRA, eQTL. Computational: phyloP. **Out of scope for v1:** ENCODE-rE2G and GWAS (schema slots kept) |
| **Scope** | FTL and THPO act through translation (IRE, uORF), which no v1 modality or AlphaGenome output measures: they stay in the panel but are kept out of fitting and calibration and reported separately as outside mechanism scope |
| **L2 Gaps** | Availability per variant and modality. Absence reasons: untestable, not covered, wrong context, query failed (retry, never a gap). **Three AlphaGenome queues:** gap (enters scores), reliability training (calibration only, cross-fitted by element), masking (evaluation only). **Evidence-rich** = a relevant result from an allele-specific functional assay (MPRA, 3'UTR MPRA, SpliceVarDB), otherwise evidence-sparse. QTLs are model evidence but never decide the stratum: they can only test common variants, which are benign-labelled largely because they are common |
| **L3 AlphaGenome** | **AlphaGenome 2** (SDK `models.v2`, all-folds ensemble, 1 Mb). One call per variant x gene x condition returns local activity (DNase / ATAC / CAGE, 501 bp centre mask, signed), target-gene RNA-seq LFC (signed), polyadenylation and splicing (unsigned). **Requests:** every variant in each of its gene's disease contexts (primary first, then secondary), plus the contexts of its own lab results (calibration only). **Contexts -> conditions:** exact ontology term, else the curated `alphagenome_conditions.tsv` (cell type within tissue, nearest available term, or none), with a match quality. **Tracks:** `imputed_exploratory` tracks are never used; `imputed_supported` ones are flagged. Splicing tracks are observed in only ~227 conditions, so genes without usable splicing tracks fall back to the nearest tissue with them (ontology walk), else their most-expressing GTEx tissue (proxy). **Windows:** centred on the variant; shifted to hold a distal gene (ZRS -> SHH); for genes longer than the window (DMD) the TSS or the nearest stretch of gene. Window coverage, offset, imputation and track spread are kept as reliability covariates. Cached per call, resumable. **Agreement with lab data never boosts a score** (AlphaGenome may have been trained on those experiments) |
| **L4 Measurement** | (`regvar.l4_measurement`) No hand-made weights. Each record becomes likelihood inputs: effect ± SE; tested-nulls weighted by statistical power; tissue relevance as a mixture weight (irrelevant counts as uninformative); AlphaGenome reliability covariates (distance, region, match quality); assay ordering as an ordered prior, tested against the data |
| **L5 Model** | **Points baseline.** **Stage 1:** latent factor model of signed F_act (element activity) and F_expr (target-gene expression / mRNA level), plus unsigned F_splice (splicing disruption); channels are noisy measurements, and AlphaGenome channels share a method term; missing channels contribute nothing. **Stage 2:** hierarchical Bayesian logistic regression on the effect in the disease direction (LoF → decrease, GoF → increase, unknown → magnitude), conservation, dosage, inheritance and region, with stage-1 uncertainty propagated. AlphaGenome enters a variant's score only where the matching lab modality is absent |
| **L6 Calibration** | exCALIBR multi-sample mixture over P / B / population samples, run per stratum. Prior: the ClinGen SVI reference 0.0441, because the population-sample estimate is not identifiable in v1 (it is still reported). Output is ACMG points with a bootstrap 95% rule; a stratum with too few labels is "not evaluable". Plus the masking experiment |
| **L7 Output** | Two answers shown separately: (1) effect with uncertainty; (2) pathogenicity with uncertainty, and the stratum-calibrated strength. Evidence ledger: leave-one-channel-out ACMG points, and the measured vs computed share. Provenance icons, rank uncertainty, warning flags. **Formats:** Parquet/TSV, JSON, VCF, HTML report, model card |
| **Evaluation** | **Splits:** leave-one-gene-out, temporal ClinVar hold-out. **Metrics:** per stratum first. **Baselines:** CADD, regBase, AVI (flagged), AlphaGenome alone, conservation alone, logistic regression, LightGBM with missingness visible vs hidden. **Ablations** and **robustness** checks (circularity exclusions, label shuffle) |

## v1.1 design variants (28 Nov 2026)

v1 above is frozen. [`v1_1_designs.md`](v1_1_designs.md) adds two variants of the L5 gap rule,
built as configuration switches and run on v1's Layers 0–3 (`upstream_run: v1`). It also holds
the comparison, pre-registered before the refits.

- **Calibrated:** the gap rule kept. Coded lab results (SpliceVarDB) are regression-calibrated
  onto the model's scale, using AlphaGenome-only effects of other genes' variants as the ruler.
  A lab assay curated as unable to observe the disease mechanism (the ZRS MPRA) counts as a gap.
- **Off:** the same, but every AlphaGenome record enters the score and stage 1 weighs it against
  the lab.

`regvar compare` reports paired-bootstrap AUROC differences between runs.

## Non-negotiable rules (enforced in `regvar.rules` and tests)

- `tested_null` only with evidence the variant was tested; "not in source" is `absent` + reason.
- `query_failed` is a retry, never an evidence gap. Steps refuse DEGRADED or synthetic inputs
  unless explicitly allowed.
- A record's source type is fixed by its modality:
  - AlphaGenome output is always computational;
  - allele frequency is population data and never a model input.
- Allele frequency never enters the score: benign reference labels are partly frequency-based,
  so using it would be circular.

## Software principles

- **Network access only in the `fetch` and `fetch-regions` steps,** and the AlphaGenome calls in L3. Everything else is offline and deterministic.
- **Pure library functions;** the CLI does the I/O, and Snakemake does the wiring.
- **One schema** (`regvar.schema`), **one rule set** (`regvar.rules`), **one config model** (`regvar.config`), **one data layout** (`regvar.paths`).
- **Everything is versioned:**
  - sources pinned in `configs/sources.yaml`;
  - every step writes a manifest (`regvar.manifest`).

## Implementation notes (Layers 4–7)

- **L4:** each channel group is put on one rank scale: y = sign(effect) x the normal score of
  |effect|'s rank within the group (zero stays "no effect", order kept; lab SEs go through the
  map's local slope). Raw scales are arbitrary and extremely heavy-tailed (AlphaGenome kurtosis
  60-1,150); divided by a root-mean-square (the first v1 design) they made stage 1 unstable.
  Groups with under 20 distinct values (SpliceVarDB's 0 / 0.5 / 1) are divided by their
  root-mean-square effect. Tested-nulls carry the power of a two-sided z-test to detect the modality's smallest
  meaningful effect (`measurement.min_effect`); relevance levels are primary (or context-free),
  secondary and none. The Griesemer 3'UTR MPRA variants outside the panel are stage-1 training
  rows (their cell lines count as primary context) and are never scored.
- **L5 stage 1:** SVI (global parameters: independent normals started at the prior median;
  each variant's six local values: one joint normal with full covariance, since a factorised
  guide pins the activity-expression correlation to 0 or +-1 and the AlphaGenome method scale
  to 0; Adam step size decays 0.01 → 0.001; best of 3 restarts by final loss), cross-fitted
  over 5 gene folds: global parameters are learned
  without the fold's genes, then each variant's effects are inferred from the records allowed into
  its own score. Relevance mixture weights have Beta priors (primary 9:1, secondary 5:5, none 1:9)
  and are learned. AlphaGenome noise depends on distance, offset, match quality, imputation,
  window coverage and region. Track spread is not a covariate: it grows with the effect itself
  (rank correlation 0.6-0.9), so it let the model call every large prediction noise.
- **L5 stage 2:** NUTS; leave-one-gene-out for every labelled gene, the all-genes fit for the rest
  (and for the temporal hold-out). Fitted parameters are saved, so the masking experiment and the
  evidence ledger re-score variants without refitting.
- **L6:** exCALIBR's `Fit` with 3 skew-normal components and 8 restarts per fit; a fixed prior of
  0.0441 (`calibration.prior_override`, the ClinGen SVI reference of Pejaver et al. 2022). The EM
  estimate from the population sample is reported but not used: in v1 it goes to 1 in the rich
  stratum (34 population variants, all in MPRA-saturated promoters) and to 0 in the sparse one
  (population variants score below the benign labels, so the label-shift assumption fails).
  Tavtigian thresholds; points are kept only if the 5th percentile of 1,000 bootstrap fits
  reaches them; fewer than 20 labels of a class makes a stratum "not evaluable".
  `regvar l6 --reuse-fits` redoes priors, points and masking from the saved fits (minutes), and
  refuses if the scores or fit settings changed.
- **Evaluation:** AUROC / AUPRC with bootstrap CIs and Brier per group (rich, sparse, all in
  scope, out of scope); baselines that cannot score a variant are counted, not rewarded.
  Each refit (model ablations, label shuffle) runs in a fresh process and is saved with the
  inputs, settings and model code it came from: memory left by one refit cannot pile onto the
  next (v1's first run was killed at its 3 GB cap in the second ablation), and a re-run reuses
  every saved refit that still matches.
- **L7:** the ledger leaves out one modality at a time (and sets conservation to its training
  mean) for the VUS and the case studies.
