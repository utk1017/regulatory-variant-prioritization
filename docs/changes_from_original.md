# Changes from the original framework document

This compares the original *Project Framework & Pipeline Document* (`docs/framework_original.docx`,
August 2026) with the design agreed and being built since November 2026 (`docs/design.md`).

**In one paragraph.** The research question, the eight-layer architecture and the central contribution are unchanged:
- keep measured and predicted evidence separate;
- use AlphaGenome only to fill gaps;
- fuse evidence with a Bayesian model;
- calibrate to ACMG;
- report results separately for evidence-rich and evidence-sparse variants.

What changed is *how* each layer does its job. The changes are driven by four things:
- data that did not support the original plan (e.g. HBB alone, or significant-only eQTLs);
- statistical problems (hand-made weights, an unlearnable correlation matrix, gnomAD variants assumed benign);
- biology the original model ignored (direction of effect, gene mechanism, splicing);
- new public resources and published work since August 2026.

---

## 1. What stayed the same

| Element | Original doc | Status |
|---|---|---|
| Research question | Can incomplete regulatory evidence be completed with AlphaGenome and fused into a calibrated, interpretable pathogenicity ranking, especially for evidence-sparse variants? | **Unchanged** |
| Architecture | Eight sequential, independently testable layers (L0–L7) | **Unchanged** |
| Provenance | Every evidence record tagged experimental / computational / clinical, with dataset, version, context and missingness state | **Kept, extended** (§3) |
| Missingness | Present-positive / present-null / absent; silence is never negative evidence | **Kept, made stricter** |
| AlphaGenome role | Gap-filler for missing modalities, never a blanket feature; stored as computational | **Kept** |
| Agreement check | AlphaGenome vs experiment used for validation, never to boost scores | **Kept** (also used to calibrate AlphaGenome's reliability; see L3) |
| Fusion | Bayesian latent-variable model; missing evidence marginalised, not imputed; points baseline first | **Kept, restructured** (L5) |
| Calibration | ACMG/AMP Bayesian evidence strengths, run separately for evidence-rich and evidence-sparse variants | **Kept, method upgraded** (L6) |
| Output | Posterior, evidence strength, rank, provenance icon row | **Kept, extended** (L7) |
| Research-use framing | Prioritisation aid, not a clinical diagnostic | **Unchanged** |

---

## 2. Scope decisions

| Topic | Original doc | Now | Why |
|---|---|---|---|
| Starting scope | "One disease area or gene panel", either Mendelian genes or a GWAS trait with MPRA/CRISPR coverage | **Mendelian only:** 35 gene–disease pairs (9 with Kircher saturation MPRA, 16 promoter/UTR genes, 10 splicing-dominated genes) | ClinVar "pathogenic" and ACMG calibration only make sense for Mendelian disease; complex-trait variants are risk factors, not pathogenic |
| HBB | Worked example (in the earlier implementation it was effectively the whole dataset) | **One case study within the panel** | HBB alone had 0 evidence-rich variants and only pathogenic variants in its one evidence group, so the rich-vs-sparse comparison was impossible |
| Complex-trait regions | Allowed as a starting option | **Excluded from v1.** Kircher GWAS enhancers (SORT1, TCF7L2, MYC, BCL11A, IRF4, IRF6, ZFAND3, MSMB, RET, UC88) can later be added as unlabelled data | Keeps "pathogenic" well-defined. Common variants near panel genes already supply eQTL signal |
| Mechanisms | "Regulatory" (promoters, enhancers, UTRs); deep-intronic mentioned in a case study | **"Option B":** transcription (promoters, enhancers), **splicing** (intronic variants) and mRNA level (UTRs), each with its own lab evidence and AlphaGenome completion | 759 pathogenic intronic variants are splicing defects. With splicing lab evidence they fit the framework exactly instead of contaminating the sparse group |
| Variant types | VCF, rsIDs or coordinates; indels implied | **SNVs only in v1** | Conservation, CADD, AVI and the MPRA data are per-base; avoids indel normalisation errors. Indels are a v2 extension |
| Exclusions | None specified | Positions that are coding or splice-adjacent (≤20 bp from an internal exon boundary) in *any* gene; HBG1 (benign HPFH trait); MOCS2 (5'UTR overlaps a second coding frame); SCO2 (variants are coding changes in TYMP) | Removes variants whose real mechanism is protein-coding or canonical splicing |
| 5'UTR translation | Not discussed | **Kept, reported per region class, stated as a limitation** | No lab or computational modality measures translation (uORFs, iron-responsive elements) |

---

## 3. Layer-by-layer changes

### Layer 0: variant intake

| Original | Now | Why |
|---|---|---|
| Accept VCF / rsIDs / coordinates; GRCh38; left-align | ClinVar monthly release (2026-11-01) pinned, ≥1 review star, germline, P/LP/B/LB/VUS; SNVs only; reference allele checked against GRCh38 | Reproducible, citable label set |
| VEP or SnpEff for genomic context | **Region class computed directly from MANE Select v1.5:** promoter (1 kb), 5'UTR, 3'UTR, proximal/deep intron, distal; splice-adjacent and coding excluded | One canonical transcript per gene gives every variant the same structural context; deterministic and fast; no VEP REST dependence |
| GENCODE nearest gene | Variant assigned to a panel gene when ClinVar names that gene inside the gene's window, **or** it lies in a curated distal element (e.g. ZRS → SHH) | Distal enhancers are curated, never guessed |
| ENCODE SCREEN cCRE classification | Kept (Registry V4), as an annotation | — |
| — | **New: four variant sets:** labelled, VUS, Kircher saturation set (unlabelled), gnomAD population sample (unlabelled, 300 per gene) | Stage 1 learns from unlabelled variants; Layer 6 calibration needs a population sample |
| — | **New: gene-context table:** mechanism (LoF/GoF, per gene–disease pair), inheritance, ClinGen dosage, pHaplo/pTriplo, LOEUF | Needed for direction-aware stage 2 (L5) |
| — | **New: circularity flags:** ClinVar label cites the Kircher MPRA paper, or submitter text mentions functional (PS3/BS3) or computational (PP3/BP4) evidence | A label partly based on the model's own evidence would inflate performance |

### Layer 1: evidence collection

| Modality | Original sources | Now | Why |
|---|---|---|---|
| Record format | source_type, dataset, version, tissue, missingness flag | Same, plus a **signed, allele-oriented effect** (alt vs ref), SE, sample size, p-value, PIP, power, ontology CURIE contexts with species, element ID, and **four absence reasons** | Layer 4 needs statistics, not just "hit / no hit"; stage 2 needs direction |
| GWAS | GWAS Catalog, Open Targets Genetics | **Out of scope for v1** (schema slot kept) | GWAS, like eQTL, can only test common variants and cannot reach the panel's rare pathogenic variants |
| eQTL | GTEx, eQTLGen | **eQTL Catalogue full summary statistics** (includes reprocessed GTEx); GTEx v10 as a cross-check | GTEx's API returns significant hits only, so "tested, no effect" was impossible; full statistics give real tested-nulls and power |
| MPRA | MPRAbase, MPRAVarDB, published datasets | **Kircher 2019 saturation MPRA** (all panel elements; SE recovered from p-values) and **Griesemer 2021 3'UTR MPRA** (6 cell lines, real tested-nulls) | Exact, allele-resolved, downloadable data with statistics |
| CRISPR | ENCODE-rE2G CRISPRi/flowFISH, ABC, Gasperini | ENCODE CRISPR benchmark as **element-level** "switch → gene" evidence; ENCODE-rE2G **out of scope for v1** (target genes are known; ZRS → SHH is curated); the CRISPR benchmark overlaps none of the panel's variants | CRISPR screens test elements, not single alleles; predicted links must be tagged computational |
| Chromatin context | SCREEN, Roadmap, Hi-C/HiChIP | SCREEN cCREs as annotation; Roadmap and Hi-C not used directly | Already embedded in AlphaGenome and ENCODE |
| **Conservation** | Not in the original evidence list | **Added:** phyloP 241 mammals, a computational / evolutionary channel, not a gap-filler | Strongest known signal for Mendelian non-coding variants; needed to show AlphaGenome adds something *beyond* conservation |
| **Splicing** | Not covered | **Added:** SpliceVarDB (experimental; manual download after registration) and splicing QTLs (eQTL Catalogue); AlphaGenome splicing outputs as gap-filler | Option B (§2) |
| Population | ClinVar + gnomAD (classification, AF, constraint) | gnomAD AF stored as **population** evidence that **never enters the model**; constraint moved to the gene-context table | Benign labels are partly frequency-based, so using AF would be circular |

### Layer 2: gap detection

| Original | Now | Why |
|---|---|---|
| Availability vector over GWAS / eQTL / MPRA / CRISPR | Over all modalities, each tied to its context's relevance to the disease tissue | Evidence from an irrelevant tissue is not evidence |
| Absent = never tested | **Four absence reasons:** untestable (e.g. too rare for eQTL), not covered, wrong context, query failed (a retry, never a gap) | Each reason means something different downstream |
| Vector is the sole trigger for AlphaGenome | **Three AlphaGenome queues:** gap (enters scores), reliability training (calibration only, cross-fitted by element), masking (evaluation only) | See Layer 3 |
| "Evidence-sparse" = conventional evidence (GWAS, eQTL) limited or absent | **Evidence-rich = a relevant allele-specific functional assay result** (MPRA, 3'UTR MPRA, SpliceVarDB); eQTL/GWAS never define the strata | Every labelled variant common enough for eQTL testing was benign (1,646 of 1,646), so eQTL-based strata would compare common vs rare variants, not measured vs unmeasured |

### Layer 3: AlphaGenome completion

| Original | Now | Why |
|---|---|---|
| Run only on flagged-missing modality/tissue combinations | Same for anything that **enters a score**. Also run on lab-measured variants **only to calibrate its reliability**, fitted on other elements, never boosting any score | You can't know how far to trust a prediction without comparing it with measurements; AlphaGenome may have been trained on those experiments, so agreement must never raise a score |
| Map GTEx tissue → AlphaGenome track | Every context mapped by ontology ID to an **AlphaGenome 2 condition**, with a **match quality** (exact / parent / proxy); mouse cell lines (e.g. ZRS in NIH/3T3) become human proxies; the 28 contexts without an exact condition are mapped in a reviewed table | Honest about context mismatch |
| — (the original predates AlphaGenome 2) | **AlphaGenome 2** instead of version 1; its `imputed_exploratory` tracks are never used, `imputed_supported` ones are flagged | Better cell-type resolution and effect direction (DeepMind's own figures); exploratory tracks are labelled unreliable by DeepMind itself |
| — | 1 Mb windows placed to hold the target gene (shifted for ZRS → SHH; TSS or nearest stretch for DMD); placement recorded | A centred window never contains SHH, and DMD is longer than any window |
| Score ref/alt delta on the matching output head | **Signed** scorers; expression scored for the panel gene specifically; splicing heads added; distance to TSS recorded | Direction is needed for stage 2; AlphaGenome is less reliable for distal elements |
| — | Genes acting through translation (FTL: iron-responsive element; THPO: upstream ORF) kept in the panel but out of fitting and calibration; reported as outside mechanism scope | No v1 lab modality or AlphaGenome output measures translation, so their variants would teach the model that "no effect" can be pathogenic |
| — | AlphaGenome Variant Impact (AVI) score used only as a flagged baseline | AVI was trained on allele-frequency labels, so it is circular against frequency-based benign labels |

### Layer 4: evidence quality and context weighting

| Original | Now | Why |
|---|---|---|
| Weights from tissue relevance (Uberon/CL), statistical power, and an assay-tier prior ("learnable") | **Measurement model, no hand-made weights:** each result enters with its own effect ± SE; **tested-nulls weighted by statistical power**; tissue relevance as a **mixture weight** (an irrelevant tissue counts as uninformative); AlphaGenome reliability as a function of distance, region and match quality; assay ordering as an **ordered prior tested against the data** | Hand-made numbers are not defensible; a null from a weak test should count less than one from a strong test |
| — | Disease → tissue map curated by hand (`configs/curated/disease_tissue.tsv`), reviewed by the project biologist | Automatic HPO → UBERON mapping is incomplete |

### Layer 5: integration model

| Original | Now | Why |
|---|---|---|
| One hierarchical Bayesian model: latent pathogenic state; each modality a correlated noisy observation; **free correlation matrix**; Watershed-style | **Two stages, both Bayesian** | Split below |
| — | **Stage 1, "does it disrupt the mechanism?":** latent factor model of signed F_act (element activity), F_expr (gene expression / mRNA level) and F_splice (splicing). Each evidence type is a noisy measurement of one factor; AlphaGenome outputs share a method term; missing channels contribute nothing; learned from tens of thousands of unlabelled variants | A free correlation matrix cannot be learned from a few hundred labels. Structured "biology × method" dependence is identifiable and interpretable |
| — | **Stage 2, "is that pathogenic for this gene?":** hierarchical Bayesian logistic regression on the effect **in the disease direction** (loss of function → decrease, gain of function → increase, unknown → magnitude), plus conservation, dosage sensitivity, inheritance and region class. Stage-1 uncertainty is propagated | Function is not pathogenicity: a decrease in a gain-of-function gene (e.g. ZRS / SHH) is not the disease direction |
| Points-based baseline first | **Kept** as the baseline | — |
| — | Gap rule enforced in scoring: an AlphaGenome channel enters only where the matching lab modality is absent | The original gap-filler principle, made explicit |
| — | Implementation in NumPyro, with simulation-recovery tests before real data | — |

### Layer 6: calibration

| Original | Now | Why |
|---|---|---|
| Positives: ClinVar P/LP. Negatives: ClinVar B/LB **plus allele-frequency-matched gnomAD variants** | Positives P/LP, negatives B/LB, and gnomAD variants as an **unlabelled population sample** (a mixture of pathogenic and benign), never assumed benign | Some gnomAD variants are pathogenic; treating them all as benign biases calibration |
| Local positive-predictive-value calibration (BayesQuantify) with a fixed prior | **exCALIBR** multi-sample mixture (published ClinGen-group method, MIT licence), fitted per stratum; strength is assigned only if ≥95% of 1,000 bootstraps reach it. **Prior:** planned as an estimate from the population sample per stratum; in v1 that estimate is not identifiable, so the fixed **ClinGen SVI reference prior 0.0441** (Pejaver et al. 2022) is used in both strata, with the estimate reported and 10% as a sensitivity check | The likelihood ratios come from each stratum's own fit. The population estimate failed in both strata (25 Nov 2026): the rich stratum's 34 population variants all lie in MPRA-saturated promoters and score like pathogenic ones (estimate ≈ 1); in the sparse stratum the population (73% deep intronic) scores below the benign labels (often near exons), so the label-shift assumption fails and the estimate falls to 0 |
| Calibration run separately for evidence-rich and evidence-sparse variants | Same, with a **minimum-n rule**: a group without enough of both labels is reported "not evaluable" | Avoids reporting strengths that can't be supported |
| — | **Masking experiment:** hide lab evidence on evidence-rich variants, let AlphaGenome fill in, compare | The cleanest measure of the gain from AlphaGenome completion (original objective 6) on identical variants |

### Layer 7: interpretable output

| Original | Now |
|---|---|
| Calibrated posterior and evidence strength | Two answers shown separately: (1) does it disrupt the mechanism (signed effect + uncertainty); (2) pathogenicity (posterior + uncertainty + stratum-calibrated ACMG strength) |
| Rank in the candidate set | Rank **with uncertainty** (probability of being in the top k) |
| Provenance icon row | Extended icons: observed / tested-null (with power) / computed (with match quality) / untestable / not covered / wrong context / conservation, plus an **evidence ledger** (how many ACMG points each source contributed; measured vs computed share) |
| — | Warning flags (possible label circularity, mouse-cell evidence, unreliable distal prediction) |
| — | Formats: Parquet/TSV, per-variant JSON, VCF, HTML report, model card. Optional "most informative next assay" (undecided) |

---

## 4. Evaluation plan

| Original | Now | Why |
|---|---|---|
| Baselines: CADD, regBase, Watershed (where applicable), AlphaGenome alone | CADD v1.7, regBase (GRCh37 via liftover), AlphaGenome alone, **conservation alone**, AVI (flagged: allele-frequency-trained), **regularised logistic regression**, **LightGBM run twice** (missingness visible vs hidden). Watershed only where RNA-seq outlier data exist | LightGBM with visible missingness shows the "evidence-rich = common = benign" shortcut experimentally |
| AUROC / AUPRC, aggregate and stratified | Same, **per stratum first**, with bootstrap CIs, plus calibration metrics (reliability curves, Brier score) | Calibration is the point of the project |
| Splits: not specified | **Leave-one-gene-out** and a **temporal ClinVar hold-out** | Prevents gene-level leakage (circularity "type 2") |
| Ablations: without AlphaGenome; independence vs correlation matrix; without weighting | Without AlphaGenome (**conservation kept**); without conservation; without direction; without power weighting; without relevance weighting; fixed 10% prior | Matches the new model's parts |
| — | Comparison against the original Layer 5 model: **dropped** (user decision, to keep the code clean) | — |
| Robustness: alternative negative-set definitions | Circularity exclusions (MPRA-cited, PP3-like); label shuffle; population sample as a mixture | — |
| Case studies: a GWAS locus without eQTL colocalisation; a rare-disease case solved by a deep-intronic or promoter variant | HBB promoter (β-thalassaemia); LDLR promoter (familial hypercholesterolaemia); one evidence-sparse VUS walked through in depth | Mendelian-only scope |

---

## 5. Roadmap

| Original | Now |
|---|---|
| 12–14 weeks, phased, one panel first | Same timescale in **8 build phases**, each ending in a check. The key **go/no-go gate** at the end of phase 1 (Layer 0) requires enough pathogenic and benign labels in both the evidence-rich and evidence-sparse groups across ≥20 genes, otherwise the panel is widened before any modelling |

---

## 6. Software and engineering

| Original / earlier code | Now | Why |
|---|---|---|
| Layers 0–2 Python package plus a Colab notebook with its own copy of the pipeline; single gene; REST calls per variant; tests that wrote into real outputs | **Clean rewrite.** Only the agreed rules were carried over, as tested functions | The old code couldn't reproduce its own results and didn't scale to a panel |
| conda `environment.yml` | **pixi** with a lockfile, running in WSL2 Ubuntu (moved to D:) | Exact, reproducible environment |
| pandas | **Polars + DuckDB + Parquet**; table checks with pandera | Scales to hundreds of thousands of rows within a small memory budget |
| Per-variant gnomAD / VEP / GTEx web calls | Bulk, hash-pinned downloads (`configs/sources.yaml` + `sources.lock.json`) and region-only remote queries | Reproducibility and rate limits |
| Ad-hoc runs | **Snakemake** pipeline calling a `regvar` command per step; every output has a manifest (code hash, config hash, input hashes) | Traceability |
| Network calls anywhere | Network only in `fetch` / `fetch-regions` (and AlphaGenome in Layer 3); tests block the network | Deterministic, offline analysis |
| — | NumPyro (Layer 5), exCALIBR (Layer 6), LightGBM / scikit-learn (baselines) | — |

---

## 7. Open items

- **SpliceVarDB:** needs your academic registration (its server was down on 22 Nov 2026). The slot is ready: save the hg38 download as `data/raw/splicevardb/manual/splicevardb_hg38.tsv`. Without it, splicing lab evidence is limited to splicing QTLs, which cover common variants only.
- **`disease_tissue.tsv`:** drafted from ontology IDs verified with EBI OLS and reviewed (84 rows, 34 diseases).
- **Splicing QTLs:** eQTL Catalogue release 8 publishes full summary statistics only for gene expression; every splicing quantification has filtered statistics only. Those cannot show that a variant was tested, so the sQTL channel is empty and splicing lab evidence depends on SpliceVarDB.
- **X-linked genes:** gnomAD v4.1 constraint and pHaplo/pTriplo cover autosomes only. The seven X-linked panel genes rely on ClinGen dosage curation and inheritance.
- **Go/no-go label gate:** computed once the gnomAD population sample has been fetched.
- **Layer 7 "most informative next assay" feature:** undecided.

---

## 6. Implementation choices made while building Layers 4–7 (2026-11-23)

These follow the agreed design; they record how it was realised.

| Item | Choice | Why |
|---|---|---|
| Griesemer training variants | Placed in their MANE Select 3'UTR to get a target gene; scored by AlphaGenome in their measured cell lines; never scored or calibrated | Stage 1 needs a target gene for the RNA-seq prediction |
| exCALIBR | Used through its `Fit` / `thresholds_from_prior` building blocks (it is a research pipeline, not a library), pinned to a commit; bootstraps run in parallel | Same method, usable from Python |
| AVI baseline | Queried from the AlphaGenome Atlas API | No stable download location |
| Temporal hold-out | A later ClinVar release placed manually | The next monthly release did not exist yet |
| Element-level CRISPR | Carried in Layer 4 but not used by stage 1 | No CRISPR result overlaps the panel in v1 |
| SpliceVarDB source | The UCSC Genome Browser copy (`SVDB.bb`, Nov 2024, converted by the SpliceVarDB authors) instead of the registration-only download; splice-altering = positive (effect 1), low-frequency = positive (0.5), normal = tested-null (0), conflicting = not used; splicing-assay words added to the circularity search (template sentences that only list possible criteria, e.g. "based on a combination of the following: ..., RNA analysis, ...", are ignored) | The SpliceVarDB site was down; same data. Labels of intronic variants often rest on the same RNA / minigene experiments |

## 8. v1.1 gap-rule design variants (2026-11-28)

v1's results showed that the rule "AlphaGenome only fills gaps" cost accuracy on evidence-rich
variants. It was not a weakness of AlphaGenome:
- SpliceVarDB's codes entered on the wrong scale;
- the ZRS MPRA cannot see the ZRS disease mechanism.

v1 stays as reported. Two variants are added as configuration switches, with a comparison
pre-registered before they are run. See [`v1_1_designs.md`](v1_1_designs.md).

| Item | v1 | v1.1 | Why |
|---|---|---|---|
| AlphaGenome where lab evidence exists | Never in the score | Unchanged (calibrated design), or combined by stage 1 (off design) | Tests "replace" against "combine" on the same data |
| Coded lab results (SpliceVarDB) | A noisy reading of the splicing effect (1 / 0.5 / 0) | Regression calibration: the mean AlphaGenome-only effect of same-code variants in other genes | The fixed SE plus the population prior shrank "splice-altering" to ~1.6, against ~2.5 for AlphaGenome |
| Assays that cannot observe the mechanism | Scored like any lab result | Listed in `unobservable_assays.tsv` (SHH / MPRA): kept for fitting, out of the score, AlphaGenome fills in | An activity assay in one cell line cannot show ectopic expression; disclosed as post hoc |
| Re-using data across runs | One run = all layers | `upstream_run` reuses another run's Layers 0–3 | Same variants, evidence and AlphaGenome calls for every design |
| Learned baselines | Logistic and LightGBM with lab columns (missingness visible or hidden) | Also without lab columns, and LightGBM with tested / not-tested flags only | A model that knows only who was tested scores as high as one with the measured values (0.959 vs 0.958 in scope), so the old LightGBM numbers measure testing status |
| Baseline feature order | Varied between runs | Sorted | LightGBM breaks ties by column order, so its results were not exactly reproducible |
| Benign points where no source sees the mechanism | Allowed | Withheld for the variants an unobservable assay tested (2026-12-05) | AlphaGenome cannot see ectopic limb expression either; 3 of the 7 pathogenic ZRS variants had benign points |
| Calibrated posterior (`RV_POST`) | From the single full-data mixture fit | Median over the bootstrap fits (`calibration.posterior_from`, 2026-12-05) | One full fit capped the sparse LR at ~20, so no posterior passed 0.475 |
| Points against the score | The 95% rule at each score | Never fall as the score rises (`calibration.monotone_points`, 2026-12-05) | Few samples at the top made rich points fall 5 → 4 → 3; ClinGen thresholds are one-sided |
| Model card | Fixed description | Names the run's design, read from its config | The first v1.1 card did not say which design produced it |

Results (2026-11-29): calibrated is the v1.1 headline (in scope 0.944, rich 0.929, against v1's
0.929 and 0.834). Off ties with it (rich 0.933), so by the pre-registered rule v2 is optional.
Details, disclosures and the comparison with the baselines are in
[`v1_1_designs.md`](v1_1_designs.md#results-2026-11-29).
