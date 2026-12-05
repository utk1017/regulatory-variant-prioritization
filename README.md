# regvar

Provenance-aware, calibrated prioritisation of non-coding variants in Mendelian disease genes.

regvar collects lab evidence for each variant: saturation MPRA, 3′UTR MPRA, splicing assays
(SpliceVarDB), eQTLs, and phyloP conservation. For every source it records whether the variant
was tested with an effect, tested with no effect, or not tested (and why). AlphaGenome
predictions fill only the genuine gaps and stay labelled as computed.

The evidence is fused by a two-stage Bayesian model:

1. Does the variant disrupt the mechanism (element activity, gene expression, splicing)?
2. Given that, is it pathogenic for this gene (in the gene's disease direction)?

The result is calibrated to ACMG/AMP evidence points, separately for evidence-rich and
evidence-sparse variants, and every call comes with an evidence ledger, provenance icons and
warning flags.

**Research use only. Not a clinical classification tool.** AlphaGenome and CADD are used under
their non-commercial terms.

## Status

The current release is **v1.1** (git tag `v1.1`, config `configs/run_v1_1_calibrated.yaml`).
v1 (tag `v1.0`, `configs/run_v1.yaml`) is kept as the reported baseline.

Both versions ran on 35 gene–disease pairs and 26,768 non-coding SNVs (ClinVar 2026-11, GRCh38).
In scope there are 334 pathogenic and 4,419 benign labels. Of these, 81 pathogenic and 41 benign
are *evidence-rich*: a relevant functional assay (MPRA, 3′UTR MPRA or SpliceVarDB) tested them.

## Results

AUROC, leave-one-gene-out (no gene's labels are seen when scoring it), with 95% bootstrap
intervals for regvar:

| Method | In scope | Evidence-rich | Evidence-sparse |
|---|---|---|---|
| **regvar v1.1** | **0.944** (0.927–0.959) | **0.929** (0.879–0.969) | **0.937** (0.914–0.956) |
| regvar v1 | 0.929 (0.912–0.945) | 0.834 (0.758–0.899) | 0.935 (0.912–0.954) |
| LightGBM, same evidence without lab columns | 0.939 | 0.903 | 0.945 |
| AVI (AlphaGenome Atlas; trained on allele frequency, so circular) | 0.936 | 0.888 | 0.935 |
| AlphaGenome alone | 0.930 | 0.886 | 0.936 |
| Logistic regression, all evidence | 0.928 | 0.932 | 0.933 |
| CADD v1.7 | 0.874 | 0.795 | 0.876 |
| ACMG-style points | 0.728 | 0.875 | 0.663 |
| Conservation (phyloP) | 0.689 | 0.678 | 0.671 |
| LightGBM, all evidence (testing-status shortcut, see below) | 0.958 | 0.935 | 0.955 |

What the results show:

- **AlphaGenome does most of the work.**
  - v1 matched AlphaGenome alone (in scope 0.929 vs 0.930).
  - v1.1 is level with it and with the lab-free LightGBM. The paired differences are +0.014
    (−0.002 to +0.029) and +0.005 (−0.009 to +0.019).
  - It is clearly above CADD (+0.070).
- **v1's drop on evidence-rich variants came from its gap rule.**
  - v1 let any lab result replace AlphaGenome's prediction. SpliceVarDB's coded classes entered on
    the wrong scale, and the SHH ZRS MPRA cannot see the ZRS disease mechanism (ectopic limb
    expression). Hiding all lab evidence raised v1's evidence-rich AUROC from 0.834 to 0.930.
  - v1.1 keeps the rule but repairs the lab side. Coded results are read on the model's scale
    (regression calibration), and the ZRS MPRA is treated as unable to observe the mechanism.
  - Evidence-rich AUROC rose by +0.095 (+0.044 to +0.154), though the gene-level interval
    (−0.004 to +0.203) includes zero.
  - Combining lab and AlphaGenome instead (the "off" design) scores the same (+0.004, −0.042 to
    +0.048). By the rule fixed before the refits, the simpler calibrated design is the release.
- **Most of that gain is on SpliceVarDB variants.** Their class nearly equals their ClinVar label
  (splice-altering 36 pathogenic / 1 benign), probably because ClinVar used the same RNA evidence.
  Without them, the evidence-rich gain is +0.015 (0.900 → 0.914).
- **Lab evidence changes the calls, not the ranking.** In v1.1, hiding lab evidence moves
  evidence-rich AUROC by only 0.002 (0.929 vs 0.927). It does change the ACMG points of 14% of
  evidence-rich variants.
- **The best flexible model wins only through a shortcut.**
  - LightGBM given all the evidence scores 0.958. Given only *which* labs tested each variant (no
    measured values), it scores 0.959: it learns who was tested, which tracks how variants were
    labelled.
  - Without lab columns it scores 0.939, level with regvar.
- **Calibration.**
  - The share of pathogenic variants in the population sample cannot be estimated here. The
    estimates are implausible: about 1 (v1) or 0.69 (v1.1) in the evidence-rich stratum, and
    about 0 in the sparse one. So ACMG points use ClinGen's reference prior (4.41%).
  - In the sparse stratum, calibrated probabilities track observed rates (Brier 0.026).
  - v1.1 gives the first strong pathogenic calls (57, in the F9 and HBB promoters / 5′UTRs plus
    one APC variant) and benign evidence in the evidence-rich stratum, which v1 never gave.
  - Variants whose disease mechanism no source can observe (the 1,455 ZRS variants) get no benign
    points.
- **Limitations.**
  - The evidence-rich set is small (81 / 41 labels in 16 genes).
  - ClinVar non-coding labels are not a random sample, and some rest on the same evidence the
    model uses. These labels are flagged, and robustness checks exclude them (in scope 0.931
    without any flagged label).
  - There is no temporal hold-out yet.

Documents:

- [`docs/design.md`](docs/design.md): the agreed design of every layer (source of truth).
- [`docs/v1_1_designs.md`](docs/v1_1_designs.md): v1.1. It covers what failed in v1, the three
  designs, the comparison fixed before running them, the results, the comparison with the
  baselines, and the Layer 6 fixes.
- [`docs/changes_from_original.md`](docs/changes_from_original.md): what changed from the
  original framework document ([`docs/framework_original.docx`](docs/framework_original.docx))
  and why.
- [`docs/regvar_v1_technical_report.pdf`](docs/regvar_v1_technical_report.pdf): biology, model,
  mathematics, code, evaluation and results of v1.

### Versions

Each version is a config file run by the same code, and each release is a git tag. A new
behaviour enters as a config switch whose default keeps the old behaviour, so `run_v1.yaml` still
reproduces v1 (a test checks this). Every run writes to its own `data/runs/<run_id>/`, with
manifests recording the code, config and input hashes.

| Version | Tag | Config | Gap rule | Notes |
|---|---|---|---|---|
| v1 | `v1.0` | `configs/run_v1.yaml` | strict | Baseline as first reported |
| v1.1 | `v1.1` | `configs/run_v1_1_calibrated.yaml` | strict, lab side calibrated | Release |
| v1.1 off | `v1.1` | `configs/run_v1_1_off.yaml` | off (lab and AlphaGenome combined) | Sensitivity analysis |

## Setup

Linux only; on Windows use WSL2. The environment is managed by [pixi](https://pixi.sh).

```bash
pixi install          # exact environment from pixi.lock
pixi run test         # fast offline test suite (network blocked)
pixi run lint         # ruff
pixi run typecheck    # mypy --strict
pixi run dag          # dry run of the pipeline DAG
pixi run test-all     # also the slow simulation-recovery tests
```

### AlphaGenome credentials

Put your key in the environment, or in a git-ignored `.env` file:

```bash
export ALPHAGENOME_API_KEY=...
```

It is never logged or written to outputs (`regvar.manifest` refuses to write it).

## Running the pipeline

`pixi run pipeline` runs everything through Snakemake. To run step by step, from the project
folder (heavy steps inside a memory cap, so a runaway step is killed alone):

```bash
CAP="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0"
pixi run regvar fetch <source>            # pinned downloads (network); see configs/sources.yaml
pixi run regvar fetch-regions <source>    # region-only queries: reference, gnomad, phylop, eqtl_catalogue, cadd, avi
pixi run regvar l0 panel
pixi run regvar l0 variants
pixi run regvar l1
pixi run regvar l2
pixi run regvar l3 all                    # AlphaGenome (network); cached and resumable
pixi run regvar l4
$CAP pixi run regvar l5                   # stage 1 (5 folds x 3 restarts) + 34 NUTS fits; ~2 h
$CAP pixi run regvar l6                   # 2 x 1,000 bootstrap mixture fits; ~13 h on 12 cores
$CAP pixi run regvar evaluate             # baselines, ablations, label shuffle; ~5.5 h
$CAP pixi run regvar l7                   # tables, VCF, JSON, HTML report, ledger; ~15 min
```

Times are from an 18-thread laptop. Every command takes `--config` (default
`configs/run_v1.yaml`). Notes:

- `regvar l6 --reuse-fits` recomputes priors, points and the masking experiment from the saved
  mixture fits in minutes; it refuses if the scores or fit settings changed.
- `regvar evaluate` runs each refit in its own process and saves it when done; if it stops, run
  it again and it continues from the refit that was interrupted.
- `configs/run_trial.yaml` (run id `trial`) runs Layers 5–7 and the evaluation with short fits
  for smoke-testing code changes. Copy Layers 0–4 of v1 into `data/runs/trial/` first. Its
  numbers are not results.

### Reproducing v1.1

The v1.1 configs read Layers 0–3 from v1 (`upstream_run: v1`), so run v1's Layers 0–3 first.
Then:

```bash
for run in run_v1_1_calibrated run_v1_1_off; do
  pixi run regvar l4 --config configs/$run.yaml
  $CAP pixi run regvar l5 --config configs/$run.yaml
done
$CAP pixi run regvar l6 --config configs/run_v1_1_calibrated.yaml        # ~13 h
$CAP pixi run regvar evaluate --config configs/run_v1_1_calibrated.yaml  # minutes: no refits in v1.1
$CAP pixi run regvar l7 --config configs/run_v1_1_calibrated.yaml
$CAP pixi run regvar compare configs/run_v1.yaml configs/run_v1_1_calibrated.yaml \
  configs/run_v1_1_off.yaml --baselines                                  # paired comparison
```

Use these commands rather than `pixi run pipeline`: the Snakefile would rebuild Layers 0–3 inside
the v1.1 run folders. If only Layer 6's rules change, `l6 --reuse-fits` avoids the 13-hour refit.

### Not done yet

- **Temporal hold-out:** place a later ClinVar release with `regvar fetch clinvar_holdout` and
  set `clinvar.holdout_release`. Until then the evaluation skips it and says so.
- **regBase baseline:** needs its tabix URL in `configs/sources.yaml` and its column layout in
  `regvar.sources.baselines.REGBASE`. Until then it is skipped.

## Outputs

Each step writes to `data/runs/<run_id>/<layer>/` with a `manifest.json` (code hash, config
hash, input hashes, data quality). The final outputs are in `l7/`:

- `variants.parquet` / `variants.tsv`: one row per variant and gene;
- `variants.jsonl`: per-variant records with provenance and ledger;
- `regvar_<run_id>.vcf`: results as VCF INFO fields;
- `report/`: static HTML report and model card (the card names the run's design);
- `ledger.parquet`: leave-one-modality-out contribution to the ACMG points.

The evaluation tables are in `evaluate/` (`metrics.tsv`, `summary.json`). `regvar compare` writes
paired comparisons of runs (and baselines) to `data/comparisons/<runs>/` (`comparison.tsv`,
`contrasts.tsv`).

## Layout

```
configs/      run configs, data-source registry (sources.yaml + lock), curated tables
src/regvar/   library: one package per layer, sources, evaluation, and the CLI
Snakefile     pipeline DAG (one CLI call per rule)
tests/        unit, rule and statistical (simulation-recovery) tests
docs/         design, changes from the original framework, technical report
data/         git-ignored: raw downloads, run outputs, AlphaGenome cache
```

## Licence

See [`LICENSE`](LICENSE).
