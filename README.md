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

Version 1 is complete: Layers 0–7 and the evaluation were run in November 2026 on 35
gene–disease pairs and 26,768 non-coding SNVs (ClinVar 2026-11, GRCh38).

| Method (leave-one-gene-out, in-scope labels) | AUROC |
|---|---|
| LightGBM on the same evidence | 0.958 |
| AlphaGenome alone | 0.930 |
| **regvar** | **0.929** |
| CADD v1.7 | 0.874 |
| ACMG-style points | 0.724 |
| Conservation (phyloP) | 0.689 |

Documents:

- [`docs/design.md`](docs/design.md): the agreed design of every layer (source of truth).
- [`docs/changes_from_original.md`](docs/changes_from_original.md): what changed from the
  original framework document ([`docs/framework_original.docx`](docs/framework_original.docx))
  and why.
- [`docs/regvar_v1_technical_report.pdf`](docs/regvar_v1_technical_report.pdf): biology, model,
  mathematics, code, evaluation and results of v1.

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

v1.1 design variants: `configs/run_v1_1_calibrated.yaml` and `configs/run_v1_1_off.yaml` reuse
v1's Layers 0–3. Run `regvar l4` and `regvar l5` with each, then `regvar compare` (add
`--baselines` to compare against AlphaGenome, CADD, LightGBM and the rest on the same variants).
Results: calibrated is the v1.1 headline; see [`docs/v1_1_designs.md`](docs/v1_1_designs.md).
Layer 6 fixes (2026-12-05): no benign points where no source can see the mechanism, posterior
from the bootstrap median, monotone points. The calibrated run's `l6 --reuse-fits`, `evaluate`
and `l7` were re-run with them; after a change to Layer 6 rules only, `--reuse-fits` avoids the
13-hour refit.

Not done in v1:

- **Temporal hold-out:** place a later ClinVar release with `regvar fetch clinvar_holdout` and
  set `clinvar.holdout_release`; until then the evaluation skips it and says so.
- **regBase baseline:** needs its tabix URL in `configs/sources.yaml` and its column layout in
  `regvar.sources.baselines.REGBASE`; until then it is skipped.

## Outputs

Each step writes to `data/runs/<run_id>/<layer>/` with a `manifest.json` (code hash, config
hash, input hashes, data quality). The final outputs are in `l7/`:

- `variants.parquet` / `variants.tsv`: one row per variant and gene;
- `variants.jsonl`: per-variant records with provenance and ledger;
- `regvar_v1.vcf`: results as VCF INFO fields;
- `report/`: static HTML report and model card;
- `ledger.parquet`: leave-one-modality-out contribution to the ACMG points.

The evaluation tables are in `evaluate/` (`metrics.tsv`, `summary.json`).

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
