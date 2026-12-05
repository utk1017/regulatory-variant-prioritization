"""Compare model designs run on the same data (v1.1): paired bootstrap of AUROC differences.

The runs must score the same labelled variants with the same strata: the same Layer 0-3 data
(``upstream_run``) and the same seed, hence the same gene folds and leave-one-gene-out splits.
The first run is the reference. Each resample draws variants with replacement once and scores
every run on that draw, so the differences are paired.

Groups:
- in scope, rich, sparse;
- rich without splicing-assay variants: their SpliceVarDB class nearly equals the ClinVar label
  (probably the same RNA experiments were used to classify them), so this is the circularity check;
- splicing-assay variants;
- each in-scope gene with at least ``min_per_class`` labels of each class (ranking within a gene).

For pooled groups a gene-cluster bootstrap (genes drawn with replacement) is also reported: the
variants of one gene share its leave-one-gene-out fit, so they are not independent.

Baselines (``--baselines``) join as extra runs on the same variants and resamples. They ignore
the gap rule, so they are the same for every design; they are computed from the reference run's
Layer 4 and regional extracts. A variant a baseline cannot score gets that baseline's median score
(neither rewarded nor penalised) and is counted in ``n_missing``. With baselines, a second table
(``contrasts.tsv``) gives every design minus every baseline, with paired intervals.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import rankdata

from regvar.config import RunConfig, load_run_config
from regvar.evaluation.baselines import EXTERNAL, baseline_scores
from regvar.manifest import new_manifest, sha256_file, write_manifest
from regvar.paths import DataLayout

KEYS = ["variant_key", "gene_id"]
LABELS = ["pathogenic", "benign"]
SPLICING = "splicing_assay"
BASELINE = "baseline:"
COMPARE_BASELINES = (
    "alphagenome",
    "conservation",
    "cadd",
    "regbase",
    "avi",
    "logistic",
    "lightgbm_visible",
    "lightgbm_hidden",
    "logistic_no_lab",
    "lightgbm_no_lab",
    "lightgbm_tested_only",
)


@dataclass(frozen=True)
class RunScores:
    run_id: str
    config_path: Path
    scores_path: Path
    table: pl.DataFrame  # labelled in-scope variants: keys, label, stratum, gene, lab, score


def load_run(config_path: Path) -> RunScores:
    config = load_run_config(config_path)
    layout = DataLayout(config.data_dir)
    variants_path = layout.run(config.run_id, "l4") / "variants.parquet"
    scores_path = layout.run(config.run_id, "l5") / "scores.parquet"
    variants = pl.read_parquet(variants_path)
    table = (
        variants.filter(pl.col("label").is_in(LABELS) & pl.col("in_scope").fill_null(False))
        .select(*KEYS, "label", "stratum", "gene_symbol", "lab_modalities")
        .join(pl.read_parquet(scores_path).select(*KEYS, "score"), on=KEYS, how="left")
        .sort(KEYS)
    )
    return RunScores(config.run_id, config_path, scores_path, table)


def baseline_run(reference: RunScores, name: str, scores: pl.DataFrame, source: Path) -> RunScores:
    """A baseline as a run on the reference's variants. Unscorable variants get the baseline's
    median score and are flagged (``imputed``)."""
    if scores.select(KEYS).is_duplicated().any():
        raise ValueError(f"baseline {name}: more than one score per variant")
    table = (
        reference.table.drop("score", "imputed", strict=False)
        .with_row_index("_order")
        .join(scores.select(*KEYS, pl.col("score").cast(pl.Float64)), on=KEYS, how="left")
        .sort("_order")
        .drop("_order")
        .with_columns(imputed=~(pl.col("score").is_not_null() & pl.col("score").is_finite()))
    )
    scored = table.filter(~pl.col("imputed"))["score"]
    if scored.is_empty():
        raise ValueError(f"baseline {name}: no labelled variant has a score")
    table = table.with_columns(
        score=pl.when(pl.col("imputed")).then(pl.lit(scored.median())).otherwise(pl.col("score"))
    )
    return RunScores(f"{BASELINE}{name}", reference.config_path, source, table)


def baseline_runs(
    reference: RunScores, names: tuple[str, ...] = COMPARE_BASELINES
) -> tuple[list[RunScores], list[str], list[Path]]:
    """Baselines on the reference run's data: runs, notes (skipped or flagged), input files."""
    config = load_run_config(reference.config_path)
    layout = DataLayout(config.data_dir)
    l4 = layout.run(config.run_id, "l4")
    inputs = [l4 / "variants.parquet", l4 / "measurements.parquet"]
    regional = layout.run(config.run_for("regional"), "regional")
    scores, notes = baseline_scores(
        names,
        pl.read_parquet(inputs[0]),
        pl.read_parquet(inputs[1]),
        pl.DataFrame(),  # points depend on the design: not a baseline here
        regional,
    )
    runs = []
    for name, table in scores.items():
        source = regional / f"{name}.parquet" if name in EXTERNAL else inputs[1]
        if name in EXTERNAL:
            inputs.append(source)
        runs.append(baseline_run(reference, name, table, source))
    if "avi" in scores:
        notes.append("baseline:avi is trained on allele-frequency labels: circular, shown flagged")
    return runs, notes, inputs


def check_comparable(runs: list[RunScores]) -> None:
    """Same labelled variants, labels and strata in every run, and every one scored."""
    columns = [*KEYS, "label", "stratum"]
    reference = runs[0].table.select(columns)
    for run in runs:
        if not run.table.select(columns).equals(reference):
            raise ValueError(
                f"runs {runs[0].run_id} and {run.run_id} differ in labelled variants, labels or "
                "strata: compare runs built on the same Layer 0-3 data"
            )
        missing = run.table["score"].is_null().sum()
        if missing:
            raise ValueError(f"run {run.run_id}: {missing} labelled variants have no score")


def auroc(y: NDArray[np.bool_], scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """AUROC of each row of ``scores`` (runs x variants) by the rank-sum formula (ties count
    half). NaN when a class is missing."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[0], np.nan)
    ranks = rankdata(scores, axis=1)
    return (ranks[:, y].sum(axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def paired_bootstrap(
    y: NDArray[np.bool_],
    scores: NDArray[np.float64],
    n: int,
    seed: int,
    clusters: NDArray[np.str_] | None = None,
) -> NDArray[np.float64]:
    """AUROC of every run on each resample (resamples x runs); resamples missing a class are
    skipped. ``clusters``: draw whole clusters (genes) instead of single variants."""
    rng = np.random.default_rng(seed)
    if clusters is not None:
        names, inverse = np.unique(clusters, return_inverse=True)
        members = [np.flatnonzero(inverse == i) for i in range(len(names))]
    values = []
    for _ in range(n):
        if clusters is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            picks = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[i] for i in picks])
        if 0 < y[idx].sum() < len(idx):
            values.append(auroc(y[idx], scores[:, idx]))
    return np.array(values).reshape(-1, scores.shape[0])


def comparison_groups(table: pl.DataFrame, min_per_class: int) -> dict[str, pl.Expr]:
    """Group name -> row filter (see the module docstring); gene groups are named gene:<symbol>."""
    splicing = pl.col("lab_modalities").fill_null("").str.contains(SPLICING)
    groups: dict[str, pl.Expr] = {
        "in_scope": pl.lit(True),
        "rich": pl.col("stratum") == "rich",
        "sparse": pl.col("stratum") == "sparse",
        "rich_without_splicing_assay": (pl.col("stratum") == "rich") & ~splicing,
        "splicing_assay": splicing,
    }
    counts = table.group_by("gene_symbol").agg(
        n_p=(pl.col("label") == "pathogenic").sum(), n_b=(pl.col("label") == "benign").sum()
    )
    eligible = counts.filter((pl.col("n_p") >= min_per_class) & (pl.col("n_b") >= min_per_class))
    for gene in sorted(eligible["gene_symbol"].to_list()):
        groups[f"gene:{gene}"] = pl.col("gene_symbol") == gene
    return groups


def _interval(values: NDArray[np.float64]) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


@dataclass(frozen=True)
class GroupDraws:
    """One group's point AUROCs and paired resamples for every run."""

    name: str
    y: NDArray[np.bool_]
    n_genes: int
    n_missing: list[int]  # imputed baseline scores per run
    point: NDArray[np.float64]  # runs
    draws: NDArray[np.float64]  # resamples x runs
    cluster: NDArray[np.float64] | None  # gene-cluster resamples x runs (pooled groups only)


def bootstrap_groups(
    runs: list[RunScores], n_bootstraps: int, seed: int, min_per_class: int
) -> list[GroupDraws]:
    check_comparable(runs)
    base = runs[0].table
    out = []
    for g, (name, condition) in enumerate(comparison_groups(base, min_per_class).items()):
        mask = base.with_columns(condition.alias("m"))["m"]
        part = base.filter(mask)
        y = (part["label"] == "pathogenic").to_numpy()
        if y.all() or not y.any():
            continue
        parts = [r.table.filter(mask) for r in runs]
        scores = np.vstack([p["score"].to_numpy().astype(float) for p in parts])
        genes = part["gene_symbol"].to_numpy().astype(str)
        pooled = not name.startswith("gene:") and len(set(genes)) > 1
        out.append(
            GroupDraws(
                name=name,
                y=y,
                n_genes=len(set(genes)),
                n_missing=[int(p["imputed"].sum()) if "imputed" in p.columns else 0 for p in parts],
                point=auroc(y, scores),
                draws=paired_bootstrap(y, scores, n_bootstraps, seed + 101 * g),
                cluster=(
                    paired_bootstrap(y, scores, n_bootstraps, seed + 101 * g + 1, clusters=genes)
                    if pooled
                    else None
                ),
            )
        )
    return out


def _difference(group: GroupDraws, i: int, j: int) -> dict[str, object]:
    """Run i minus run j: point, paired intervals and the share of resamples where i <= j."""
    delta = group.draws[:, i] - group.draws[:, j]
    row: dict[str, object] = {"delta": float(group.point[i] - group.point[j])}
    row["delta_lo"], row["delta_hi"] = _interval(delta)
    row["p_not_better"] = float(np.mean(delta <= 0)) if delta.size else None
    if group.cluster is not None:
        row["delta_lo_gene"], row["delta_hi_gene"] = _interval(
            group.cluster[:, i] - group.cluster[:, j]
        )
    return row


def comparison_table(runs: list[RunScores], groups: list[GroupDraws]) -> pl.DataFrame:
    """One row per group and run: AUROC with its interval, and the difference from the
    reference run (the first)."""
    rows = []
    for group in groups:
        for r, run in enumerate(runs):
            row: dict[str, object] = {
                "group": group.name,
                "run_id": run.run_id,
                "n_pathogenic": int(group.y.sum()),
                "n_benign": int((~group.y).sum()),
                "n_genes": group.n_genes,
                "n_missing": group.n_missing[r],
                "auroc": float(group.point[r]),
            }
            row["auroc_lo"], row["auroc_hi"] = _interval(group.draws[:, r])
            if r > 0:
                row |= _difference(group, r, 0)
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def contrast_table(
    runs: list[RunScores], groups: list[GroupDraws], pairs: list[tuple[int, int]]
) -> pl.DataFrame:
    """One row per group and pair (i, j): run i minus run j on the same resamples."""
    rows = []
    for group in groups:
        for i, j in pairs:
            row: dict[str, object] = {
                "group": group.name,
                "run_id": runs[i].run_id,
                "versus": runs[j].run_id,
                "n_pathogenic": int(group.y.sum()),
                "n_benign": int((~group.y).sum()),
                "auroc": float(group.point[i]),
                "auroc_versus": float(group.point[j]),
            }
            rows.append(row | _difference(group, i, j))
    return pl.DataFrame(rows, infer_schema_length=None)


def compare(
    runs: list[RunScores], n_bootstraps: int, seed: int, min_per_class: int
) -> pl.DataFrame:
    """One row per group and run: AUROC with its interval, and the paired difference from the
    reference run (the first) with variant- and (pooled groups) gene-cluster intervals."""
    return comparison_table(runs, bootstrap_groups(runs, n_bootstraps, seed, min_per_class))


def write_comparison(
    config_paths: list[Path],
    out_dir: Path | None,
    n_bootstraps: int,
    min_per_class: int,
    baselines: bool = False,
) -> tuple[Path, ...]:
    """Compare the runs of ``config_paths`` (the first is the reference) and write the tables.
    ``baselines``: add the baselines of ``COMPARE_BASELINES`` and the design-minus-baseline
    contrasts."""
    if len(config_paths) < 2 and not baselines:
        raise ValueError("compare needs at least two run configs, or one with --baselines")
    designs = [load_run(path) for path in config_paths]
    reference: RunConfig = load_run_config(config_paths[0])
    runs = list(designs)
    notes: list[str] = []
    extra_inputs: list[Path] = []
    if baselines:
        found, notes, extra_inputs = baseline_runs(designs[0])
        runs += found
    groups = bootstrap_groups(runs, n_bootstraps, reference.seed, min_per_class)
    table = comparison_table(runs, groups)
    name = "_vs_".join(run.run_id for run in designs) + ("_with_baselines" if baselines else "")
    out_dir = out_dir or DataLayout(reference.data_dir).comparison(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"table": out_dir / "comparison.tsv", "runs": out_dir / "runs.json"}
    table.write_csv(outputs["table"], separator="\t")
    if baselines:
        n = len(designs)
        pairs = [(i, j) for i in range(n) for j in range(n, len(runs))]
        outputs["contrasts"] = out_dir / "contrasts.tsv"
        contrast_table(runs, groups, pairs).write_csv(outputs["contrasts"], separator="\t")
    meta = {
        "reference": runs[0].run_id,
        "n_bootstraps": n_bootstraps,
        "min_per_class": min_per_class,
        "seed": reference.seed,
        "runs": [
            {
                "run_id": run.run_id,
                "config": str(run.config_path),
                "config_sha256": sha256_file(run.config_path),
                "scores_sha256": sha256_file(run.scores_path),
            }
            for run in runs
        ],
        "notes": notes,
    }
    outputs["runs"].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    inputs = [p for run in designs for p in (run.config_path, run.scores_path)] + extra_inputs
    manifest = new_manifest("compare", name, inputs=inputs)
    manifest.counts = {
        "rows": table.height,
        "runs": len(designs),
        "baselines": len(runs) - len(designs),
    }
    manifest.warnings = notes
    write_manifest(manifest, out_dir, outputs=outputs.values())
    return tuple(outputs.values())
