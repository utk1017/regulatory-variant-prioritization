"""Which records may enter a variant's own score: the gap rule and its v1.1 designs.

- ``strict`` (v1): AlphaGenome enters only where every lab modality it stands in for is a gap
  (Layer 2's queue purpose ``gap``). A lab result replaces the prediction.
- ``off`` (v1.1): every AlphaGenome record of a scored variant enters. Stage 1 already treats
  each lab result and each AlphaGenome track as a noisy reading of one effect, so it weighs them.

In both, a lab assay curated as unable to observe a gene's disease mechanism
(``curated.unobservable_assays``) never enters that gene's scores, and where it was the only lab
result, AlphaGenome fills in as for a gap. Example: pathogenic ZRS variants switch SHH on in the
wrong part of the limb bud; a reporter assay in one cell line measures how active the enhancer
is, not where. This is different from a wrong *context* (an irrelevant cell type), which Layer 2
already treats as a gap.

AlphaGenome predicts activity and expression per tissue or cell type, so it cannot see where in
the limb bud the enhancer fires either. A large predicted effect still says something changed;
a small one is no evidence of benignity. So the variants such an assay tested
(``unobservable_variants``) never get benign points in Layer 6. In the first v1.1 run they did:
738 ZRS variants got benign supporting, including 3 of the 7 ClinVar-pathogenic ones, from a
cutoff that does not separate ZRS labels (3/7 pathogenic vs 8/13 benign below it).

Strata are not changed: they describe which assays tested a variant, not how the model uses them.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.config import CuratedConfig
from regvar.l0_intake.panel import load_panel
from regvar.l2_gaps.gaps import Purpose
from regvar.schema import MODALITIES, SourceType, Status, computational_fillers

KEYS = ["variant_key", "gene_id"]
PRESENT = [Status.OBSERVED_POSITIVE.value, Status.TESTED_NULL.value]
UNOBSERVABLE_COLUMNS = ("gene_symbol", "gene_id", "modality", "rationale")


def load_unobservable(path: Path, panel: pl.DataFrame) -> pl.DataFrame:
    """Read and check the curated table. Returns gene_id, modality."""
    table = pl.read_csv(path, separator="\t", infer_schema_length=0)
    if tuple(table.columns) != UNOBSERVABLE_COLUMNS:
        raise ValueError(f"{path}: columns must be {UNOBSERVABLE_COLUMNS}")
    lab = {n for n, s in MODALITIES.items() if s.source_type is SourceType.EXPERIMENTAL}
    bad = table.filter(~pl.col("modality").is_in(sorted(lab)))
    if bad.height:
        raise ValueError(f"{path}: not lab modalities: {bad['modality'].to_list()}")
    genes = panel.select("gene_symbol", "gene_id").unique()
    unknown = table.join(genes, on=["gene_symbol", "gene_id"], how="anti")
    if unknown.height:
        raise ValueError(f"{path}: gene symbol / id not in the panel: {unknown.rows()}")
    blank = table.filter(pl.col("rationale").fill_null("").str.strip_chars() == "")
    if blank.height:
        raise ValueError(f"{path}: every row needs a rationale")
    return table.select("gene_id", "modality").unique()


def load_configured(curated: CuratedConfig) -> pl.DataFrame | None:
    """The run's unobservable-assay table (gene_id, modality), or None if the run has none."""
    if curated.unobservable_assays is None:
        return None
    return load_unobservable(curated.unobservable_assays, load_panel(curated.panel))


def unobservable_variants(measurements: pl.DataFrame, unobservable: pl.DataFrame) -> pl.DataFrame:
    """Keys of the variants an unobservable assay tested (no source sees their mechanism).

    ``measurements``: Layer 4's table, where those lab records stay (for fitting) with
    ``scoring_use`` false.
    """
    return (
        measurements.filter(pl.col("kind") == "lab")
        .join(unobservable, on=["gene_id", "modality"], how="semi")
        .select(KEYS)
        .unique()
        .sort(KEYS)
    )


def flag_unobservable(
    variants: pl.DataFrame, measurements: pl.DataFrame, unobservable: pl.DataFrame | None
) -> pl.DataFrame:
    """``variants`` with ``mechanism_unobservable`` (false everywhere when the run has no list)."""
    if unobservable is None:
        return variants.with_columns(mechanism_unobservable=pl.lit(False))
    blind = unobservable_variants(measurements, unobservable).with_columns(
        mechanism_unobservable=pl.lit(True)
    )
    return variants.join(blind, on=KEYS, how="left", maintain_order="left").with_columns(
        pl.col("mechanism_unobservable").fill_null(False)
    )


def mark_unobservable(lab: pl.DataFrame, unobservable: pl.DataFrame) -> pl.DataFrame:
    """Lab measurement rows of unobservable assays stay for fitting but leave the score."""
    blind = unobservable.with_columns(blind=pl.lit(True))
    return (
        lab.join(blind, on=["gene_id", "modality"], how="left")
        .with_columns(scoring_use=pl.col("scoring_use") & ~pl.col("blind").fill_null(False))
        .drop("blind")
    )


def unobservable_gaps(
    availability: pl.DataFrame, queues: pl.DataFrame, unobservable: pl.DataFrame
) -> pl.DataFrame:
    """AlphaGenome outputs held back only by unobservable lab results: they count as gaps.

    ``availability`` and ``queues`` are Layer 2's tables. Returns variant_key, gene_id, modality
    (the AlphaGenome modality) for queue rows with purpose ``calibration`` whose present lab
    results, among the modalities that output stands in for, are all unobservable.
    """
    present = (
        availability.filter(pl.col("status").is_in(PRESENT))
        .join(unobservable.with_columns(blind=pl.lit(True)), on=["gene_id", "modality"], how="left")
        .with_columns(pl.col("blind").fill_null(False))
    )
    parts = []
    for computed, lab_modalities in computational_fillers().items():
        per_variant = (
            present.filter(pl.col("modality").is_in(list(lab_modalities)))
            .group_by(KEYS)
            .agg(observable=(~pl.col("blind")).any())
        )
        parts.append(
            per_variant.filter(~pl.col("observable")).select(*KEYS, modality=pl.lit(computed))
        )
    blocked = queues.filter(pl.col("purpose") == Purpose.CALIBRATION).select(
        *KEYS, modality="alphagenome_modality"
    )
    candidates = pl.concat(parts) if parts else blocked.head(0)
    return candidates.join(blocked, on=[*KEYS, "modality"], how="semi").sort(*KEYS, "modality")
