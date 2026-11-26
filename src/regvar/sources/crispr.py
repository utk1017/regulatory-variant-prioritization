"""ENCODE CRISPRi element-gene benchmark (EngreitzLab CRISPR_comparison, GRCh38).

Each row is one perturbed element tested against one gene: effect size (fractional change in the
gene's expression; negative = the element activates the gene), significance, adjusted p-value and
the screen's power to detect a 25% effect.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from regvar.genome import chrom_expr


def parse(paths: list[Path]) -> pl.DataFrame:
    """Columns: element_id, chrom, start, end (1-based), gene_id, effect, significant, padj,
    power, cell_type, reference."""
    frames = [pl.read_csv(path, separator="\t", infer_schema_length=0) for path in paths]
    raw = pl.concat([frame.select(_COLUMNS) for frame in frames])
    return raw.select(
        element_id=pl.col("name"),
        chrom=chrom_expr("chrom"),
        start=pl.col("chromStart").cast(pl.Int64) + 1,
        end=pl.col("chromEnd").cast(pl.Int64),
        gene_id=pl.col("measuredGeneEnsemblId").str.replace(r"\.\d+$", ""),
        effect=pl.col("EffectSize").cast(pl.Float64, strict=False),
        significant=pl.col("Significant").str.to_uppercase() == "TRUE",
        padj=pl.col("pValueAdjusted").cast(pl.Float64, strict=False),
        power=pl.col("PowerAtEffectSize25").cast(pl.Float64, strict=False),
        cell_type=pl.col("CellType"),
        reference=pl.col("Reference"),
    ).filter(pl.col("gene_id").is_not_null())


_COLUMNS = [
    "name", "chrom", "chromStart", "chromEnd", "measuredGeneEnsemblId", "EffectSize",
    "Significant", "pValueAdjusted", "PowerAtEffectSize25", "CellType", "Reference",
]  # fmt: skip
