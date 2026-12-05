"""Regression calibration of coded lab assays (v1.1, ``stage1.calibrated_lab_groups``).

A coded assay says which class a variant falls in, not how large its effect is: SpliceVarDB
records normal (0), low-frequency (0.5) or splice-altering (1). In v1, stage 1 read the code as a
noisy measurement of the splicing effect. Its fixed standard error made the reading imprecise,
so the population prior pulled "splice-altering" down to ~1.6 on the model's scale, while
AlphaGenome put the same variants at ~2.5. Stage 2 learned its splicing slope mostly from
AlphaGenome-scale effects, so under the gap rule these pathogenic variants looked benign.

Regression calibration (Carroll et al., *Measurement Error in Nonlinear Models*, ch. 4)
replaces a coarse measurement by the expected true value given that measurement, estimated where
both are seen. Here that is E[F | code]: the mean AlphaGenome-only effect of variants with the same
code in *other genes*. Variants an assay tested were pre-selected (SpliceVarDB collects suspected
splice variants), so the population prior is the wrong prior for them, and the same-code average
is the right one.

- AlphaGenome is only the ruler. It never enters the variant's own score, and the ruler for a
  variant never uses its own gene.
- No labels are used.
- The uncertainty is that of the mixture over same-code variants:
  Var(F | code) = mean(sd_i^2) + var(mean_i).
- A latent is calibrated only where coded groups are its only scored evidence. Where AlphaGenome
  or another lab result also enters, stage 1 already puts the code on the right scale.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

KEYS = ["variant_key", "gene_id"]
MAX_CODES = 10  # more distinct values than this is a measurement, not a code
RULER_SCHEMA = {
    "variant_key": pl.Utf8,
    "gene_id": pl.Utf8,
    "group": pl.Utf8,
    "code": pl.Float64,
    "latent": pl.Utf8,
    "mean": pl.Float64,
    "sd": pl.Float64,
}
CALIBRATED = "calibrated_latents"


def empty_ruler() -> pl.DataFrame:
    return pl.DataFrame(schema=RULER_SCHEMA)


def coded(records: pl.DataFrame, groups: Sequence[str]) -> pl.DataFrame:
    """Per variant and coded group: its code (the largest value) and the latent it measures.

    Training-only records are left out. Raises if a group has too many distinct values to be a
    code.
    """
    rows = records.filter(pl.col("group").is_in(list(groups)) & ~pl.col("training_only"))
    for (group,), part in rows.group_by("group"):
        n = part["effect"].n_unique()
        if n > MAX_CODES:
            raise ValueError(
                f"calibrated lab group {group!r} has {n} distinct values: regression calibration "
                f"needs a coded assay (at most {MAX_CODES} values)"
            )
    return rows.group_by(*KEYS, "group").agg(
        code=pl.col("effect").max().round(6).cast(pl.Float64), latent=pl.col("latent").first()
    )


def ruler_records(measurements: pl.DataFrame, codes: pl.DataFrame) -> pl.DataFrame:
    """Every AlphaGenome record of the coded variants, whatever its queue purpose."""
    return (
        measurements.filter((pl.col("kind") == "alphagenome") & ~pl.col("training_only"))
        .join(codes.select(KEYS).unique(), on=KEYS, how="semi")
        .with_columns(scoring_use=pl.lit(True))
    )


def build_ruler(codes: pl.DataFrame, alphagenome_effects: pl.DataFrame) -> pl.DataFrame:
    """Ruler rows: each coded variant's AlphaGenome-only effect on the latent its group measures.

    ``alphagenome_effects`` holds stage-1 effects inferred from AlphaGenome records only. Variants
    without any AlphaGenome record are not in it and give no ruler row.
    """
    parts = []
    for (latent,), part in codes.group_by("latent"):
        effects = alphagenome_effects.select(
            *KEYS, mean=pl.col(f"{latent}_mean"), sd=pl.col(f"{latent}_sd")
        )
        parts.append(part.join(effects, on=KEYS).select(list(RULER_SCHEMA)))
    if not parts:
        return empty_ruler()
    return pl.concat(parts).cast(pl.Schema(RULER_SCHEMA)).sort(*KEYS, "group")


def leave_gene_out(codes: pl.DataFrame, ruler: pl.DataFrame) -> pl.DataFrame:
    """Per variant and group: E[F | code] and its sd from same-code ruler rows of other genes.

    Columns: variant_key, gene_id, group, latent, cal_mean, cal_sd, n_ruler. Variants with no
    other-gene ruler row for their code are absent.
    """
    other = ruler.select("group", "code", ruler_gene="gene_id", r_mean="mean", r_sd="sd")
    return (
        codes.join(other, on=["group", "code"])
        .filter(pl.col("ruler_gene") != pl.col("gene_id"))
        .group_by(*KEYS, "group", "latent")
        .agg(
            cal_mean=pl.col("r_mean").mean(),
            mean_var=(pl.col("r_sd") ** 2).mean(),
            between_var=pl.col("r_mean").var(ddof=0),
            n_ruler=pl.len(),
        )
        .with_columns(cal_sd=(pl.col("mean_var") + pl.col("between_var")).sqrt())
        .select(*KEYS, "group", "latent", "cal_mean", "cal_sd", "n_ruler")
    )


def calibrate(
    effects: pl.DataFrame,
    records: pl.DataFrame,
    groups: Sequence[str],
    ruler: pl.DataFrame,
) -> pl.DataFrame:
    """Replace a latent's mean and sd where coded groups are its only scored evidence.

    ``records``: the records that informed ``effects`` (each variant's scored set). Adds
    ``calibrated_latents`` (comma-separated, null where nothing was replaced).
    """
    out = effects.with_columns(pl.lit(None, dtype=pl.Utf8).alias(CALIBRATED))
    if not groups or ruler.is_empty() or effects.is_empty():
        return out
    scored = records.filter(~pl.col("training_only"))
    only_coded = (
        scored.group_by(*KEYS, "latent")
        .agg(all_coded=pl.col("group").is_in(list(groups)).all())
        .filter(pl.col("all_coded"))
        .select(*KEYS, "latent")
    )
    codes = coded(scored, groups).join(only_coded, on=[*KEYS, "latent"], how="semi")
    clash = codes.group_by(*KEYS, "latent").len().filter(pl.col("len") > 1)
    if clash.height:
        raise ValueError(
            "two calibrated lab groups measure the same effect of one variant; "
            f"regression calibration takes one per effect (e.g. {clash.row(0)})"
        )
    values = leave_gene_out(codes, ruler)
    for (latent,), part in values.group_by("latent"):
        mean, sd = f"{latent}_mean", f"{latent}_sd"
        out = (
            out.join(part.select(*KEYS, "cal_mean", "cal_sd"), on=KEYS, how="left")
            .with_columns(
                pl.coalesce("cal_mean", mean).alias(mean),
                pl.coalesce("cal_sd", sd).alias(sd),
                pl.when(pl.col("cal_mean").is_null())
                .then(pl.col(CALIBRATED))
                .when(pl.col(CALIBRATED).is_null())
                .then(pl.lit(str(latent)))
                .otherwise(pl.concat_str(CALIBRATED, pl.lit(","), pl.lit(str(latent))))
                .alias(CALIBRATED),
            )
            .drop("cal_mean", "cal_sd")
        )
    return out


def summary(ruler: pl.DataFrame) -> list[dict[str, object]]:
    """Per group and code: how many ruler variants and genes, and the mean and sd of their effects
    (all genes pooled: the per-variant values leave the variant's own gene out)."""
    if ruler.is_empty():
        return []
    table = (
        ruler.group_by("group", "latent", "code")
        .agg(
            n_variants=pl.len(),
            n_genes=pl.col("gene_id").n_unique(),
            mean=pl.col("mean").mean().round(4),
            sd_between=pl.col("mean").std(ddof=0).round(4),
        )
        .sort("group", "code")
    )
    return table.to_dicts()
