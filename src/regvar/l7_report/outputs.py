"""The variant table and its JSON and VCF renderings."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from regvar.l7_report.provenance import ICONS

KEYS = ["variant_key", "gene_id"]

VCF_INFO = (
    ("RV_GENE", "String", "Gene symbol"),
    ("RV_STRATUM", "String", "Evidence stratum (rich / sparse) or out_of_scope"),
    ("RV_FACT", "Float", "Stage 1: activity effect, posterior mean (alt vs ref, standardised)"),
    ("RV_FEXPR", "Float", "Stage 1: expression effect, posterior mean"),
    ("RV_FEXPR_SD", "Float", "Stage 1: expression effect, posterior sd"),
    ("RV_FSPL", "Float", "Stage 1: splicing disruption, posterior mean"),
    ("RV_P", "Float", "Stage 2: P(pathogenic), posterior mean (leave-one-gene-out)"),
    ("RV_P_LO", "Float", "Stage 2: 2.5% posterior quantile"),
    ("RV_P_HI", "Float", "Stage 2: 97.5% posterior quantile"),
    ("RV_POST", "Float", "Calibrated P(pathogenic) at the stratum's prior (see strata.json)"),
    ("RV_PTS", "Integer", "Calibrated ACMG points (95% bootstrap rule)"),
    ("RV_STR", "String", "Calibrated strength"),
    ("RV_RANK", "Integer", "Rank among in-scope VUS"),
    ("RV_FLAGS", "String", "Warning flags (see the report legend)"),
    ("RV_PROV", "String", "Provenance: modality:state, ordered by modality"),
)
# fields holding a comma-separated list (VCF Number=.); all others hold one value
VCF_LISTS = frozenset({"RV_FLAGS", "RV_PROV"})


def variant_table(
    variants: pl.DataFrame,
    effects: pl.DataFrame,
    scores: pl.DataFrame,
    calibration: pl.DataFrame,
    points: pl.DataFrame,
    extras: list[pl.DataFrame],
) -> pl.DataFrame:
    """One row per variant and gene: identity, Q1 effects, Q2 pathogenicity, calibration, extras."""
    effect_columns = [
        c for c in effects.columns if c.endswith(("_mean", "_sd")) or c.startswith("n_")
    ]
    table = (
        variants.select(
            *KEYS,
            "gene_symbol",
            "chrom",
            "pos",
            "ref",
            "alt",
            "region_class",
            "tss_distance",
            "label",
            "clinvar_id",
            "is_labelled",
            "is_vus",
            "is_population",
            "is_saturation",
            "in_scope",
            "stratum",
            "mechanism",
            "phylop",
        )
        .join(effects.select(*KEYS, *effect_columns), on=KEYS, how="left")
        .join(scores.select(*KEYS, "score", "p_mean", "p_lo", "p_hi", "fit"), on=KEYS, how="left")
        .join(
            calibration.select(*KEYS, "log_lr", "posterior", "points", "strength"),
            on=KEYS,
            how="left",
        )
        .join(points.select(*KEYS, baseline_points="points_total"), on=KEYS, how="left")
    )
    for extra in extras:
        table = table.join(extra, on=KEYS, how="left")
    return table


def _clean(value: Any) -> Any:
    if isinstance(value, float) and value != value:
        return None
    return value


def write_jsonl(
    table: pl.DataFrame, provenance: pl.DataFrame, ledger: pl.DataFrame, path: Path
) -> None:
    """One JSON object per variant: identity, effect, pathogenicity, provenance, ledger, flags."""
    prov = {
        (k, g): rows
        for (k, g), rows in (
            (key, group.select("modality", "state", "icon", "detail").to_dicts())
            for key, group in provenance.group_by(KEYS)
        )
    }
    led = (
        {
            (k, g): group.select("modality", "kind", "delta_points").to_dicts()
            for (k, g), group in ledger.group_by(KEYS)
        }
        if not ledger.is_empty()
        else {}
    )
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in table.iter_rows(named=True):
            key = (row["variant_key"], row["gene_id"])
            record = {
                "variant": {k: row[k] for k in ("variant_key", "chrom", "pos", "ref", "alt")},
                "gene": {
                    "gene_id": row["gene_id"],
                    "symbol": row["gene_symbol"],
                    "mechanism": row["mechanism"],
                },
                "context": {
                    k: row[k]
                    for k in (
                        "region_class",
                        "tss_distance",
                        "stratum",
                        "in_scope",
                        "label",
                        "clinvar_id",
                    )
                },
                "q1_mechanism_effect": {
                    name: {
                        "mean": _clean(row.get(f"{name}_mean")),
                        "sd": _clean(row.get(f"{name}_sd")),
                    }
                    for name in ("activity", "expression", "splicing")
                },
                "q2_pathogenicity": {
                    "p_mean": _clean(row["p_mean"]),
                    "p_95ci": [_clean(row["p_lo"]), _clean(row["p_hi"])],
                    "calibrated_posterior": _clean(row["posterior"]),
                    "acmg_points": row["points"],
                    "strength": row["strength"],
                    "fit": row["fit"],
                },
                "rank": {k: _clean(v) for k, v in row.items() if k.startswith(("rank", "p_top"))},
                "conservation_phylop": _clean(row["phylop"]),
                "provenance": prov.get(key, []),
                "ledger": led.get(key, []),
                "measured_share": _clean(row.get("measured_share")),
                "flags": [f for f in (row.get("flags") or "").split(",") if f],
                "baseline_points": row["baseline_points"],
            }
            handle.write(json.dumps(record, default=str) + "\n")


def _info_value(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and value != value):
        return None
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace(" ", "_").replace(";", ",").replace("=", ":")


def _ascii_states(expr: pl.Expr) -> pl.Expr:
    """Provenance icons back to their state names: VCF 4.2 text must be ASCII."""
    for state, icon in ICONS.items():
        expr = expr.str.replace_all(icon, state, literal=True)
    return expr


def write_vcf(table: pl.DataFrame, path: Path, run_id: str) -> None:
    """VCF 4.2 with regvar results in INFO (GRCh38, Ensembl-style contig names)."""
    columns = {
        "RV_GENE": "gene_symbol",
        "RV_STRATUM": "stratum_label",
        "RV_FACT": "activity_mean",
        "RV_FEXPR": "expression_mean",
        "RV_FEXPR_SD": "expression_sd",
        "RV_FSPL": "splicing_mean",
        "RV_P": "p_mean",
        "RV_P_LO": "p_lo",
        "RV_P_HI": "p_hi",
        "RV_POST": "posterior",
        "RV_PTS": "points",
        "RV_STR": "strength",
        "RV_RANK": "rank",
        "RV_FLAGS": "flags",
        "RV_PROV": "provenance_vcf",
    }
    order = table.with_columns(
        stratum_label=pl.when(pl.col("in_scope").fill_null(False))
        .then(pl.col("stratum"))
        .otherwise(pl.lit("out_of_scope")),
        provenance_vcf=_ascii_states(pl.col("provenance").fill_null(""))
        .str.replace_all(r" \| ", ",")
        .str.replace_all(" ", ":"),
        chrom_order=pl.col("chrom").replace_strict(
            {**{str(i): i for i in range(1, 23)}, "X": 23, "Y": 24, "MT": 25}, default=99
        ),
    ).sort("chrom_order", "pos", "alt", "gene_id")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write(f"##fileDate={datetime.now(UTC):%Y%m%d}\n")
        handle.write(f"##source=regvar run {run_id}\n##reference=GRCh38\n")
        # htslib warns about (and some tools reject) records on contigs the header does not declare
        for contig in order["chrom"].unique(maintain_order=True).to_list():
            handle.write(f"##contig=<ID={contig},assembly=GRCh38>\n")
        for name, kind, description in VCF_INFO:
            number = "." if name in VCF_LISTS else "1"
            handle.write(
                f'##INFO=<ID={name},Number={number},Type={kind},Description="{description}">\n'
            )
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for row in order.iter_rows(named=True):
            info = [
                f"{tag}={value}"
                for tag, column in columns.items()
                if column in row and (value := _info_value(row[column])) not in (None, "")
            ]
            ident = f"clinvar:{row['clinvar_id']}" if row.get("clinvar_id") else "."
            handle.write(
                f"{row['chrom']}\t{row['pos']}\t{ident}\t{row['ref']}\t{row['alt']}\t.\tPASS\t"
                f"{';'.join(info) or '.'}\n"
            )
