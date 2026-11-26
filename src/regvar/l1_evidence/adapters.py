"""Layer 1 adapters for population frequency, saturation MPRA and conservation.

Each adapter returns EvidenceRecords for every (variant, gene) row of the Layer 0 table:
present records where the source has data, explicit ``absent`` records (with a reason) elsewhere.
"""

from __future__ import annotations

import json

import duckdb
import polars as pl

from regvar.l1_evidence.common import KEYS, complete, provenance, with_bh_qvalues
from regvar.schema import AbsenceReason, Status, conform_evidence


def population(variants: pl.DataFrame, gnomad: pl.DataFrame, version: str) -> pl.DataFrame:
    """gnomAD genome allele frequency: annotation only, never a model input."""
    # AN = 0 means no genotypes were called at the site: no frequency information.
    called = gnomad.filter(pl.col("an") > 0).select("variant_key", "af", "an", "ac")
    hits = variants.select(KEYS).join(called, on="variant_key")
    present = hits.select(
        *KEYS,
        channel=pl.lit("gnomad_genomes"),
        effect=pl.col("af"),
        n=pl.col("an"),
        status=pl.lit(Status.OBSERVED_POSITIVE.value),
        extra=pl.struct(ac=pl.col("ac")).struct.json_encode(),
        **provenance("population_af", "gnomad", version),
    )
    return complete(
        present, variants.select(KEYS), "population_af", dataset="gnomad", version=version
    )


def kircher_mpra(
    variants: pl.DataFrame,
    effects: pl.DataFrame,
    panel: pl.DataFrame,
    context_map: pl.DataFrame,
    *,
    fdr: float,
    version: str,
) -> pl.DataFrame:
    """Saturation-MPRA allelic effects in each assayed condition of the gene's own element.

    Significance uses Benjamini-Hochberg q-values within each condition; the effect and its SE
    are kept either way (Layer 4 weighs them, not the status).
    """
    elements = panel.filter(pl.col("kircher_element") != "").select(
        "gene_id", element=pl.col("kircher_element")
    )
    contexts = context_map.filter(pl.col("source") == "kircher_mpra").select(
        condition=pl.col("source_context"),
        context_curie="context_curie",
        context_label="context_label",
        species="species",
    )
    scored = with_bh_qvalues(effects, group="condition")
    measured = (
        variants.select(KEYS)
        .join(elements, on="gene_id")
        .join(scored, on=["variant_key", "element"])
        .join(contexts, on="condition", how="left")
    )
    unmapped = measured.filter(pl.col("context_curie").is_null())["condition"].unique().to_list()
    if unmapped:
        raise ValueError(f"Kircher conditions missing from context_map.tsv: {unmapped}")
    present = measured.select(
        *KEYS,
        "context_curie",
        "context_label",
        "species",
        "effect",
        "se",
        "pvalue",
        channel=pl.concat_str(pl.lit("kircher_mpra:"), pl.col("condition")),
        n=pl.col("barcodes"),
        status=pl.when(pl.col("qvalue") < fdr)
        .then(pl.lit(Status.OBSERVED_POSITIVE.value))
        .otherwise(pl.lit(Status.TESTED_NULL.value)),
        extra=pl.struct(
            "element", "condition", "qvalue", "dna_count", "rna_count"
        ).struct.json_encode(),
        **provenance("mpra", "kircher_mpra", version),
    )
    return complete(present, variants.select(KEYS), "mpra", dataset="kircher_mpra", version=version)


def conservation(variants: pl.DataFrame, phylop: pl.DataFrame, version: str) -> pl.DataFrame:
    """phyloP (241 mammals) at the variant position: a computational, unsigned constraint score."""
    hits = (
        variants.select(*KEYS, "chrom", "pos")
        .join(phylop, on=["chrom", "pos"])
        .filter(pl.col("phylop").is_not_nan())
    )
    present = hits.select(
        *KEYS,
        channel=pl.lit("phylop_241way"),
        effect=pl.col("phylop"),
        status=pl.lit(Status.OBSERVED_POSITIVE.value),
        **provenance("conservation", "phylop", version),
    )
    return complete(
        present, variants.select(KEYS), "conservation", dataset="phylop", version=version
    )


def utr_mpra(
    variants: pl.DataFrame,
    effects: pl.DataFrame,
    context_map: pl.DataFrame,
    *,
    fdr: float,
    version: str,
) -> pl.DataFrame:
    """3'UTR MPRA allelic skew (Griesemer 2021) in each tested cell line."""
    contexts = context_map.filter(pl.col("source") == "griesemer_mpra").select(
        cell_line=pl.col("source_context"),
        context_curie="context_curie",
        context_label="context_label",
        species="species",
    )
    measured = (
        variants.select(KEYS)
        .join(effects, on="variant_key")
        .join(contexts, on="cell_line", how="left")
    )
    unmapped = measured.filter(pl.col("context_curie").is_null())["cell_line"].unique().to_list()
    if unmapped:
        raise ValueError(f"Griesemer cell lines missing from context_map.tsv: {unmapped}")
    present = measured.select(
        *KEYS,
        "context_curie",
        "context_label",
        "species",
        "effect",
        "se",
        "pvalue",
        channel=pl.concat_str(pl.lit("griesemer_mpra:"), pl.col("cell_line")),
        status=pl.when(pl.col("qvalue") < fdr)
        .then(pl.lit(Status.OBSERVED_POSITIVE.value))
        .otherwise(pl.lit(Status.TESTED_NULL.value)),
        extra=pl.struct("qvalue").struct.json_encode(),
        **provenance("mpra_utr", "griesemer_mpra", version),
    )
    return complete(
        present, variants.select(KEYS), "mpra_utr", dataset="griesemer_mpra", version=version
    )


def qtl(
    variants: pl.DataFrame,
    allele_frequency: pl.DataFrame,
    records: pl.DataFrame,
    selection: pl.DataFrame,
    *,
    min_af: float,
    pvalue: float,
    version: str,
) -> pl.DataFrame:
    """Expression (eqtl) and splicing (sqtl) QTL evidence from eQTL Catalogue full statistics.

    Absent reasons: rarer than ``min_af`` -> untestable (QTL studies cannot test it); otherwise
    not_covered (no relevant dataset for the gene, or the variant was not in its statistics).
    """
    frequency = variants.select(KEYS).join(
        allele_frequency.select("variant_key", "af"), on="variant_key", how="left"
    )
    reason = (
        pl.when(pl.col("af").fill_null(0.0) < min_af)
        .then(pl.lit(AbsenceReason.UNTESTABLE.value))
        .otherwise(pl.lit(AbsenceReason.NOT_COVERED.value))
    )
    out = []
    for modality, method in (("eqtl", "ge"), ("sqtl", "leafcutter")):
        rows = records.filter(pl.col("quant_method") == method)
        present = rows.select(
            *KEYS,
            context_curie=pl.col("tissue_curie"),
            context_label=pl.col("tissue_label"),
            species=pl.lit("human"),
            effect=pl.col("beta"),
            se="se",
            pvalue="pvalue",
            n=pl.col("sample_size"),
            channel=pl.concat_str(pl.lit("eqtl_catalogue:"), pl.col("dataset_id")),
            status=pl.when(pl.col("pvalue") < pvalue)
            .then(pl.lit(Status.OBSERVED_POSITIVE.value))
            .otherwise(pl.lit(Status.TESTED_NULL.value)),
            extra=pl.struct("molecular_trait_id", "maf", "an").struct.json_encode(),
            **provenance(modality, "eqtl_catalogue", version),
        )
        absent_frame = frequency.with_columns(reason=reason)
        out.append(
            complete(
                present,
                absent_frame.select(*KEYS, "reason"),
                modality,
                dataset="eqtl_catalogue",
                version=version,
                reason=pl.col("reason"),
            )
        )
    return pl.concat(out)


# SpliceVarDB classification -> (status, effect). The effect is the splicing disruption on an
# unsigned 0-1 scale; SPLICING_SE expresses the uncertainty of turning a lab call into a number.
SPLICING_CALLS = {
    "splice_altering": (Status.OBSERVED_POSITIVE.value, 1.0),
    "low_frequency": (Status.OBSERVED_POSITIVE.value, 0.5),  # partial / low-level mis-splicing
    "normal": (Status.TESTED_NULL.value, 0.0),
}
SPLICING_SE = 0.25
_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def splicing_assay(
    variants: pl.DataFrame,
    calls: pl.DataFrame,
    transcripts: pl.DataFrame,
    *,
    version: str,
) -> pl.DataFrame:
    """SpliceVarDB results matched to panel variants by position and alleles.

    HGVS alleles are on the transcript strand, so they are complemented for minus-strand genes
    (MANE Select strand of the variant's gene). Conflicting classifications are not used. When a
    variant has several entries (several transcripts), the strongest call is kept.
    """
    strand = transcripts.select("gene_id", "strand").unique("gene_id")
    usable = calls.filter(pl.col("classification").is_in(list(SPLICING_CALLS)))
    matched = (
        variants.select(*KEYS, "chrom", "pos", "ref", "alt")
        .join(strand, on="gene_id", how="left")
        .join(usable, on=["chrom", "pos"])
        .with_columns(
            ref_genomic=pl.when(pl.col("strand") == "-")
            .then(pl.col("tx_ref").replace_strict(_COMPLEMENT))
            .otherwise(pl.col("tx_ref")),
            alt_genomic=pl.when(pl.col("strand") == "-")
            .then(pl.col("tx_alt").replace_strict(_COMPLEMENT))
            .otherwise(pl.col("tx_alt")),
            rank=pl.col("classification").replace_strict(
                {name: i for i, name in enumerate(SPLICING_CALLS)}, return_dtype=pl.Int64
            ),
        )
        .filter((pl.col("ref_genomic") == pl.col("ref")) & (pl.col("alt_genomic") == pl.col("alt")))
        .sort(*KEYS, "rank")
        .group_by(KEYS, maintain_order=True)
        .agg(pl.col("classification").first(), pl.col("hgvs").first(), n_entries=pl.len())
    )
    present = matched.select(
        *KEYS,
        channel=pl.lit("splicevardb"),
        status=pl.col("classification").replace_strict(
            {k: v[0] for k, v in SPLICING_CALLS.items()}
        ),
        effect=pl.col("classification").replace_strict(
            {k: v[1] for k, v in SPLICING_CALLS.items()}, return_dtype=pl.Float64
        ),
        se=pl.lit(SPLICING_SE),
        extra=pl.struct("classification", "hgvs", "n_entries").struct.json_encode(),
        **provenance("splicing_assay", "splicevardb", version),
    )
    return complete(
        present, variants.select(KEYS), "splicing_assay", dataset="splicevardb", version=version
    )


def not_provided(variants: pl.DataFrame, modality: str, dataset: str, note: str) -> pl.DataFrame:
    """A modality whose source is not available yet: every variant is absent (not covered)."""
    return complete(
        conform_evidence(pl.DataFrame(schema={"variant_key": pl.Utf8, "gene_id": pl.Utf8})),
        variants.select(KEYS),
        modality,
        dataset=dataset,
        version="unavailable",
        extra=pl.lit(json.dumps({"note": note})),
    )


def crispr(
    variants: pl.DataFrame,
    screens: pl.DataFrame,
    context_map: pl.DataFrame,
    *,
    version: str,
) -> pl.DataFrame:
    """CRISPRi of the element containing the variant, measured on the variant's gene.

    Element-level evidence: it says whether the element regulates the gene, not what this allele
    does. ``power`` is the screen's power to detect a 25% effect (so a null can be weighed).
    """
    contexts = context_map.filter(pl.col("source") == "crispr_benchmark").select(
        cell_type=pl.col("source_context"),
        context_curie="context_curie",
        context_label="context_label",
        species="species",
    )
    with duckdb.connect() as connection:
        connection.register("v", variants.select(*KEYS, "chrom", "pos").to_arrow())
        connection.register("s", screens.to_arrow())
        hits: pl.DataFrame = connection.sql(
            "SELECT v.variant_key, v.gene_id, s.* EXCLUDE (chrom, gene_id) FROM v JOIN s "
            'ON v.chrom = s.chrom AND v.gene_id = s.gene_id AND v.pos BETWEEN s.start AND s."end"'
        ).pl()
    measured = hits.join(contexts, on="cell_type", how="left")
    unmapped = measured.filter(pl.col("context_curie").is_null())["cell_type"].unique().to_list()
    if unmapped:
        raise ValueError(f"CRISPR cell types missing from context_map.tsv: {unmapped}")
    present = measured.select(
        *KEYS,
        "element_id",
        "context_curie",
        "context_label",
        "species",
        "effect",
        "power",
        pvalue=pl.col("padj"),
        channel=pl.concat_str(pl.lit("crispr_benchmark:"), pl.col("cell_type")),
        status=pl.when(pl.col("significant"))
        .then(pl.lit(Status.OBSERVED_POSITIVE.value))
        .otherwise(pl.lit(Status.TESTED_NULL.value)),
        extra=pl.struct("reference").struct.json_encode(),
        **provenance("crispr", "crispr_benchmark", version),
    )
    return complete(
        present, variants.select(KEYS), "crispr", dataset="crispr_benchmark", version=version
    )
