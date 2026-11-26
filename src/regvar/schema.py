"""Shared vocabulary: controlled values, the modality registry and the EvidenceRecord layout.

Everything that crosses a layer boundary is described here once. Layers import from this module
instead of inventing column names or string literals.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import polars as pl


class SourceType(StrEnum):
    """Where a piece of evidence comes from. Measured and predicted evidence never mix."""

    EXPERIMENTAL = "experimental"
    COMPUTATIONAL = "computational"
    CLINICAL = "clinical"
    POPULATION = "population"


class Status(StrEnum):
    """Whether a variant was tested by a source, and with what result."""

    OBSERVED_POSITIVE = "observed_positive"
    TESTED_NULL = "tested_null"  # tested, no effect; only with evidence the test happened
    ABSENT = "absent"  # no result; the reason is mandatory


class AbsenceReason(StrEnum):
    """Why a result is absent. Only the first three are genuine evidence gaps."""

    UNTESTABLE = "untestable"  # the assay cannot test this variant (e.g. too rare for eQTL)
    NOT_COVERED = "not_covered"  # no dataset assayed this position or element
    WRONG_CONTEXT = "wrong_context"  # assayed, but only in contexts irrelevant to the disease
    QUERY_FAILED = "query_failed"  # retrieval failed or was incomplete: retry, never a gap


GAP_REASONS = frozenset(
    {AbsenceReason.UNTESTABLE, AbsenceReason.NOT_COVERED, AbsenceReason.WRONG_CONTEXT}
)


class Resolution(StrEnum):
    ALLELE = "allele"  # the result is specific to this alternative allele
    ELEMENT = "element"  # the result describes the regulatory element the variant sits in


class MatchQuality(StrEnum):
    """How well an evidence context matches the disease-relevant cell type or tissue."""

    EXACT = "exact"
    PARENT = "parent"  # an ontology ancestor of the relevant context
    PROXY = "proxy"  # a stand-in (e.g. a human track for a mouse cell line)
    NONE = "none"


class Latent(StrEnum):
    """Which hidden quantity of the Layer 5 stage-1 model a modality measures."""

    ACTIVITY = "activity"  # change in local regulatory-element activity (F_act)
    EXPRESSION = "expression"  # change in target-gene expression / mRNA level (F_expr)
    SPLICING = "splicing"  # disruption of pre-mRNA splicing (F_splice)
    LINK = "link"  # whether the element regulates the gene (couples F_act to F_expr)
    ASSOCIATION = "association"  # statistical association with a trait
    CONSTRAINT = "constraint"  # evolutionary constraint at the position
    NONE = "none"  # never enters the model


class VariantSet(StrEnum):
    LABELLED = "labelled"  # ClinVar P/LP or B/LB
    POPULATION = "population"  # gnomAD sample, unlabelled (calibration mixture)
    SATURATION = "saturation"  # saturation-mutagenesis SNVs, unlabelled (stage-1 learning)
    VUS = "vus"  # ClinVar uncertain significance (the ranking target)


class RegionClass(StrEnum):
    """Position of a variant relative to its gene's MANE Select transcript.

    Intronic classes are in scope through the splicing modality; splice_adjacent positions
    (canonical-site territory, assessed by protein-truncation rules) are not.
    """

    PROMOTER = "promoter"  # upstream of the TSS, within the promoter window
    UTR5 = "utr5"
    UTR3 = "utr3"
    SPLICE_ADJACENT = "splice_adjacent"  # intronic next to an exon: splicing, not regulation
    INTRON_PROXIMAL = "intron_proximal"
    INTRON_DEEP = "intron_deep"
    CODING = "coding"
    DISTAL = "distal"  # outside the transcript and promoter (e.g. a curated enhancer)


# Non-coding classes the panel analyses (regulatory and splicing mechanisms).
REGULATORY_CLASSES = frozenset(
    {
        RegionClass.PROMOTER,
        RegionClass.UTR5,
        RegionClass.UTR3,
        RegionClass.INTRON_PROXIMAL,
        RegionClass.INTRON_DEEP,
        RegionClass.DISTAL,
    }
)


class Label(StrEnum):
    PATHOGENIC = "pathogenic"
    BENIGN = "benign"


@dataclass(frozen=True)
class ModalitySpec:
    """Static facts about one evidence modality."""

    name: str
    source_type: SourceType
    resolution: Resolution
    latent: Latent
    directional: bool  # effect sign means up/down regulation of the alt allele
    context_specific: bool  # results are tied to a tissue / cell type / biosample
    fills: tuple[str, ...] = ()  # lab modalities this computational modality may stand in for
    description: str = ""

    @property
    def in_model(self) -> bool:
        return self.latent is not Latent.NONE


MODALITIES: dict[str, ModalitySpec] = {
    spec.name: spec
    for spec in (
        ModalitySpec(
            "mpra",
            SourceType.EXPERIMENTAL,
            Resolution.ALLELE,
            Latent.ACTIVITY,
            directional=True,
            context_specific=True,
            description="MPRA allelic effect on reporter activity (log2, alt vs ref)",
        ),
        ModalitySpec(
            "mpra_utr",
            SourceType.EXPERIMENTAL,
            Resolution.ALLELE,
            Latent.EXPRESSION,
            directional=True,
            context_specific=True,
            description="3'UTR MPRA allelic effect on reporter mRNA level (log2, alt vs ref)",
        ),
        ModalitySpec(
            "splicing_assay",
            SourceType.EXPERIMENTAL,
            Resolution.ALLELE,
            Latent.SPLICING,
            directional=False,
            context_specific=False,
            description="Experimentally tested effect on splicing (minigene, RT-PCR, RNA-seq)",
        ),
        ModalitySpec(
            "sqtl",
            SourceType.EXPERIMENTAL,
            Resolution.ALLELE,
            Latent.SPLICING,
            directional=False,
            context_specific=True,
            description="Splicing QTL effect on intron or transcript usage (full summary stats)",
        ),
        ModalitySpec(
            "eqtl",
            SourceType.EXPERIMENTAL,
            Resolution.ALLELE,
            Latent.EXPRESSION,
            directional=True,
            context_specific=True,
            description="cis-eQTL effect on target-gene expression (full summary statistics)",
        ),
        ModalitySpec(
            "crispr",
            SourceType.EXPERIMENTAL,
            Resolution.ELEMENT,
            Latent.LINK,
            directional=True,
            context_specific=True,
            description="CRISPR perturbation of the element: effect on target-gene expression",
        ),
        ModalitySpec(
            "gwas",
            SourceType.EXPERIMENTAL,
            Resolution.ALLELE,
            Latent.ASSOCIATION,
            directional=False,
            context_specific=False,
            description="Fine-mapped GWAS association (posterior inclusion probability)",
        ),
        ModalitySpec(
            "e2g",
            SourceType.COMPUTATIONAL,
            Resolution.ELEMENT,
            Latent.LINK,
            directional=False,
            context_specific=True,
            description="Predicted element-gene regulatory link (ENCODE-rE2G)",
        ),
        ModalitySpec(
            "conservation",
            SourceType.COMPUTATIONAL,
            Resolution.ALLELE,
            Latent.CONSTRAINT,
            directional=False,
            context_specific=False,
            description="Base-wise evolutionary constraint (phyloP, 241 mammals)",
        ),
        ModalitySpec(
            "alphagenome_activity",
            SourceType.COMPUTATIONAL,
            Resolution.ALLELE,
            Latent.ACTIVITY,
            directional=True,
            context_specific=True,
            fills=("mpra",),
            description="AlphaGenome predicted local activity change (DNase/ATAC/CAGE)",
        ),
        ModalitySpec(
            "alphagenome_expression",
            SourceType.COMPUTATIONAL,
            Resolution.ALLELE,
            Latent.EXPRESSION,
            directional=True,
            context_specific=True,
            fills=("eqtl", "mpra_utr"),
            description="AlphaGenome predicted target-gene expression change (RNA-seq)",
        ),
        ModalitySpec(
            "alphagenome_splicing",
            SourceType.COMPUTATIONAL,
            Resolution.ALLELE,
            Latent.SPLICING,
            directional=False,
            context_specific=True,
            fills=("splicing_assay", "sqtl"),
            description="AlphaGenome predicted splicing change (splice sites, usage, junctions)",
        ),
        ModalitySpec(
            "population_af",
            SourceType.POPULATION,
            Resolution.ALLELE,
            Latent.NONE,
            directional=False,
            context_specific=False,
            description="gnomAD allele frequency: annotation/sampling only, never a model input",
        ),
    )
}


def computational_fillers() -> dict[str, tuple[str, ...]]:
    """Map each gap-filling computational modality to the lab modalities it may stand in for."""
    return {name: spec.fills for name, spec in MODALITIES.items() if spec.fills}


# One row = one variant x modality x channel x context.
EVIDENCE_COLUMNS: dict[str, pl.DataType] = {
    # identity
    "variant_key": pl.Utf8(),
    "gene_id": pl.Utf8(),
    "modality": pl.Utf8(),
    "channel": pl.Utf8(),  # e.g. the AlphaGenome scorer + track, or the eQTL dataset id
    # provenance
    "source_type": pl.Utf8(),
    "dataset": pl.Utf8(),
    "dataset_version": pl.Utf8(),
    "method": pl.Utf8(),
    # context
    "element_id": pl.Utf8(),
    "context_curie": pl.Utf8(),
    "context_label": pl.Utf8(),
    "species": pl.Utf8(),
    "match_quality": pl.Utf8(),
    # measurement (effect is signed for directional modalities: alt relative to ref)
    "effect": pl.Float64(),
    "se": pl.Float64(),
    "n": pl.Int64(),
    "pvalue": pl.Float64(),
    "pip": pl.Float64(),
    "power": pl.Float64(),
    "resolution": pl.Utf8(),
    # status
    "status": pl.Utf8(),
    "absence_reason": pl.Utf8(),
    "extra": pl.Utf8(),  # JSON object with source-specific detail
}


def evidence_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build an EvidenceRecord table from row dicts; unknown keys are an error."""
    unknown = {key for row in rows for key in row} - EVIDENCE_COLUMNS.keys()
    if unknown:
        raise ValueError(f"Unknown EvidenceRecord field(s): {sorted(unknown)}")
    return pl.DataFrame(
        {
            name: pl.Series(name, [row.get(name) for row in rows], dtype=dtype)
            for name, dtype in EVIDENCE_COLUMNS.items()
        }
    )


def empty_evidence() -> pl.DataFrame:
    return evidence_frame([])


def conform_evidence(frame: pl.DataFrame) -> pl.DataFrame:
    """Give an adapter's output the exact EvidenceRecord layout (missing columns become null)."""
    unknown = set(frame.columns) - EVIDENCE_COLUMNS.keys()
    if unknown:
        raise ValueError(f"Unknown EvidenceRecord field(s): {sorted(unknown)}")
    return frame.select(
        (
            pl.col(name).cast(dtype)
            if name in frame.columns
            else pl.lit(None, dtype=dtype).alias(name)
        )
        for name, dtype in EVIDENCE_COLUMNS.items()
    )
