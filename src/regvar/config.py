"""Typed configuration: the run config and the registry of external data sources.

Fields are added here only when the code that reads them exists.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClinVarConfig(_Strict):
    release: str = Field(pattern=r"^\d{4}-\d{2}$", description="Monthly release, YYYY-MM")
    holdout_release: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}$", description="Later release for temporal hold-out"
    )


class CuratedConfig(_Strict):
    panel: Path
    disease_tissue: Path
    context_map: Path
    alphagenome_conditions: Path
    unobservable_assays: Path | None = Field(
        default=None,
        description="Lab assays that cannot observe a gene's disease mechanism (v1.1): their "
        "results never enter that gene's scores, and AlphaGenome fills in as for a gap. "
        "AlphaGenome cannot observe it either, so the variants such an assay tested never get "
        "benign points (Layer 6); pathogenic points are still possible",
    )


class RegionsConfig(_Strict):
    promoter_bp: int = Field(default=1000, gt=0, description="Promoter window upstream of TSS")
    splice_window_bp: int = Field(
        default=20, ge=0, description="Intronic distance to an exon still treated as splicing"
    )
    intron_proximal_bp: int = Field(
        default=100, gt=0, description="Intronic distance below which a variant is proximal"
    )


class VariantSetsConfig(_Strict):
    min_review_stars: int = Field(default=1, ge=0, description="ClinVar review stars to keep")
    include_likely: bool = Field(default=True, description="Count LP/LB as P/B")
    population_per_gene: int = Field(
        default=300, gt=0, description="gnomAD variants sampled per gene (unlabelled mixture)"
    )


class EvidenceConfig(_Strict):
    mpra_fdr: float = Field(default=0.05, gt=0, lt=1, description="BH q-value for an MPRA effect")
    qtl_min_af: float = Field(
        default=0.01,
        gt=0,
        lt=0.5,
        description="Below this gnomAD AF a variant is untestable by QTLs",
    )
    qtl_datasets_per_gene: int = Field(
        default=4, gt=0, description="eQTL Catalogue datasets per gene and QTL type"
    )
    qtl_pvalue: float = Field(default=1e-5, gt=0, lt=1, description="p-value for a QTL effect")


class CircularityConfig(_Strict):
    """Signals that a ClinVar label may itself rest on evidence the model uses."""

    mpra_pmids: tuple[str, ...] = Field(
        default=("31395865",), description="PubMed IDs of MPRA studies used as model evidence"
    )
    functional_terms: str = Field(
        default=(
            r"(?i)\b(MPRA|massively parallel|reporter (?:gene )?assay|luciferase|PS3|BS3"
            r"|mini-?genes?|RT-PCR|RNA (?:analysis|analyses|studies|study|sequencing)"
            r"|aberrant(?:ly)? splic\w*|splicing assays?|transcript analysis)\b"
        ),
        description="Regex over ClinVar submission text suggesting functional-assay evidence",
    )
    criteria_menu: str = Field(
        default=r"(?i)based on (?:a combination|one or more) of the following[^.]*",
        description=(
            "Template sentences listing the criteria a lab *may* use (e.g. '... based on a "
            "combination of the following: ..., RNA analysis, ...'); ignored when looking for "
            "functional-assay words, since they do not say that an assay was done"
        ),
    )
    computational_terms: str = Field(
        default=r"(?i)\b(PP3|BP4|in silico|CADD|phyloP|conserv\w*)\b",
        description="Regex over ClinVar submission text suggesting computational evidence",
    )


class AlphaGenomeConfig(_Strict):
    """Layer 3 scoring settings. Calls are cached under data/cache, keyed by model and window."""

    model_version: Literal["ALL_FOLDS", "FOLD_1"] = "ALL_FOLDS"
    sequence_length: Literal["16KB", "100KB", "500KB", "1MB"] = "1MB"
    edge_margin_bp: int = Field(
        default=16_384,
        ge=0,
        description="Minimum distance of the variant and the target gene from the window edges",
    )
    include_secondary: bool = Field(
        default=True, description="Also score the secondary disease contexts of each gene"
    )
    workers: int = Field(default=5, ge=1, le=16, description="Concurrent API calls")
    batch_size: int = Field(default=200, gt=0, description="Calls per cache shard")
    max_attempts: int = Field(default=6, ge=1, description="Tries per call on transient errors")


class MeasurementConfig(_Strict):
    """Layer 4: how lab results become likelihood inputs."""

    min_effect: dict[str, float] = Field(
        default={"mpra": 0.5, "mpra_utr": 0.5, "eqtl": 0.25, "sqtl": 0.25},
        description="Smallest effect worth detecting, per modality (its own units): sets power",
    )
    power_alpha: dict[str, float] = Field(
        default={"mpra": 0.05, "mpra_utr": 0.05, "eqtl": 1e-5, "sqtl": 1e-5},
        description="Two-sided significance level each modality's calls were made at",
    )
    min_scale: float = Field(default=1e-3, gt=0, description="Floor for a channel's scale")
    gap_rule: Literal["strict", "off"] = Field(
        default="strict",
        description="strict (v1): AlphaGenome enters a variant's score only where every lab "
        "modality it stands in for is a gap. off (v1.1): every AlphaGenome record of a scored "
        "variant enters, and stage 1 weighs it against the lab results",
    )


class Stage1Config(_Strict):
    """Layer 5 stage 1: latent mechanism effects (SVI, cross-fitted by gene folds)."""

    folds: int = Field(default=5, ge=2, description="Gene folds for cross-fitting")
    steps: int = Field(default=5000, gt=0, description="SVI steps per fit")
    learning_rate: float = Field(default=0.01, gt=0, description="Adam step size at the start")
    final_learning_rate: float = Field(
        default=0.001,
        gt=0,
        description="Step size at the last step (exponential decay; a constant rate stalls short "
        "of the optimum)",
    )
    draws: int = Field(default=200, gt=0, description="Posterior draws per variant")
    ordered_tiers: bool = Field(default=True, description="Ordered assay-tier noise prior")
    restarts: int = Field(
        default=3,
        ge=1,
        description="Fits per fold (different seeds); the lowest final loss is kept",
    )
    calibrated_lab_groups: tuple[str, ...] = Field(
        default=(),
        description="Coded lab groups (e.g. splicing_assay: 0 / 0.5 / 1) put on the model's scale "
        "by regression calibration (v1.1): where such a group is a variant's only scored evidence "
        "for its mechanism, the effect becomes the mean AlphaGenome-only effect of variants with "
        "the same code in other genes",
    )


class Stage2Config(_Strict):
    """Layer 5 stage 2: hierarchical logistic regression (leave-one-gene-out)."""

    inference: Literal["nuts", "svi"] = "nuts"
    warmup: int = Field(default=500, gt=0)
    samples: int = Field(default=500, gt=0)
    chains: int = Field(default=1, ge=1)
    svi_steps: int = Field(default=3000, gt=0)
    draws: int = Field(default=400, gt=0, description="Posterior predictive draws per variant")


class PointsConfig(_Strict):
    """Layer 5 baseline: ClinGen SVI-style points (no allele frequency, by design)."""

    functional_positive: int = Field(default=2, description="PS3-like, relevant, disease direction")
    functional_null: int = Field(default=-1, description="BS3-like, relevant, well powered")
    null_min_power: float = Field(default=0.8, gt=0, le=1)
    eqtl_positive: int = Field(default=1, description="Relevant eQTL in the disease direction")
    pp3_phylop: float = Field(default=2.0, description="phyloP at or above: PP3 (+1)")
    bp4_phylop: float = Field(default=0.0, description="phyloP below: BP4 (-1)")
    pp3_alphagenome: float = Field(default=0.1, description="|RNA-seq LFC| (disease direction)")
    bp4_alphagenome: float = Field(default=0.01, description="all |AlphaGenome effects| below")


class ModelConfig(_Strict):
    stage1: Stage1Config = Stage1Config()
    stage2: Stage2Config = Stage2Config()
    points: PointsConfig = PointsConfig()


class CalibrationConfig(_Strict):
    """Layer 6: exCALIBR multi-sample mixture per evidence stratum."""

    components: int = Field(default=3, ge=2, le=3, description="Skew-normal components")
    fits_per_bootstrap: int = Field(default=8, gt=0, description="Restarts per fit")
    n_bootstraps: int = Field(default=1000, gt=0)
    n_jobs: int = Field(default=4, ge=1, description="Bootstrap fits run in parallel processes")
    percentile: float = Field(default=5.0, gt=0, lt=50, description="95% rule: 5th percentile")
    min_labels: int = Field(
        default=20, gt=0, description="Per class and stratum, else not evaluable"
    )
    prior_override: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Fixed prior for posteriors and points; None = estimated from the population "
        "sample (the estimate is always reported)",
    )
    posterior_from: Literal["full_fit", "bootstrap_median"] = Field(
        default="full_fit",
        description="Log LR and posterior from the single full-data fit (v1) or the median over "
        "the bootstrap fits (v1.1: one fit can land on a solution that caps the LR)",
    )
    monotone_points: bool = Field(
        default=False,
        description="v1.1: points never fall as the score rises (one-sided thresholds over the "
        "calibration samples' score range; scores beyond it get the end values)",
    )


class EvaluationConfig(_Strict):
    n_bootstraps: int = Field(default=1000, gt=0, description="Bootstraps for metric CIs")
    reliability_bins: int = Field(default=10, gt=1)
    baselines: tuple[str, ...] = (
        "points",
        "conservation",
        "alphagenome",
        "logistic",
        "lightgbm_visible",
        "lightgbm_hidden",
        "logistic_no_lab",
        "lightgbm_no_lab",
        "lightgbm_tested_only",
        "cadd",
        "regbase",
        "avi",
    )
    ablations: tuple[str, ...] = (
        "no_alphagenome",
        "no_conservation",
        "no_direction",
        "no_power_weighting",
        "no_relevance_weighting",
        "fixed_prior",
    )
    label_shuffle: bool = True
    avi_scorer: str = Field(
        default="AVI_SCORE",
        description="Atlas scorer name of AlphaGenome Variant Impact (checked 26 Nov 2026)",
    )


class OutputConfig(_Strict):
    top_k: tuple[int, ...] = (10, 50)
    report_top_n: int = Field(default=50, gt=0)
    ledger_scope: Literal["vus", "all"] = Field(
        default="vus", description="Variants that get the leave-one-modality-out ledger"
    )


UPSTREAM_STEPS = ("l0", "l1", "l2", "l3", "regional")


class RunConfig(_Strict):
    run_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    upstream_run: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description="Reuse this run's Layer 0-3 outputs and regional extracts instead of making "
        "new ones: design variants of the model (v1.1) share v1's data and AlphaGenome calls",
    )
    genome_build: Literal["GRCh38"] = "GRCh38"
    seed: int
    data_dir: Path = Path("data")
    allow_degraded: bool = False
    clinvar: ClinVarConfig
    curated: CuratedConfig
    regions: RegionsConfig = RegionsConfig()
    variant_sets: VariantSetsConfig = VariantSetsConfig()
    evidence: EvidenceConfig = EvidenceConfig()
    circularity: CircularityConfig = CircularityConfig()
    alphagenome: AlphaGenomeConfig = AlphaGenomeConfig()
    measurement: MeasurementConfig = MeasurementConfig()
    model: ModelConfig = ModelConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    output: OutputConfig = OutputConfig()

    @model_validator(mode="after")
    def _upstream_is_another_run(self) -> RunConfig:
        if self.upstream_run == self.run_id:
            raise ValueError("upstream_run must name a different run")
        return self

    def run_for(self, step: str) -> str:
        """The run whose output folder holds ``step`` (the upstream run for Layers 0-3)."""
        if self.upstream_run and step in UPSTREAM_STEPS:
            return self.upstream_run
        return self.run_id


class Access(StrEnum):
    DOWNLOAD = "download"  # whole file fetched once into data/raw
    REMOTE_TABIX = "remote_tabix"  # region queries against a remote bgzip+tabix file
    REMOTE_BIGWIG = "remote_bigwig"  # region queries against a remote bigWig
    API = "api"  # programmatic API
    PACKAGE = "package"  # a pinned code dependency
    MANUAL = "manual"  # obtained by the user (e.g. needs registration), placed in data/raw


class SourceFile(_Strict):
    url: str | None = None  # None for manual sources
    name: str | None = None  # local file name; defaults to the URL's last path segment

    @model_validator(mode="after")
    def _has_url_or_name(self) -> SourceFile:
        if not (self.url or self.name):
            raise ValueError("a source file needs a url or a name")
        return self

    @property
    def filename(self) -> str:
        if self.name:
            return self.name
        assert self.url is not None
        return self.url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0]

    def lock_key(self, source: str) -> str:
        """Key in sources.lock.json: the URL, or ``manual:<source>/<name>``."""
        return self.url or f"manual:{source}/{self.filename}"


class Source(_Strict):
    name: str
    description: str
    homepage: str
    version: str
    licence: str
    access: Access
    used_by: tuple[str, ...]
    files: tuple[SourceFile, ...] = ()  # exact files for `download` sources
    regional: bool = False  # queried per panel region by `regvar fetch-regions`
    url_template: str | None = None  # e.g. ".../chr{chrom}.vcf.bgz" for remote region access

    @model_validator(mode="after")
    def _access_needs_location(self) -> Source:
        remote = {Access.REMOTE_TABIX, Access.REMOTE_BIGWIG}
        if self.access in remote and not self.url_template:
            raise ValueError(f"{self.name}: remote sources need a url_template")
        if self.regional and self.access is Access.DOWNLOAD:
            raise ValueError(f"{self.name}: regional sources are queried, not downloaded")
        for spec in self.files:
            if self.access is Access.MANUAL and (spec.url or not spec.name):
                raise ValueError(f"{self.name}: manual files have a name and no url")
            if self.access is Access.DOWNLOAD and not spec.url:
                raise ValueError(f"{self.name}: download files need a url")
        names = [f.filename for f in self.files]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.name}: duplicate local file names {names}")
        return self


class SourcesConfig(_Strict):
    sources: tuple[Source, ...]

    def get(self, name: str) -> Source:
        for source in self.sources:
            if source.name == name:
                return source
        raise KeyError(f"Unknown source {name!r}; see configs/sources.yaml")


def _load_yaml(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_run_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(_load_yaml(path))


def load_sources(path: Path) -> SourcesConfig:
    config = SourcesConfig.model_validate(_load_yaml(path))
    names = [source.name for source in config.sources]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate source names in {path}: {duplicates}")
    return config
