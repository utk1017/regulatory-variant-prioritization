from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import pytest

from regvar.l3_alphagenome import client, conditions, plan, records
from regvar.l3_alphagenome.cache import CallStatus, ScoreCache
from regvar.l3_alphagenome.scoring import Retry, run_calls
from regvar.l3_alphagenome.windows import place_window
from regvar.ontology import Ontology
from regvar.rules import validate_evidence

OBS, SUP, EXP = "observed", "imputed_supported", "imputed_exploratory"
SUPPORTED = pl.DataFrame(
    {
        "condition": [
            "CL:0000182",
            "UBERON:0002107",
            "UBERON:0002371_CL:0000765",
            "EFO:0002067",
            "UBERON:0002371",
        ],
        "biosample_name": ["hepatocyte", "liver", "bone marrow erythroblast", "K562", "marrow"],
        "dnase": [OBS, OBS, SUP, OBS, EXP],
        "atac": [SUP, SUP, SUP, OBS, EXP],
        "cage": [EXP, EXP, EXP, OBS, EXP],
        "rna_seq": [OBS, OBS, SUP, OBS, EXP],
        "splice_sites": [EXP, OBS, EXP, OBS, EXP],
        "splice_site_usage": [EXP, OBS, EXP, OBS, EXP],
        "splice_junctions": [EXP, OBS, EXP, OBS, EXP],
    }
)
CURATED = pl.DataFrame(
    {
        "context_curie": ["CL:0000765", "UBERON:0001844"],
        "context_label": ["erythroblast", "cochlea"],
        "condition": ["UBERON:0002371_CL:0000765", ""],
        "condition_label": ["bone marrow erythroblast", ""],
        "match_quality": ["exact", "none"],
        "rationale": ["adult erythropoiesis", "no inner-ear condition"],
    }
)
ONTOLOGY = Ontology([{"CL:0000182": {"UBERON:0002107"}}])  # hepatocyte part_of liver
GENE_CONTEXTS = pl.DataFrame(
    {
        "gene_id": ["G_LIVER", "G_LIVER", "G_RED"],
        "context_curie": ["CL:0000182", "UBERON:0001844", "CL:0000765"],
        "relevance": ["primary", "secondary", "primary"],
    }
)
CONTEXT_MAP = pl.DataFrame(
    {
        "context_curie": ["local:HEL"],
        "alphagenome_ontology_curie": ["EFO:0002067"],
        "match_quality": ["proxy"],
    }
)


def _write_curated(tmp_path: Path, table: pl.DataFrame) -> Path:
    path = tmp_path / "alphagenome_conditions.tsv"
    table.write_csv(path, separator="\t")
    return path


# ---------------------------------------------------------------- windows


def test_window_is_centred_when_the_gene_fits() -> None:
    assert place_window(1_000_000, 990_000, 1_010_000, 990_000, 100_000, 1_000) == (
        950_000,
        1_050_000,
        "full_gene",
    )


def test_window_shifts_to_hold_a_distal_gene() -> None:
    # ZRS-like: element ~980 kb from its gene, window 1,048,576 bp, 16 kb margins
    placed = place_window(156_791_133, 155_798_980, 155_813_463, 155_812_463, 1_048_576, 16_384)
    assert placed is not None
    start, end, coverage = placed
    assert (end - start, coverage) == (1_048_576, "full_gene")
    assert start <= 155_798_980 - 1 - 16_384
    assert end >= 156_791_133 + 16_384


def test_long_genes_keep_the_tss_or_the_nearest_stretch() -> None:
    # DMD-like 2 Mb gene: TSS within reach -> tss; deep intronic far from the TSS -> partial
    near_tss = place_window(1_500_000, 1_000_000, 3_000_000, 1_000_000, 1_048_576, 16_384)
    assert near_tss is not None and near_tss[2] == "tss"
    deep = place_window(2_500_000, 1_000_000, 3_000_000, 1_000_000, 1_048_576, 16_384)
    assert deep is not None and deep[2] == "partial_gene"
    assert deep[0] == 2_500_000 - 1_048_576 // 2  # centred on the variant


def test_no_window_when_variant_and_gene_are_too_far_apart() -> None:
    assert place_window(3_000_000, 1_000_000, 1_010_000, 1_000_000, 1_048_576, 16_384) is None


# ---------------------------------------------------------------- conditions


def test_conditions_exact_curated_and_unmatched(tmp_path: Path) -> None:
    curated = conditions.load_curated(_write_curated(tmp_path, CURATED), SUPPORTED)
    matched = conditions.match(
        ["CL:0000182", "CL:0000765", "UBERON:0001844", "CL:9999999"], SUPPORTED, curated
    )
    rows = {r["context_curie"]: r for r in matched.iter_rows(named=True)}
    assert rows["CL:0000182"]["condition"] == "CL:0000182"
    assert rows["CL:0000182"]["how"] == "exact"
    assert rows["CL:0000765"]["condition"] == "UBERON:0002371_CL:0000765"
    assert rows["UBERON:0001844"]["condition"] is None
    assert rows["CL:9999999"]["how"] == "unmatched"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"condition": ["NOT:OFFERED", ""]}, "does not offer"),
        ({"match_quality": ["exact", "exact"]}, "empty condition"),
        ({"match_quality": ["great", "none"]}, "match_quality"),
    ],
)
def test_curated_conditions_are_validated(
    tmp_path: Path, change: dict[str, list[str]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        conditions.load_curated(
            _write_curated(
                tmp_path, CURATED.with_columns(**{k: pl.Series(v) for k, v in change.items()})
            ),
            SUPPORTED,
        )


def test_worst_quality_orders_exact_parent_proxy_none() -> None:
    assert conditions.worst_quality("exact", "proxy", "parent") == "proxy"
    assert conditions.worst_quality("exact", None) == "none"


def test_splicing_fallback_walks_to_the_nearest_tissue_with_usable_tracks(tmp_path: Path) -> None:
    curated = conditions.load_curated(_write_curated(tmp_path, CURATED), SUPPORTED)
    matched = conditions.match(GENE_CONTEXTS["context_curie"], SUPPORTED, curated)
    fallback = conditions.splicing_fallback(GENE_CONTEXTS, matched, SUPPORTED, ONTOLOGY)
    assert fallback.rows() == [("G_LIVER", "UBERON:0002107", "CL:0000182", "parent")]
    # a gene whose contexts lead nowhere falls back to its most-expressing usable tissue
    expression = pl.DataFrame(
        {
            "gene_id": ["G_RED", "G_RED", "G_RED"],
            "uberon": ["UBERON:0002107", "UBERON:0002371", "UBERON:9999999"],
            "tpm": [5.0, 900.0, 1000.0],
        }
    )
    with_expression = conditions.splicing_fallback(
        GENE_CONTEXTS, matched, SUPPORTED, ONTOLOGY, expression
    )
    assert ("G_RED", "UBERON:0002107", "gtex:max_tpm", "proxy") in with_expression.rows()


# ---------------------------------------------------------------- plan


def _plan(tmp_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    queues = pl.DataFrame(
        {
            "variant_key": ["1-1000-A-G"] * 3 + ["2-5000-C-T"] * 3,
            "gene_id": ["G_LIVER"] * 3 + ["G_RED"] * 3,
            "alphagenome_modality": [
                "alphagenome_activity",
                "alphagenome_expression",
                "alphagenome_splicing",
            ]
            * 2,
            "fills": [""] * 6,
            "purpose": ["gap"] * 3 + ["calibration", "gap", "gap"],
        }
    )
    evidence = pl.DataFrame(
        {
            "variant_key": ["2-5000-C-T"],
            "gene_id": ["G_RED"],
            "modality": ["mpra"],
            "status": ["tested_null"],
            "context_curie": ["local:HEL"],
        }
    )
    curated = conditions.load_curated(_write_curated(tmp_path, CURATED), SUPPORTED)
    lab = plan.lab_contexts(evidence)
    needed = set(GENE_CONTEXTS["context_curie"]) | {"EFO:0002067"}
    matched = conditions.match(needed, SUPPORTED, curated)
    fallback = conditions.splicing_fallback(GENE_CONTEXTS, matched, SUPPORTED, ONTOLOGY)
    planned = plan.requests(queues, GENE_CONTEXTS, lab, matched, CONTEXT_MAP, SUPPORTED, fallback)
    variants = pl.DataFrame(
        {
            "variant_key": ["1-1000-A-G", "2-5000-C-T"],
            "gene_id": ["G_LIVER", "G_RED"],
            "chrom": ["1", "2"],
            "pos": [1_000_000, 5_000_000],
            "ref": ["A", "C"],
            "alt": ["G", "T"],
        }
    )
    spans = pl.DataFrame(
        {
            "gene_id": ["G_LIVER", "G_RED"],
            "start": [990_000, 4_990_000],
            "end": [1_010_000, 5_010_000],
            "tss": [990_000, 5_010_000],
        }
    )
    return plan.calls(planned, plan.windows(variants, spans, 131_072, 1_000))


def test_plan_requests_cover_disease_and_lab_contexts(tmp_path: Path) -> None:
    planned, unique_calls = _plan(tmp_path)
    by = {
        (r["gene_id"], r["alphagenome_modality"], r["context_curie"]): r
        for r in planned.iter_rows(named=True)
    }
    # hepatocyte: activity / expression usable; splicing falls back to liver at parent quality
    assert by[("G_LIVER", "alphagenome_splicing", "CL:0000182")]["condition"] == "UBERON:0002107"
    assert by[("G_LIVER", "alphagenome_splicing", "CL:0000182")]["match_quality"] == "parent"
    # cochlea: curated as unavailable
    assert by[("G_LIVER", "alphagenome_activity", "UBERON:0001844")]["unscored"] == "no_condition"
    # erythroblast composite: splicing exploratory and no fallback
    assert by[("G_RED", "alphagenome_splicing", "CL:0000765")]["unscored"] == "exploratory_only"
    # lab context: HEL -> K562 tracks, proxy quality, only for the modality the lab result fills
    lab = by[("G_RED", "alphagenome_activity", "local:HEL")]
    assert (lab["condition"], lab["match_quality"], lab["role"]) == ("EFO:0002067", "proxy", "lab")
    assert ("G_RED", "alphagenome_expression", "local:HEL") not in by
    # one call per variant and condition, primary contexts first
    assert sorted(unique_calls["condition"]) == [
        "CL:0000182",
        "EFO:0002067",
        "UBERON:0002107",
        "UBERON:0002371_CL:0000765",
    ]
    assert unique_calls["priority"].to_list() == sorted(unique_calls["priority"].to_list())


# ---------------------------------------------------------------- scoring + records


def _fake_rows(call: Mapping[str, Any]) -> pl.DataFrame:
    gene = call["gene_id"]
    return pl.DataFrame(
        {
            "score_gene_id": [None, None, None, gene, gene, gene, gene, gene, "OTHER"],
            "output_type": [
                "DNASE",
                "DNASE",
                "CAGE",
                "RNA_SEQ",
                "RNA_SEQ",
                "RNA_SEQ",
                "SPLICE_SITES",
                "RNA_SEQ",
                "RNA_SEQ",
            ],
            "variant_scorer": ["CenterMaskScorer"] * 3
            + ["GeneMaskLFCScorer"] * 2
            + [
                "PolyadenylationScorer()",
                "GeneMaskSplicingScorer",
                "GeneMaskLFCScorer",
                "GeneMaskLFCScorer",
            ],
            "track_name": [f"t{i}" for i in range(9)],
            "track_strand": ["."] * 9,
            "imputation_mode": [OBS, SUP, EXP, OBS, OBS, OBS, OBS, EXP, OBS],
            "raw_score": [-1.0, -3.0, 9.0, -0.5, -0.7, 0.2, 0.05, 50.0, 7.0],
        }
    )


class TransientError(Exception):
    def code(self) -> Any:
        return type("Code", (), {"name": "UNAVAILABLE"})()


def test_scoring_retries_transient_errors_and_resumes_from_the_cache(tmp_path: Path) -> None:
    _, unique_calls = _plan(tmp_path)
    cache = ScoreCache(tmp_path / "cache")
    attempts: dict[str, int] = {}

    def flaky(call: Mapping[str, Any]) -> pl.DataFrame:
        key = f"{call['variant_key']}|{call['condition']}"
        attempts[key] = attempts.get(key, 0) + 1
        if call["condition"] == "EFO:0002067":
            raise ValueError("bad request")  # permanent: recorded as failed, not retried
        if attempts[key] == 1:
            raise TransientError("try again")
        return _fake_rows(call)

    kwargs: dict[str, Any] = {
        "sdk_version": "test",
        "workers": 2,
        "batch_size": 2,
        "retry": Retry(max_attempts=3),
        "is_transient": client.is_transient,
        "sleep": lambda _: None,
        "log": lambda _: None,
    }
    first = run_calls(unique_calls, cache, flaky, **kwargs)
    assert (first.ok, first.failed) == (3, 1)
    assert attempts["2-5000-C-T|EFO:0002067"] == 1
    second = run_calls(unique_calls, cache, _fake_rows, **kwargs)
    assert (second.already_done, second.attempted, second.ok) == (3, 1, 1)
    assert cache.completed().height == 4


def test_records_average_usable_tracks_and_explain_every_absence(tmp_path: Path) -> None:
    planned, unique_calls = _plan(tmp_path)
    cache = ScoreCache(tmp_path / "cache")
    skipped = unique_calls.filter(pl.col("condition") == "EFO:0002067")
    run_calls(
        unique_calls.join(skipped, on=plan.CALL_KEYS, how="anti"),
        cache,
        _fake_rows,
        sdk_version="test",
        log=lambda _: None,
    )
    evidence = validate_evidence(
        records.build_records(
            planned,
            records.summarise(cache.scores()),
            unique_calls,
            cache.calls(),
            dataset_version="test",
        )
    )
    liver = evidence.filter(
        (pl.col("gene_id") == "G_LIVER") & (pl.col("context_curie") == "CL:0000182")
    )
    effects = dict(liver.select("channel", "effect").rows())
    assert effects["dnase"] == pytest.approx(-2.0)  # observed + supported tracks
    assert "cage" not in effects  # exploratory only
    assert effects["rna_seq"] == pytest.approx(-0.6)  # target gene, exploratory track dropped
    assert effects["polyadenylation"] == pytest.approx(0.2)
    assert effects["splice_sites"] == pytest.approx(0.05)  # from the liver fallback call
    extra = json.loads(liver.filter(pl.col("channel") == "rna_seq")["extra"][0])
    assert extra["signed"] is True and extra["imputation"] == "observed"
    reasons = {
        (r["gene_id"], r["modality"], r["context_curie"]): r["absence_reason"]
        for r in evidence.filter(pl.col("status") == "absent").iter_rows(named=True)
    }
    assert reasons[("G_LIVER", "alphagenome_activity", "UBERON:0001844")] == "not_covered"
    assert reasons[("G_RED", "alphagenome_splicing", "CL:0000765")] == "not_covered"
    assert reasons[("G_RED", "alphagenome_activity", "local:HEL")] == "query_failed"
    assert set(evidence["source_type"]) == {"computational"}


# ---------------------------------------------------------------- client helpers


def test_api_key_comes_from_env_file_and_is_scrubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(client.ENV_VAR, raising=False)
    env = tmp_path / ".env"
    env.write_text(f'OTHER=1\n{client.ENV_VAR}="secret-key-123456"\n', encoding="utf-8")
    assert client.load_api_key(env) == "secret-key-123456"
    assert client.scrub("failed for secret-key-123456") == "failed for ***"
    monkeypatch.delenv(client.ENV_VAR)
    with pytest.raises(RuntimeError, match=client.ENV_VAR):
        client.load_api_key(tmp_path / "missing.env")


def test_transient_errors_are_recognised_by_status_code() -> None:
    assert client.is_transient(TransientError())
    assert not client.is_transient(ValueError("x"))


def test_failed_calls_are_not_completed(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path)
    call = {
        "variant_key": "v",
        "gene_id": "g",
        "condition": "c",
        "window_start": 1,
        "window_end": 2,
    }
    cache.write(
        pl.DataFrame(
            [
                call
                | {
                    "status": CallStatus.FAILED,
                    "error": "x",
                    "n_rows": 0,
                    "attempts": 1,
                    "sdk_version": "t",
                    "scored_utc": "2026-01-01T00:00:00",
                }
            ]
        ),
        pl.DataFrame(),
    )
    assert cache.completed().is_empty()
    assert cache.calls().height == 1


def test_target_rows_read_anndata_like_the_sdk_tidy_function() -> None:
    import enum
    from types import SimpleNamespace

    import numpy as np

    class Output(enum.Enum):
        RNA_SEQ = 1
        DNASE = 2

    class Scorer:
        def __init__(self, output: Output, label: str) -> None:
            self.requested_output, self.label = output, label

        def __str__(self) -> str:
            return self.label

    tracks = pd.DataFrame(
        {"name": ["plus", "minus", "both"], "strand": ["+", "-", "."], "imputation_mode": [OBS] * 3}
    )
    gene_scores = SimpleNamespace(
        X=np.array([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]], dtype=np.float32),
        obs=pd.DataFrame({"gene_id": ["ENSG01.4", "ENSG02.1"], "strand": ["+", "-"]}),
        var=tracks,
        uns={"variant_scorer": Scorer(Output.RNA_SEQ, "GeneMaskLFCScorer()")},
    )
    local_scores = SimpleNamespace(
        X=np.array([[0.5, float("nan"), -0.5]], dtype=np.float32),
        obs=pd.DataFrame(),
        var=tracks.assign(strand=[".", ".", "."], imputation_mode=[OBS, SUP, None]),
        uns={"variant_scorer": Scorer(Output.DNASE, "CenterMaskScorer()")},
    )
    empty_scores = SimpleNamespace(
        X=np.zeros((0, 3)), obs=pd.DataFrame(), var=tracks, uns={"variant_scorer": None}
    )
    rows = client.target_rows([gene_scores, local_scores, empty_scores], "ENSG01")
    gene = rows.filter(pl.col("output_type") == "RNA_SEQ")
    assert gene.select("track_name", "raw_score").rows() == [("plus", 1.0), ("both", 3.0)]
    assert gene["score_gene_id"].unique().to_list() == ["ENSG01"]
    local = rows.filter(pl.col("output_type") == "DNASE")
    assert local["score_gene_id"].null_count() == 3
    assert local["imputation_mode"].to_list() == [OBS, SUP, None]
    assert client.target_rows([gene_scores], "ENSG99").is_empty()


def test_a_late_failure_in_a_large_batch_is_recorded(tmp_path: Path) -> None:
    calls = pl.DataFrame(
        {
            "variant_key": [f"1-{i}-A-G" for i in range(150)],
            "gene_id": ["G"] * 150,
            "condition": ["CL:0000182"] * 150,
            "window_start": [0] * 150,
            "window_end": [100] * 150,
            "chrom": ["1"] * 150,
            "pos": list(range(150)),
            "ref": ["A"] * 150,
            "alt": ["G"] * 150,
        }
    )

    def fail_last(call: Mapping[str, Any]) -> pl.DataFrame:
        if call["pos"] == 149:
            raise ValueError("deadline")
        return _fake_rows(call)

    cache = ScoreCache(tmp_path)
    summary = run_calls(
        calls, cache, fail_last, sdk_version="t", batch_size=150, log=lambda _: None
    )
    assert (summary.ok, summary.failed) == (149, 1)
    assert cache.calls().filter(pl.col("status") == "failed")["error"].to_list() == [
        "ValueError: deadline"
    ]
