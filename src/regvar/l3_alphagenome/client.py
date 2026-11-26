"""The only module that talks to the AlphaGenome API (imported lazily: the SDK is network-only).

The key comes from ``ALPHAGENOME_API_KEY`` or a git-ignored ``.env`` file. It is never logged
or written: it is placed in the environment so the manifest guard can refuse any output
containing it, and error messages are scrubbed before they reach the cache.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ENV_VAR = "ALPHAGENOME_API_KEY"
# Recommended scorers requested in every call: local activity, gene expression, polyadenylation
# and the three splicing outputs. Each returns all tracks of the call's condition.
SCORERS = (
    "DNASE",
    "ATAC",
    "CAGE",
    "RNA_SEQ",
    "POLYADENYLATION",
    "SPLICE_SITES",
    "SPLICE_SITE_USAGE",
    "SPLICE_JUNCTIONS",
)
# gRPC status codes worth retrying with backoff.
TRANSIENT_CODES = frozenset(
    {"UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "ABORTED", "INTERNAL"}
)


def load_api_key(env_file: Path = Path(".env")) -> str:
    """The API key from the environment or ``env_file`` (KEY=VALUE lines)."""
    key = os.environ.get(ENV_VAR, "").strip()
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == ENV_VAR:
                key = value.strip().strip("'\"")
    if not key:
        raise RuntimeError(f"Set {ENV_VAR} in the environment or in {env_file} (git-ignored).")
    os.environ[ENV_VAR] = key  # lets the manifest guard detect accidental leaks
    return key


def scrub(text: str) -> str:
    """Remove the API key from a message."""
    key = os.environ.get(ENV_VAR, "")
    return text.replace(key, "***") if len(key) >= 8 else text


def is_transient(error: BaseException) -> bool:
    """True for API errors that a later retry may fix (rate limits, outages, timeouts)."""
    code = getattr(error, "code", None)
    status = code() if callable(code) else None
    return getattr(status, "name", "") in TRANSIENT_CODES


def sdk_version() -> str:
    import alphagenome

    return str(getattr(alphagenome, "__version__", "unknown"))


class AlphaGenomeScorer:
    """Callable that scores one planned call and returns the cache's score rows."""

    def __init__(self, api_key: str, model_version: str) -> None:
        from alphagenome.models.v2 import dna_client, variant_scorers

        self._client = dna_client.create(
            api_key, model_version=dna_client.ModelVersion[model_version]
        )
        recommended = variant_scorers.RECOMMENDED_VARIANT_SCORERS
        self._scorers = [recommended[name] for name in SCORERS]

    def supported_conditions(self) -> pl.DataFrame:
        return pl.from_pandas(self._client.supported_conditions())

    def __call__(self, call: Mapping[str, Any]) -> pl.DataFrame:
        from alphagenome.data import genome

        chrom = f"chr{call['chrom']}"
        variant = genome.Variant(chrom, int(call["pos"]), call["ref"], call["alt"])
        interval = genome.Interval(chrom, int(call["window_start"]), int(call["window_end"]))
        scores = self._client.score_variant(
            interval, variant, condition=call["condition"], variant_scorers=self._scorers
        )
        return target_rows(scores, call["gene_id"])


def _text(values: Any) -> list[str | None]:
    """Strings from a pandas column; missing values (NaN / NA) become None."""
    return [None if value is None or value != value else str(value) for value in values]


def target_rows(scores: Sequence[Any], target_gene: str) -> pl.DataFrame:
    """Score rows for the target gene (gene-level scorers) and the local scorers.

    Reads each scorer's AnnData directly: X is genes (or junctions) x tracks, ``obs`` describes
    the genes, ``var`` the tracks. Equivalent to the SDK's ``tidy_scores`` (with its default
    strand matching) restricted to the target gene, without expanding every gene in the window.
    """
    frames = []
    for adata in scores:
        matrix = np.asarray(adata.X, dtype=np.float64)
        if matrix.shape[0] == 0:
            continue
        scorer = adata.uns["variant_scorer"]
        var = adata.var
        track_strand = np.asarray(_text(var["strand"]), dtype=object)
        obs = adata.obs
        if "gene_id" in obs.columns:
            genes = np.asarray([str(g).split(".")[0] for g in obs["gene_id"]])
            rows = np.flatnonzero(genes == target_gene)
            if rows.size == 0:
                continue
            gene_strands = np.asarray(_text(obs["strand"]), dtype=object)[rows]
            gene = target_gene
        elif matrix.shape[0] == 1 and obs.empty:
            rows, gene_strands, gene = np.array([0]), np.array([None], dtype=object), None
        else:
            continue  # e.g. CpG-indexed scores: not used
        for row, gene_strand in zip(rows, gene_strands, strict=True):
            mismatched = ((gene_strand == "+") & (track_strand == "-")) | (
                (gene_strand == "-") & (track_strand == "+")
            )
            keep = ~mismatched
            frames.append(
                pl.DataFrame(
                    {
                        "score_gene_id": [gene] * int(keep.sum()),
                        "output_type": [scorer.requested_output.name] * int(keep.sum()),
                        "variant_scorer": [str(scorer)] * int(keep.sum()),
                        "track_name": np.asarray(_text(var["name"]), dtype=object)[keep].tolist(),
                        "track_strand": track_strand[keep].tolist(),
                        "imputation_mode": np.asarray(_text(var["imputation_mode"]), dtype=object)[
                            keep
                        ].tolist(),
                        "raw_score": matrix[row][keep],
                    },
                    schema=ROW_SCHEMA,
                )
            )
    return pl.concat(frames) if frames else pl.DataFrame(schema=ROW_SCHEMA)


ROW_SCHEMA = pl.Schema(
    {
        "score_gene_id": pl.Utf8(),
        "output_type": pl.Utf8(),
        "variant_scorer": pl.Utf8(),
        "track_name": pl.Utf8(),
        "track_strand": pl.Utf8(),
        "imputation_mode": pl.Utf8(),
        "raw_score": pl.Float64(),
    }
)
