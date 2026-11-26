"""Shared builders for test data."""

from __future__ import annotations

from typing import Any


def record(**overrides: Any) -> dict[str, Any]:
    """A valid MPRA observed-positive EvidenceRecord row; override fields per test."""
    row: dict[str, Any] = {
        "variant_key": "11-5227002-T-C",
        "gene_id": "ENSG00000244734",
        "modality": "mpra",
        "channel": "kircher_mpra:HBB",
        "source_type": "experimental",
        "dataset": "kircher_mpra",
        "dataset_version": "2019",
        "context_curie": "CVCL:2481",
        "context_label": "HEL 92.1.7",
        "species": "human",
        "effect": -1.2,
        "se": 0.1,
        "pvalue": 1e-6,
        "resolution": "allele",
        "status": "observed_positive",
    }
    row.update(overrides)
    return row
