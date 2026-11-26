"""A small simulated panel for Layer 4-7 tests: known effects, measurements and labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from regvar.config import ModelConfig, Stage1Config, Stage2Config
from regvar.l4_measurement.measurements import COVARIATES, LATENT_INDEX

__all__ = ["GENES", "Path", "fast_model_config", "panel"]

GENES = {
    "G_LOF1": "loss_of_function",
    "G_LOF2": "loss_of_function",
    "G_GOF": "gain_of_function",
    "G_UNK": "unknown",
}


def fast_model_config() -> ModelConfig:
    return ModelConfig(
        stage1=Stage1Config(
            folds=2,
            steps=150,
            learning_rate=0.05,
            final_learning_rate=0.005,
            draws=20,
            restarts=2,
        ),
        stage2=Stage2Config(inference="svi", svi_steps=150, samples=50, draws=20),
    )


def _row(**values: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "channel": "c",
        "kind": "lab",
        "latent": "expression",
        "signed": True,
        "tier": 1,
        "context_curie": "CL:0000182",
        "relevance": "primary",
        "relevance_level": 0,
        "se": 0.2,
        "se_y": 0.2,
        "status": "observed_positive",
        "power": 1.0,
        "weight": 1.0,
        "scoring_use": True,
        "training_only": False,
        **dict.fromkeys(COVARIATES, 0.0),
    }
    base |= values
    base["latent_index"] = LATENT_INDEX[base["latent"]]
    base["group"] = base.get("group", base["modality"])
    base["y"] = base.get("y", base["effect"])
    return base


def panel(n_per_gene: int = 30, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(measurements, variants). Pathogenic = large effect in the gene's disease direction."""
    rng = np.random.default_rng(seed)
    records, variants = [], []
    for gene, mechanism in GENES.items():
        direction = {"loss_of_function": -1, "gain_of_function": 1, "unknown": 0}[mechanism]
        for i in range(n_per_gene):
            key = f"{gene}-{i}"
            expression = float(rng.normal())
            disease_effect = abs(expression) if direction == 0 else direction * expression
            labelled = i % 3 != 2
            label = ("pathogenic" if disease_effect > 0.7 else "benign") if labelled else None
            variants.append(
                {
                    "variant_key": key,
                    "gene_id": gene,
                    "region_class": "promoter" if i % 2 else "utr5",
                    "tss_distance": -100 * i,
                    "label": label,
                    "is_labelled": labelled,
                    "is_population": not labelled,
                    "is_vus": False,
                    "is_saturation": False,
                    "in_scope": True,
                    "stratum": "rich" if i % 2 else "sparse",
                    "phylop": float(rng.normal(1.0 + disease_effect, 1.0)),
                    "mechanism": mechanism,
                    "inheritance": "AD",
                    "scope": "in_scope",
                    "phaplo": 0.5,
                    "ptriplo": 0.2,
                    "hi_score": "3",
                    "ts_score": "0",
                    "loeuf": 0.4,
                    "gene_symbol": gene,
                    "cites_mpra": False,
                    "functional_evidence_text": False,
                    "computational_evidence_text": False,
                    "clinvar_id": None,
                    "chrom": "1",
                    "pos": 1000 + i,
                    "ref": "A",
                    "alt": "G",
                }
            )
            if i % 2:  # lab measurement on half the variants
                effect = expression + float(rng.normal(0, 0.2))
                records.append(
                    _row(variant_key=key, gene_id=gene, modality="mpra_utr", effect=effect)
                )
            records.append(
                _row(
                    variant_key=key,
                    gene_id=gene,
                    modality="alphagenome_expression",
                    group="alphagenome_expression:rna_seq",
                    channel="rna_seq",
                    kind="alphagenome",
                    tier=4,
                    se=None,
                    se_y=0.0,
                    effect=0.8 * expression + float(rng.normal(0, 0.4)),
                    scoring_use=not i % 2,  # gap only where no lab result
                )
            )
    measurements = pl.DataFrame(records, infer_schema_length=None)
    return measurements, pl.DataFrame(variants, infer_schema_length=None)
