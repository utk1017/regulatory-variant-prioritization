"""Ablations, robustness checks and the temporal hold-out.

- Ablations refit the model with one part switched off (Layer 5) or the prior fixed at 10%
  (Layer 6), then calibrate and score exactly like the main run.
- Circularity exclusions drop labelled variants whose ClinVar record may rest on evidence the
  model also uses (cites the MPRA study; mentions functional or computational evidence).
- Label shuffle permutes labels within each gene and refits stage 2: discrimination should
  collapse to chance, or something leaks.
- Temporal hold-out: variants unlabelled in the current ClinVar release but labelled in a later
  one, scored by the model fitted on current labels.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from regvar.config import CalibrationConfig, ModelConfig
from regvar.l5_model import stage2
from regvar.l5_model.options import ModelOptions
from regvar.l5_model.pipeline import gene_table, run_model
from regvar.l6_calibration.run import calibrate_all

KEYS = ["variant_key", "gene_id"]
FIXED_PRIOR = 0.1
CIRCULARITY = {
    "exclude_mpra_cited": "cites_mpra",
    "exclude_functional_text": "functional_evidence_text",
    "exclude_computational_text": "computational_evidence_text",
}


def ablation_scores(
    name: str,
    measurements: pl.DataFrame,
    variants: pl.DataFrame,
    main_scores: pl.DataFrame | None,
    model: ModelConfig,
    calibration: CalibrationConfig,
    seed: int,
) -> pl.DataFrame:
    """keys, score, probability (calibrated posterior) for one ablation.

    ``main_scores`` (the main run's Layer 5 scores) is needed only by ``fixed_prior``.
    """
    if name == "fixed_prior":
        if main_scores is None:
            raise ValueError("the fixed_prior ablation needs the main run's scores")
        scores = main_scores.select(*KEYS, "score")
        calibration = calibration.model_copy(update={"prior_override": FIXED_PRIOR})
    else:
        outputs = run_model(measurements, variants, model, ModelOptions.ablation(name), seed)
        scores = outputs.predictions.select(*KEYS, "score")
    # ablation metrics use the posterior only, which comes from the full fit: the 1,000
    # bootstrap fits (hours per stratum) would change nothing here
    calibrated, _ = calibrate_all(
        variants.join(scores, on=KEYS), calibration, seed, bootstrap=False
    )
    return calibrated.select(*KEYS, "score", probability="posterior")


def circularity_subsets(labelled: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Labelled evaluation sets with possibly circular labels removed."""
    subsets = {
        name: labelled.filter(~pl.col(column).fill_null(False))
        for name, column in CIRCULARITY.items()
    }
    any_flag = pl.any_horizontal(pl.col(c).fill_null(False) for c in CIRCULARITY.values())
    subsets["exclude_all_circular"] = labelled.filter(~any_flag)
    return subsets


def shuffled_labels(variants: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Labels permuted within each gene (labelled variants only); independent of row order."""
    rng = np.random.default_rng(seed)
    parts = []
    for (_,), rows in variants.sort(KEYS).group_by("gene_id", maintain_order=True):
        labelled = rows["is_labelled"].fill_null(False).to_numpy()
        labels = rows["label"].to_numpy().copy()
        labels[labelled] = rng.permutation(labels[labelled])
        # unlabelled rows hold None, so numpy keeps Python objects: rebuild from a list
        parts.append(rows.with_columns(label=pl.Series(labels.tolist(), dtype=pl.Utf8)))
    return pl.concat(parts)


def label_shuffle_scores(
    variants: pl.DataFrame,
    effects: pl.DataFrame,
    model: ModelConfig,
    seed: int,
) -> pl.DataFrame:
    """Stage 2 refitted on within-gene shuffled labels (stage 1 never sees labels)."""
    shuffled = shuffled_labels(variants, seed)
    table = shuffled.join(effects, on=KEYS)
    out = stage2.leave_one_gene_out(table, gene_table(variants), model.stage2, ModelOptions(), seed)
    return out.predictions.select(*KEYS, "score").join(
        shuffled.select(*KEYS, shuffled_label="label"), on=KEYS
    )


def temporal_set(
    variants: pl.DataFrame, holdout: pl.DataFrame, scores: pl.DataFrame
) -> pl.DataFrame:
    """Variants without a label now but labelled P/B later; scored by the all-genes fit.

    ``holdout``: parsed later ClinVar release (variant_key, label).
    """
    later = (
        holdout.filter(pl.col("label").is_in(["pathogenic", "benign"]))
        .select("variant_key", later_label="label")
        .unique("variant_key")
    )
    return (
        variants.filter(~pl.col("is_labelled").fill_null(False))
        .join(later, on="variant_key")
        .join(scores.select(*KEYS, score="score_full", probability="p_full"), on=KEYS)
        .with_columns(label=pl.col("later_label"))
    )
