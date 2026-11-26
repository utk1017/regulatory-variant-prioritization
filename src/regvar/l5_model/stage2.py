"""Stage 2: "is that disruption pathogenic for this gene?" as hierarchical logistic regression.

    logit P(pathogenic) = alpha[gene] + b_act * D_act + b_expr * D_expr + b_splice * F_splice
                          + b_cons * phyloP + region effect
    D = -F for loss-of-function genes (a decrease is the disease direction), +F for
        gain-of-function genes, |F| when the mechanism is unknown
    alpha[gene] = mu + gene covariates . gamma + tau * eps   (dosage, inheritance, mechanism)

Stage-1 uncertainty is propagated: each F is a latent N(mean, sd) from stage 1. Fitted on
labelled variants of in-scope genes only. Scores are leave-one-gene-out: a gene's variants are
scored by a model that never saw that gene, so a held-out gene's intercept comes from the
population of genes. Genes without labels (and genes outside the mechanism scope) are scored by
the fit on all genes, which never saw them either.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import polars as pl
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal

from regvar.config import Stage2Config
from regvar.l5_model.options import ModelOptions, release_compiled
from regvar.schema import REGULATORY_CLASSES

KEYS = ["variant_key", "gene_id"]
REGIONS = tuple(sorted(r.value for r in REGULATORY_CLASSES))
DIRECTION = {"loss_of_function": -1.0, "gain_of_function": 1.0, "unknown": 0.0}
EFFECTS = ("activity", "expression", "splicing")
GLOBAL_SITES = ("mu", "tau_gene", "gamma", "gene_eps", "beta", "tau_region", "region_eps")
Array = Any


def gene_covariates(genes: pl.DataFrame) -> tuple[pl.DataFrame, tuple[str, ...]]:
    """Gene-level covariates over all panel genes (label-free, so computed once).

    Continuous dosage / constraint scores are standardised with missing values at the mean plus
    a missingness indicator (X-linked genes have no pHaplo / LOEUF). Columns: gene_id + names.
    """
    table = genes.select(
        "gene_id",
        "mechanism",
        "inheritance",
        *(pl.col(c).cast(pl.Float64) for c in ("phaplo", "ptriplo", "loeuf")),
        hi=pl.col("hi_score").cast(pl.Utf8),
        ts=pl.col("ts_score").cast(pl.Utf8),
    ).unique("gene_id", keep="first")
    continuous = {
        c: ((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).fill_null(0.0).fill_nan(0.0)
        for c in ("phaplo", "ptriplo", "loeuf")
    }
    features = {
        **continuous,
        "dosage_missing": pl.col("phaplo").is_null().cast(pl.Float64),
        "hi_sufficient": (pl.col("hi") == "3").cast(pl.Float64).fill_null(0.0),
        "ts_sufficient": (pl.col("ts") == "3").cast(pl.Float64).fill_null(0.0),
        **{
            f"inheritance_{m}": (pl.col("inheritance") == m).cast(pl.Float64)
            for m in ("AR", "SD", "XL")
        },
        **{
            f"mechanism_{m}": (pl.col("mechanism") == m).cast(pl.Float64)
            for m in ("gain_of_function", "unknown")
        },
    }
    out = table.select("gene_id", **features).sort("gene_id")
    return out, tuple(features)


@dataclass(frozen=True)
class Stage2Data:
    keys: pl.DataFrame
    arrays: dict[str, np.ndarray]
    gene_matrix: np.ndarray  # (n_genes, n_covariates), rows in ``genes`` order
    genes: tuple[str, ...]

    @property
    def n(self) -> int:
        return self.keys.height


@dataclass(frozen=True)
class ConservationScale:
    mean: float
    sd: float

    @classmethod
    def from_values(cls, values: pl.Series) -> ConservationScale:
        clean = values.cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
        sd = float(np.std(clean, ddof=1)) if len(clean) > 1 else 1.0
        return cls(float(np.mean(clean)) if len(clean) else 0.0, sd if sd > 0 else 1.0)


def prepare(
    table: pl.DataFrame,
    genes: pl.DataFrame,
    conservation: ConservationScale,
) -> Stage2Data:
    """``table``: variant table joined with stage-1 effects; ``genes``: gene_covariates output."""
    gene_ids = tuple(genes["gene_id"].to_list())
    index = {g: i for i, g in enumerate(gene_ids)}
    region_index = {r: i for i, r in enumerate(REGIONS)}
    arrays = {
        "gene": np.array([index[g] for g in table["gene_id"]], dtype=np.int32),
        "region": np.array(
            [region_index.get(r, 0) for r in table["region_class"].fill_null(REGIONS[0])],
            dtype=np.int32,
        ),
        "mean": table.select(f"{e}_mean" for e in EFFECTS).to_numpy().astype(np.float32),
        "sd": table.select(f"{e}_sd" for e in EFFECTS).to_numpy().astype(np.float32),
        "direction": table["mechanism"]
        .replace_strict(DIRECTION, default=0.0, return_dtype=pl.Float64)
        .to_numpy()
        .astype(np.float32),
        "conservation": (
            ((table["phylop"].cast(pl.Float64) - conservation.mean) / conservation.sd)
            .fill_null(0.0)
            .fill_nan(0.0)
            .to_numpy()
            .astype(np.float32)
        ),
    }
    return Stage2Data(
        table.select(KEYS),
        arrays,
        genes.drop("gene_id").to_numpy().astype(np.float32),
        gene_ids,
    )


def linear_predictor(
    params: Mapping[str, Array],
    effects: Array,
    d: Mapping[str, Array],
    gene_matrix: Array,
    options: ModelOptions,
) -> Array:
    """eta for every posterior draw (leading axis) or a single parameter set."""
    activity, expression, splicing = effects[..., 0], effects[..., 1], effects[..., 2]
    if options.no_direction:
        d_act, d_expr = jnp.abs(activity), jnp.abs(expression)
    else:
        unknown = d["direction"] == 0
        d_act = jnp.where(unknown, jnp.abs(activity), d["direction"] * activity)
        d_expr = jnp.where(unknown, jnp.abs(expression), d["direction"] * expression)
    beta = params["beta"]
    alpha = (
        params["mu"][..., None]
        + jnp.einsum("...p,gp->...g", params["gamma"], gene_matrix)
        + params["tau_gene"][..., None] * params["gene_eps"]
    )
    region = params["tau_region"][..., None] * params["region_eps"]
    conservation = 0.0 if options.no_conservation else d["conservation"]
    return (
        alpha[..., d["gene"]]
        + beta[..., 0:1] * d_act
        + beta[..., 1:2] * d_expr
        + beta[..., 2:3] * splicing
        + beta[..., 3:4] * conservation
        + region[..., d["region"]]
    )


def make_model(
    n: int, n_genes: int, n_covariates: int, options: ModelOptions
) -> Callable[..., None]:
    def model(d: Mapping[str, Array], gene_matrix: Array, labels: Array | None = None) -> None:
        params = {
            "mu": numpyro.sample("mu", dist.Normal(-2.0, 1.5)),
            "tau_gene": numpyro.sample("tau_gene", dist.HalfNormal(1.0)),
            "gamma": numpyro.sample(
                "gamma", dist.Normal(0.0, 0.5).expand([n_covariates]).to_event(1)
            ),
            "gene_eps": numpyro.sample(
                "gene_eps", dist.Normal(0.0, 1.0).expand([n_genes]).to_event(1)
            ),
            "beta": numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([4]).to_event(1)),
            "tau_region": numpyro.sample("tau_region", dist.HalfNormal(1.0)),
            "region_eps": numpyro.sample(
                "region_eps", dist.Normal(0.0, 1.0).expand([len(REGIONS)]).to_event(1)
            ),
        }
        with numpyro.plate("variants", n):
            eps = numpyro.sample("effect_eps", dist.Normal(0.0, 1.0).expand([3]).to_event(1))
            effects = d["mean"] + d["sd"] * eps
            eta = linear_predictor(params, effects, d, gene_matrix, options)
            numpyro.sample("label", dist.Bernoulli(logits=eta), obs=labels)

    return model


def fit(
    data: Stage2Data,
    labels: np.ndarray,
    config: Stage2Config,
    options: ModelOptions,
    seed: int,
) -> dict[str, np.ndarray]:
    """Posterior draws of the global parameters (NUTS, or SVI + guide draws)."""
    model = make_model(data.n, len(data.genes), data.gene_matrix.shape[1], options)
    args = (
        {k: jnp.asarray(v) for k, v in data.arrays.items()},
        jnp.asarray(data.gene_matrix),
        jnp.asarray(labels.astype(np.float32)),
    )
    key = jax.random.PRNGKey(seed)
    if config.inference == "nuts":
        mcmc = MCMC(
            NUTS(model),
            num_warmup=config.warmup,
            num_samples=config.samples,
            num_chains=config.chains,
            chain_method="sequential",
            progress_bar=False,
        )
        mcmc.run(key, *args)
        samples = mcmc.get_samples()
    else:
        guide = AutoNormal(model)
        svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
        result = svi.run(key, config.svi_steps, *args, progress_bar=False)
        samples = guide.sample_posterior(
            jax.random.PRNGKey(seed + 1), result.params, sample_shape=(config.samples,)
        )
    out = {k: np.asarray(v) for k, v in samples.items() if k in GLOBAL_SITES}
    release_compiled()
    return out


def predict(
    samples: Mapping[str, np.ndarray],
    data: Stage2Data,
    options: ModelOptions,
    draws: int,
    seed: int,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Posterior predictive pathogenicity for every row of ``data``.

    Returns (keys + score (mean logit), p_mean, p_lo, p_hi; probability draws (n, draws)).
    Each draw pairs one posterior parameter draw with fresh stage-1 effect draws.
    """
    if data.n == 0:
        return data.keys.with_columns(
            score=pl.lit(None, pl.Float64),
            p_mean=pl.lit(None, pl.Float64),
            p_lo=pl.lit(None, pl.Float64),
            p_hi=pl.lit(None, pl.Float64),
        ), np.zeros((0, draws), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n_samples = len(samples["mu"])
    pick = rng.choice(n_samples, size=draws, replace=n_samples < draws)
    params = {k: jnp.asarray(v[pick]) for k, v in samples.items()}
    eps = rng.standard_normal((draws, data.n, 3)).astype(np.float32)
    effects = data.arrays["mean"][None] + data.arrays["sd"][None] * eps
    d = {k: jnp.asarray(v) for k, v in data.arrays.items()}
    eta = np.asarray(
        linear_predictor(params, jnp.asarray(effects), d, jnp.asarray(data.gene_matrix), options)
    )
    release_compiled()
    prob = 1.0 / (1.0 + np.exp(-eta))
    summary = data.keys.with_columns(
        score=pl.Series(eta.mean(axis=0).astype(np.float64)),
        p_mean=pl.Series(prob.mean(axis=0).astype(np.float64)),
        p_lo=pl.Series(np.quantile(prob, 0.025, axis=0).astype(np.float64)),
        p_hi=pl.Series(np.quantile(prob, 0.975, axis=0).astype(np.float64)),
    )
    return summary, prob.T.astype(np.float32)


@dataclass
class GeneOut:
    predictions: pl.DataFrame  # keys, score, p_mean, p_lo, p_hi, fit, score_full, p_full
    draws: np.ndarray  # (n, draws) aligned with predictions
    fits: dict[str, dict[str, np.ndarray]]  # gene id (or "full") -> posterior draws


def training_mask(table: pl.DataFrame) -> pl.Series:
    return table["is_labelled"].fill_null(False) & table["in_scope"].fill_null(False)


def leave_one_gene_out(
    table: pl.DataFrame,
    genes: pl.DataFrame,
    config: Stage2Config,
    options: ModelOptions,
    seed: int,
) -> GeneOut:
    """Leave-one-gene-out scores for labelled genes; the all-genes fit for the rest.

    ``table``: variant table + stage-1 effects (all variant sets). Also returns the all-genes
    fit's predictions for every variant (``score_full``, ``p_full``: for the temporal hold-out).
    """
    train_rows = table.filter(training_mask(table))
    labelled_genes = sorted(train_rows["gene_id"].unique().to_list())
    scale = ConservationScale.from_values(train_rows["phylop"])

    def fit_on(rows: pl.DataFrame, offset: int) -> dict[str, np.ndarray]:
        labels = (rows["label"] == "pathogenic").to_numpy()
        return fit(prepare(rows, genes, scale), labels, config, options, seed + offset)

    fits = {"full": fit_on(train_rows, 0)}
    full, full_draws = predict(
        fits["full"], prepare(table, genes, scale), options, config.draws, seed
    )
    parts, draw_parts = [], []
    for i, gene in enumerate(labelled_genes, start=1):
        fits[gene] = fit_on(train_rows.filter(pl.col("gene_id") != gene), 101 * i)
        rows = table.filter(pl.col("gene_id") == gene)
        pred, pred_draws = predict(
            fits[gene], prepare(rows, genes, scale), options, config.draws, seed + i
        )
        parts.append(pred.with_columns(fit=pl.lit(f"logo:{gene}")))
        draw_parts.append(pred_draws)
    unlabelled = full.with_row_index("_row").filter(~pl.col("gene_id").is_in(labelled_genes))
    parts.append(unlabelled.drop("_row").with_columns(fit=pl.lit("full")))
    draw_parts.append(full_draws[unlabelled["_row"].to_numpy()])
    predictions = pl.concat(parts).join(
        full.select(*KEYS, score_full="score", p_full="p_mean"), on=KEYS, how="left"
    )
    return GeneOut(predictions, np.concatenate(draw_parts, axis=0), fits)
