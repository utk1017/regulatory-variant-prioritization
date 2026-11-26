"""Stage 1: "does the variant disrupt the mechanism?" as a Bayesian latent factor model.

Per variant and gene there are three hidden effects: signed F_act (local element activity),
signed F_expr (target-gene expression / mRNA level, correlated with F_act) and unsigned
F_splice >= 0 (splicing disruption). Every present result is a noisy measurement of one of them:

    y = loading[group] * F (|F| for unsigned channels) + method term (AlphaGenome only) + noise
    noise^2 = se^2 + (sigma_tier[tier] * exp(group_noise[group] + covariates . gamma))^2

- assay tiers have an ordered noise prior (functional assay < QTL < element-level < AlphaGenome);
- AlphaGenome records of one variant share a method term per latent (its errors correlate) and
  their noise depends on reliability covariates (distance, region, match quality, imputation,
  window coverage);
- y is on Layer 4's rank scale (signed normal scores per channel group);
- context relevance is a two-component mixture: with probability pi[level] the record measures
  F, otherwise it is uninformative noise around zero;
- tested-nulls enter with weight = their power; a missing channel contributes nothing.

Global parameters are cross-fitted by gene folds: the parameters used to infer a variant's
effects were learned without its gene's data (AlphaGenome reliability is never learned from the
same element it is applied to). Only records allowed into the variant's own score are used
when inferring its effects, so AlphaGenome enters only where the matching lab modality is absent.

Inference is SVI. Global parameters get independent normals (AutoNormal); each variant's six
local values (two whitened signed effects, log F_splice, three method terms) get one joint
normal with a full 6x6 covariance. A fully factorised guide is not enough here: it is exact only
when the activity-expression correlation is 0 or +-1 and the method scale is 0, so the fit is
pulled to those values (seen in v1: correlation 0 / +1 / -1 across folds sharing 80% of data).
Global parameters start at the prior median; the fit is repeated ``restarts`` times and the one
with the lowest final loss is kept.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import polars as pl
from numpyro.distributions import constraints
from numpyro.handlers import block, condition
from numpyro.infer import SVI, Trace_ELBO, init_to_median
from numpyro.infer.autoguide import AutoNormal

from regvar.config import Stage1Config
from regvar.l4_measurement.measurements import COVARIATES
from regvar.l5_model.options import ModelOptions, release_compiled

KEYS = ["variant_key", "gene_id"]
LATENTS = ("activity", "expression", "splicing")
N_TIERS = 4
# Bound on the log noise multiplier: e^10 (~22,000x) already makes a record uninformative, and
# float32 overflows (inf noise, NaN gradients) a little beyond e^44.
LOG_NOISE_LIMIT = 10.0
GLOBAL_SITES = (
    "tier_increments",
    "tier_sigma",
    "loading",
    "group_noise",
    "gamma",
    "tau_method",
    "pi_relevance",
    "sigma_null",
    "corr_chol",
)
LOCAL_SITES = ("z", "splice", "u")
LOCAL_DIM = 6  # z (2), log splice (1), u (3)
Array = Any  # jax / numpy array


@dataclass(frozen=True)
class Stage1Data:
    """Model inputs: index arrays and measurements, plus the variant order."""

    keys: pl.DataFrame  # variant_key, gene_id, in index order
    arrays: dict[str, np.ndarray]
    groups: tuple[str, ...]

    @property
    def n_variants(self) -> int:
        return self.keys.height


def prepare(measurements: pl.DataFrame, groups: Sequence[str], options: ModelOptions) -> Stage1Data:
    """Index a measurement table for the model. ``groups`` fixes the loading vocabulary."""
    table = measurements
    if options.no_alphagenome:
        table = table.filter(pl.col("kind") != "alphagenome")
    keys = table.select(KEYS).unique().sort(KEYS).with_row_index("variant_index")
    table = table.join(keys, on=KEYS).filter(pl.col("group").is_in(list(groups)))
    group_index = {g: i for i, g in enumerate(groups)}
    weight = table["weight"].to_numpy().astype(np.float32)
    relevance = table["relevance_level"].to_numpy().astype(np.int32)
    arrays = {
        "variant": table["variant_index"].to_numpy().astype(np.int32),
        "latent": table["latent_index"].to_numpy().astype(np.int32),
        "signed": table["signed"].to_numpy().astype(bool),
        "group": np.array([group_index[g] for g in table["group"]], dtype=np.int32),
        "tier": (table["tier"].to_numpy() - 1).astype(np.int32),
        "is_ag": (table["kind"] == "alphagenome").to_numpy().astype(np.float32),
        "relevance": np.zeros_like(relevance) if options.no_relevance_weighting else relevance,
        "y": table["y"].to_numpy().astype(np.float32),
        "se": table["se_y"].fill_null(0.0).to_numpy().astype(np.float32),
        "weight": np.ones_like(weight) if options.no_power_weighting else weight,
        "covariates": table.select(COVARIATES).to_numpy().astype(np.float32),
    }
    return Stage1Data(keys.drop("variant_index"), arrays, tuple(groups))


def make_model(n_variants: int, n_groups: int, ordered_tiers: bool) -> Callable[..., None]:
    def model(d: Mapping[str, Array]) -> None:
        if ordered_tiers:
            increments = numpyro.sample(
                "tier_increments", dist.HalfNormal(0.5).expand([N_TIERS]).to_event(1)
            )
            sigma_tier = 0.05 + jnp.cumsum(increments)
        else:
            sigma_tier = 0.05 + numpyro.sample(
                "tier_sigma", dist.HalfNormal(1.0).expand([N_TIERS]).to_event(1)
            )
        loading = numpyro.sample("loading", dist.HalfNormal(1.0).expand([n_groups]).to_event(1))
        group_noise = numpyro.sample(
            "group_noise", dist.Normal(0.0, 0.3).expand([n_groups]).to_event(1)
        )
        gamma = numpyro.sample("gamma", dist.Normal(0.0, 0.5).expand([len(COVARIATES)]).to_event(1))
        tau_method = numpyro.sample("tau_method", dist.HalfNormal(0.5).expand([3]).to_event(1))
        pi = numpyro.sample(
            "pi_relevance",
            dist.Beta(jnp.array([9.0, 5.0, 1.0]), jnp.array([1.0, 5.0, 9.0])).to_event(1),
        )
        sigma_null = numpyro.sample("sigma_null", dist.HalfNormal(2.0))
        corr_chol = numpyro.sample("corr_chol", dist.LKJCholesky(2, 2.0))
        with numpyro.plate("variants", n_variants):
            z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([2]).to_event(1))
            splice = numpyro.sample("splice", dist.HalfNormal(1.0))
            u = numpyro.sample("u", dist.Normal(0.0, 1.0).expand([3]).to_event(1))
        effects = jnp.concatenate([z @ corr_chol.T, splice[:, None]], axis=1)
        f = effects[d["variant"], d["latent"]]
        f = jnp.where(d["signed"], f, jnp.abs(f))
        method = (u * tau_method)[d["variant"], d["latent"]] * d["is_ag"]
        mean = loading[d["group"]] * f + method
        log_noise = group_noise[d["group"]] + d["is_ag"] * (d["covariates"] @ gamma)
        noise = sigma_tier[d["tier"]] * jnp.exp(
            jnp.clip(log_noise, -LOG_NOISE_LIMIT, LOG_NOISE_LIMIT)
        )
        log_signal = dist.Normal(mean, jnp.sqrt(d["se"] ** 2 + noise**2)).log_prob(d["y"])
        log_null = dist.Normal(0.0, jnp.sqrt(d["se"] ** 2 + sigma_null**2)).log_prob(d["y"])
        p = pi[d["relevance"]]
        log_lik = jnp.logaddexp(jnp.log(p) + log_signal, jnp.log1p(-p) + log_null)
        numpyro.factor("records", jnp.sum(d["weight"] * log_lik))

    return model


def make_local_guide(n_variants: int, init_scale: float = 0.1) -> Callable[..., None]:
    """Per variant, one joint normal over its six local values (full covariance)."""

    def local_guide(d: Mapping[str, Array]) -> None:
        loc = numpyro.param("local_loc", jnp.zeros((n_variants, LOCAL_DIM)))
        scale_tril = numpyro.param(
            "local_scale_tril",
            jnp.broadcast_to(init_scale * jnp.eye(LOCAL_DIM), (n_variants, LOCAL_DIM, LOCAL_DIM)),
            constraint=constraints.lower_cholesky,
        )
        with numpyro.plate("variants", n_variants):
            x = numpyro.sample(
                "local",
                dist.MultivariateNormal(loc, scale_tril=scale_tril),
                infer={"is_auxiliary": True},
            )
            numpyro.sample("z", dist.Delta(x[:, :2], event_dim=1))
            # splice = exp(x); log q(splice) = log q(x) - x (change of variables)
            numpyro.sample("splice", dist.Delta(jnp.exp(x[:, 2]), log_density=-x[:, 2]))
            numpyro.sample("u", dist.Delta(x[:, 3:], event_dim=1))

    return local_guide


def sample_locals(params: Mapping[str, Array], seed: int, n_draws: int) -> dict[str, np.ndarray]:
    """Draws of z (draws, n, 2) and splice (draws, n) from a fitted local guide."""
    loc, tril = params["local_loc"], params["local_scale_tril"]
    eps = jax.random.normal(jax.random.PRNGKey(seed), (n_draws, *loc.shape))
    x = np.asarray(loc + jnp.einsum("nij,snj->sni", tril, eps))
    return {"z": x[..., :2], "splice": np.exp(x[..., 2])}


def _svi(
    model: Callable[..., None],
    guide: Callable[..., None],
    arrays: Mapping[str, Array],
    config: Stage1Config,
    seed: int,
) -> tuple[dict[str, Array], np.ndarray]:
    start, end, steps = config.learning_rate, config.final_learning_rate, config.steps

    def step_size(i: Array) -> Array:
        return start * (end / start) ** (i / steps)

    svi = SVI(model, guide, numpyro.optim.Adam(step_size), Trace_ELBO())
    data = {k: jnp.asarray(v) for k, v in arrays.items()}
    result = svi.run(jax.random.PRNGKey(seed), config.steps, data, progress_bar=False)
    return result.params, np.asarray(result.losses)


@dataclass(frozen=True)
class GlobalFit:
    """The best of ``config.restarts`` fits: posterior medians of the global parameters, its loss
    trace, and every restart's final loss (lower is better)."""

    params: dict[str, np.ndarray]
    losses: np.ndarray
    restart_losses: tuple[float, ...]


def final_loss(losses: np.ndarray) -> float:
    """The loss at convergence: mean over the last tenth of the trace (single steps are noisy)."""
    return float(np.mean(losses[-max(len(losses) // 10, 1) :]))


def _fit_once(
    data: Stage1Data, config: Stage1Config, seed: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    model = make_model(data.n_variants, len(data.groups), config.ordered_tiers)
    # start at the prior median, not AutoNormal's default uniform(-2, 2) in unconstrained space:
    # random starts (loadings 0.1-7, any correlation, any relevance weight) ended in different
    # solutions on the same data
    global_guide = AutoNormal(
        block(model, hide=list(LOCAL_SITES)), init_loc_fn=init_to_median(num_samples=101)
    )
    local_guide = make_local_guide(data.n_variants)

    def guide(d: Mapping[str, Array]) -> None:
        global_guide(d)
        local_guide(d)

    params, losses = _svi(model, guide, data.arrays, config, seed)
    median = {k: np.asarray(v) for k, v in global_guide.median(params).items() if k in GLOBAL_SITES}
    release_compiled()
    check_finite(median, losses)
    return median, losses


def fit_globals(data: Stage1Data, config: Stage1Config, seed: int) -> GlobalFit:
    """Fit ``config.restarts`` times (different seeds) and keep the fit with the lowest loss."""
    fits = [_fit_once(data, config, seed + 1009 * r) for r in range(config.restarts)]
    finals = tuple(final_loss(losses) for _, losses in fits)
    params, losses = fits[int(np.argmin(finals))]
    return GlobalFit(params, losses, finals)


def check_finite(params: Mapping[str, np.ndarray], losses: np.ndarray) -> None:
    """Stop with a clear message if a fit diverged (NaN/inf), instead of failing later."""
    bad = sorted(k for k, v in params.items() if not np.all(np.isfinite(v)))
    steps = np.flatnonzero(~np.isfinite(losses))
    if bad or len(steps):
        first = int(steps[0]) if len(steps) else None
        raise FloatingPointError(
            f"stage-1 fit diverged: non-finite parameters {bad}, first non-finite loss at step "
            f"{first} of {len(losses)}"
        )


def _summaries(draws: Mapping[str, np.ndarray], corr_chol: np.ndarray) -> dict[str, np.ndarray]:
    signed = np.einsum("snk,jk->snj", draws["z"], corr_chol)
    effects = {
        "activity": signed[..., 0],
        "expression": signed[..., 1],
        "splicing": draws["splice"],
    }
    out: dict[str, np.ndarray] = {}
    for name, values in effects.items():
        out[f"{name}_mean"] = values.mean(axis=0)
        out[f"{name}_sd"] = values.std(axis=0)
    return out


def infer_effects(
    data: Stage1Data, global_params: Mapping[str, np.ndarray], config: Stage1Config, seed: int
) -> pl.DataFrame:
    """Posterior mean and sd of each variant's effects with the global parameters held fixed.

    Columns: variant_key, gene_id, {activity,expression,splicing}_{mean,sd}.
    """
    if data.n_variants == 0:
        return empty_effects()
    model = make_model(data.n_variants, len(data.groups), config.ordered_tiers)
    fixed = condition(model, data={k: jnp.asarray(v) for k, v in global_params.items()})
    params, _ = _svi(fixed, make_local_guide(data.n_variants), data.arrays, config, seed)
    draws = sample_locals(params, seed + 1, config.draws)
    summary = _summaries(draws, np.asarray(global_params["corr_chol"]))
    release_compiled()
    return data.keys.with_columns(
        **{name: pl.Series(values.astype(np.float64)) for name, values in summary.items()}
    )


EFFECT_COLUMNS = tuple(f"{name}_{stat}" for name in LATENTS for stat in ("mean", "sd"))
# Prior moments: F_act, F_expr ~ N(0, 1); F_splice ~ HalfNormal(1).
PRIOR = {
    "activity_mean": 0.0,
    "activity_sd": 1.0,
    "expression_mean": 0.0,
    "expression_sd": 1.0,
    "splicing_mean": float(np.sqrt(2 / np.pi)),
    "splicing_sd": float(np.sqrt(1 - 2 / np.pi)),
}


def empty_effects() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "variant_key": pl.Utf8,
            "gene_id": pl.Utf8,
            **dict.fromkeys(EFFECT_COLUMNS, pl.Float64),
        }
    )


def with_prior(effects: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """Effects for every key; variants without any usable record keep the prior."""
    return (
        keys.select(KEYS)
        .join(effects, on=KEYS, how="left")
        .with_columns(pl.col(c).fill_null(v) for c, v in PRIOR.items())
    )


def gene_folds(genes: Sequence[str], n_folds: int, seed: int) -> dict[str, int]:
    """Deterministic assignment of genes to cross-fitting folds."""
    order = np.random.default_rng(seed).permutation(sorted(set(genes)))
    return {str(gene): i % n_folds for i, gene in enumerate(order)}


@dataclass
class CrossFit:
    effects: pl.DataFrame
    folds: dict[str, int]
    groups: tuple[str, ...]
    fold_params: list[dict[str, np.ndarray]]
    losses: list[np.ndarray]
    restart_losses: list[tuple[float, ...]]


def cross_fit(
    measurements: pl.DataFrame,
    scored_genes: Sequence[str],
    config: Stage1Config,
    options: ModelOptions,
    seed: int,
) -> CrossFit:
    """Fit globals on all folds but one, infer that fold's effects; repeat for every fold.

    Stage-1 training variants (``training_only``) are in every fit and never scored.
    """
    groups = tuple(sorted(measurements["group"].unique().to_list()))
    folds = gene_folds(scored_genes, config.folds, seed)
    fold = pl.col("gene_id").replace_strict(folds, default=-1, return_dtype=pl.Int64)
    table = measurements.with_columns(
        fold=pl.when(pl.col("training_only")).then(pl.lit(-1)).otherwise(fold)
    )
    parts, params, losses, restarts = [], [], [], []
    for k in range(config.folds):
        train = prepare(table.filter(pl.col("fold") != k), groups, options)
        fit = fit_globals(train, config, seed + 17 * k)
        scored = prepare(
            table.filter((pl.col("fold") == k) & pl.col("scoring_use")), groups, options
        )
        parts.append(infer_effects(scored, fit.params, config, seed + 17 * k + 5))
        params.append(fit.params)
        losses.append(fit.losses)
        restarts.append(fit.restart_losses)
    effects = pl.concat(parts) if parts else empty_effects()
    return CrossFit(effects, folds, groups, params, losses, restarts)


def record_counts(measurements: pl.DataFrame, options: ModelOptions) -> pl.DataFrame:
    """Per variant: how many lab and AlphaGenome records informed each effect."""
    used = measurements.filter(pl.col("scoring_use"))
    if options.no_alphagenome:
        used = used.filter(pl.col("kind") != "alphagenome")
    return (
        used.group_by(*KEYS, "kind", "latent")
        .len()
        .with_columns(column=pl.concat_str(pl.lit("n_"), "kind", pl.lit("_"), "latent"))
        .pivot(on="column", index=KEYS, values="len")
        .fill_null(0)
    )
