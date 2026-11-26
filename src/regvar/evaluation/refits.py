"""Evaluation refits (ablations that refit Layer 5, the label shuffle): one fresh process each.

- Memory: JAX and the memory allocator keep part of what every fit used, so refits run back to
  back in one process pile up until the memory cap kills the run (v1: killed in the second
  ablation). A child process gives all of it back when it exits.
- Resume: each result is saved as soon as it finishes, together with the inputs, settings and
  model code it came from. A re-run reuses results that still match and refits only the rest.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import polars as pl

import regvar
from regvar.config import RunConfig
from regvar.manifest import code_sha256, sha256_file

# the code a refit's result depends on: Layer 5 (the model), Layer 6 (the posterior) and the
# experiment definitions
CODE = ("l5_model", "l6_calibration", "evaluation/experiments.py")


def _code_hash() -> str:
    root = Path(regvar.__file__).resolve().parent
    parts = []
    for name in CODE:
        path = root / name
        parts.append(code_sha256(path) if path.is_dir() else sha256_file(path))
    return "".join(parts)


def refit_settings(
    kind: str, name: str, inputs: dict[str, Path], config: RunConfig
) -> dict[str, Any]:
    """Everything a saved refit must match to be reused."""
    return {
        "kind": kind,
        "name": name,
        "seed": config.seed,
        "model": config.model.model_dump(mode="json"),
        "calibration": config.calibration.model_dump(mode="json"),
        "inputs": {key: sha256_file(path) for key, path in sorted(inputs.items())},
        "code": _code_hash(),
    }


def _compute(kind: str, name: str, inputs: dict[str, Path], config: RunConfig, out: Path) -> None:
    """Runs in the child process: refit, then write the result (atomically)."""
    from regvar.evaluation import experiments

    variants = pl.read_parquet(inputs["variants"])
    if kind == "ablation":
        table = experiments.ablation_scores(
            name,
            pl.read_parquet(inputs["measurements"]),
            variants,
            None,  # the main scores are only for fixed_prior, which needs no refit
            config.model,
            config.calibration,
            config.seed,
        )
    elif kind == "label_shuffle":
        table = experiments.label_shuffle_scores(
            variants, pl.read_parquet(inputs["effects"]), config.model, config.seed
        )
    else:
        raise ValueError(f"unknown refit kind {kind!r}")
    partial = out.with_name(out.name + ".partial")
    table.write_parquet(partial)
    partial.replace(out)


def refit_table(
    kind: str,
    name: str,
    inputs: dict[str, Path],
    config: RunConfig,
    directory: Path,
    compute: Callable[[str, str, dict[str, Path], RunConfig, Path], None] = _compute,
) -> tuple[pl.DataFrame, bool]:
    """(result, reused). Reuses a saved result with matching settings; otherwise refits in a
    fresh child process and saves the result before returning it.

    ``compute`` runs in the child and writes the result to its last argument (tests swap it).
    """
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"{kind}_{name}.parquet"
    meta = out.with_suffix(".json")
    settings = refit_settings(kind, name, inputs, config)
    saved = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None
    if out.exists() and saved == settings:
        return pl.read_parquet(out), True
    meta.unlink(missing_ok=True)
    # spawn, not fork: JAX runs threads, and forking a threaded process can deadlock
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            pool.submit(compute, kind, name, inputs, config, out).result()
    except BrokenProcessPool as error:
        raise RuntimeError(
            f"the refit process for {kind} {name!r} was killed (most likely out of memory). "
            f"Finished refits are saved in {directory}; re-run to continue from this one"
        ) from error
    meta.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
    return pl.read_parquet(out), False
