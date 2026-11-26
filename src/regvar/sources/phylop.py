"""phyloP conservation (Zoonomia 241 mammals) for panel regions, read from UCSC's remote bigWig."""

from __future__ import annotations

import numpy as np
import polars as pl

from regvar.sources.gnomad import merge_regions


def fetch_regions(regions: pl.DataFrame, url: str) -> pl.DataFrame:
    """Per-base scores. Columns: chrom, pos (1-based), phylop (float32; NaN where unscored)."""
    import pyBigWig

    bigwig = pyBigWig.open(url)
    if bigwig is None:
        raise RuntimeError(f"Could not open {url}; pyBigWig needs remote (HTTP) support")
    frames = []
    try:
        for chrom, start, end in merge_regions(regions).rows():
            values = np.asarray(bigwig.values(f"chr{chrom}", start - 1, end), dtype=np.float32)
            frames.append(
                pl.DataFrame(
                    {
                        "chrom": pl.Series([chrom] * len(values), dtype=pl.Utf8),
                        "pos": pl.int_range(start, end + 1, eager=True).cast(pl.Int64),
                        "phylop": values,
                    }
                )
            )
    finally:
        bigwig.close()
    return pl.concat(frames)
