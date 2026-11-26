"""SNV identity, allele orientation and reference checks (GRCh38, SNVs only in v1).

A variant key is ``"<chrom>-<pos>-<ref>-<alt>"``: chromosome without a ``chr`` prefix (``"M"``
for mitochondria), 1-based position, upper-case bases; e.g. ``"11-5227002-T-C"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import polars as pl

CHROMOSOMES = frozenset([*(str(i) for i in range(1, 23)), "X", "Y", "M"])
BASES = frozenset("ACGT")
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def normalise_chrom(chrom: str | int) -> str:
    name = str(chrom).strip()
    if name.lower().startswith("chr"):
        name = name[3:]
    name = name.upper()
    if name == "MT":
        name = "M"
    if name not in CHROMOSOMES:
        raise ValueError(f"Unsupported chromosome: {chrom!r}")
    return name


def complement(base: str) -> str:
    return base.translate(_COMPLEMENT)


@dataclass(frozen=True)
class SNV:
    chrom: str
    pos: int
    ref: str
    alt: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "chrom", normalise_chrom(self.chrom))
        object.__setattr__(self, "ref", self.ref.upper())
        object.__setattr__(self, "alt", self.alt.upper())
        if self.pos < 1:
            raise ValueError(f"Position must be >= 1, got {self.pos}")
        if self.ref not in BASES or self.alt not in BASES or self.ref == self.alt:
            raise ValueError(f"Not an SNV: {self.ref}>{self.alt}")

    @property
    def key(self) -> str:
        return f"{self.chrom}-{self.pos}-{self.ref}-{self.alt}"

    @classmethod
    def from_key(cls, key: str) -> SNV:
        chrom, pos, ref, alt = key.split("-")
        return cls(chrom, int(pos), ref, alt)


def is_snv_expr(ref: str = "ref", alt: str = "alt") -> pl.Expr:
    bases = sorted(BASES)
    ref_col, alt_col = pl.col(ref).str.to_uppercase(), pl.col(alt).str.to_uppercase()
    return ref_col.is_in(bases) & alt_col.is_in(bases) & (ref_col != alt_col)


def chrom_expr(chrom: str = "chrom") -> pl.Expr:
    """Vectorised ``normalise_chrom``: strip ``chr``, upper-case, ``MT`` -> ``M``."""
    return (
        pl.col(chrom)
        .cast(pl.Utf8)
        .str.replace(r"(?i)^chr", "")
        .str.to_uppercase()
        .replace({"MT": "M"})
    )


def variant_key_expr(
    chrom: str = "chrom", pos: str = "pos", ref: str = "ref", alt: str = "alt"
) -> pl.Expr:
    """Vectorised variant key. Assumes rows were already filtered with ``is_snv_expr``."""
    return pl.concat_str(
        [
            chrom_expr(chrom),
            pl.col(pos).cast(pl.Int64).cast(pl.Utf8),
            pl.col(ref).str.to_uppercase(),
            pl.col(alt).str.to_uppercase(),
        ],
        separator="-",
    )


def orient_effect(
    effect: float, effect_allele: str, other_allele: str, ref: str, alt: str
) -> float | None:
    """Express an effect as "alt relative to ref".

    Returns the effect unchanged if the source reports it for the alt allele, negated if the
    source reports it for the ref allele, strand-flipped equivalents likewise, and ``None`` when
    the alleles do not match or the SNV is strand-ambiguous (A/T or C/G).
    """
    ea, oa, ref, alt = effect_allele.upper(), other_allele.upper(), ref.upper(), alt.upper()
    if (ea, oa) == (alt, ref):
        return effect
    if (ea, oa) == (ref, alt):
        return -effect
    if complement(ref) == alt:  # palindromic: a strand flip cannot be told apart
        return None
    flipped = (complement(ea), complement(oa))
    if flipped == (alt, ref):
        return effect
    if flipped == (ref, alt):
        return -effect
    return None


class SequenceSource(Protocol):
    def fetch(self, chrom: str, start0: int, end0: int) -> str:
        """Return the reference sequence for the 0-based half-open interval."""
        ...


class FastaReference:
    """GRCh38 sequence from an indexed FASTA (chromosome names with or without ``chr``)."""

    def __init__(self, path: Path) -> None:
        import pysam

        self._fasta = pysam.FastaFile(str(path))
        self._names = set(self._fasta.references)

    def fetch(self, chrom: str, start0: int, end0: int) -> str:
        name = normalise_chrom(chrom)
        for candidate in (name, f"chr{name}", "chrM" if name == "M" else name):
            if candidate in self._names:
                return str(self._fasta.fetch(candidate, start0, end0)).upper()
        raise KeyError(f"Chromosome {chrom!r} not in reference")


def ref_mismatches(variants: pl.DataFrame, reference: SequenceSource) -> pl.DataFrame:
    """Rows of a ``chrom/pos/ref`` table whose ref base disagrees with the reference."""
    bad = [
        row
        for row in variants.select("chrom", "pos", "ref").iter_rows(named=True)
        if reference.fetch(row["chrom"], row["pos"] - 1, row["pos"]) != str(row["ref"]).upper()
    ]
    return pl.DataFrame(bad, schema=variants.select("chrom", "pos", "ref").schema)
