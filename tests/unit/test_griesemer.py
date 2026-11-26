from __future__ import annotations

import gzip
from pathlib import Path

from regvar.sources import griesemer

# A one-block chain mapping chr1:1-1000 (hg19) to chr1:11-1010 (hg38).
CHAIN = "chain 1000 chr1 1000 + 0 1000 chr1 1010 + 10 1010 1\n1000\n\n"


def test_parse_lifts_and_reshapes(tmp_path: Path) -> None:
    chain = tmp_path / "toy.chain.gz"
    with gzip.open(chain, "wt") as handle:
        handle.write(CHAIN)
    oligos = tmp_path / "t2.csv"
    oligos.write_text(
        "﻿mpra_variant_id,tag,chrom,var_start,ref_allele,alt_allele\n"
        "v1,ref,1,100,A,G\nv1,alt,1,100,A,G\nv2,ref,1,200,A,AT\n",
        encoding="utf-8",
    )
    cells = griesemer.CELL_LINES
    header = ["﻿mpra_variant_id"] + [
        f"{kind}_Skew_{cell}" for cell in cells
        for kind in ("log2FoldChange", "lfcSE", "pvalue", "padj")
    ]  # fmt: skip
    values = ["v1"] + ["0.5", "0.1", "1e-6", "1e-4"] + ["NA"] * (4 * (len(cells) - 1))
    effects = tmp_path / "t1.csv"
    effects.write_text(",".join(header) + "\n" + ",".join(values) + "\n", encoding="utf-8")

    table = griesemer.parse(effects, oligos, chain)
    assert table.select("variant_key", "cell_line", "effect").rows() == [
        ("1-110-A-G", "HEK293FT", 0.5)  # lifted +10; indel v2 dropped; NA cell lines dropped
    ]
