from __future__ import annotations

from pathlib import Path

from regvar.ontology import Ontology, parse_obo

OBO = """\
format-version: 1.2

[Term]
id: UBERON:0002107
name: liver

[Term]
id: UBERON:0001114
name: right lobe of liver
relationship: part_of UBERON:0002107 ! liver

[Term]
id: CL:0000182
name: hepatocyte
is_a: CL:0000066 ! epithelial cell
relationship: part_of UBERON:0002107 ! liver

[Term]
id: CL:0000066
name: epithelial cell

[Term]
id: UBERON:0000955
name: brain

[Term]
id: UBERON:9999999
name: old term
is_a: UBERON:0002107
is_obsolete: true

[Typedef]
id: part_of
"""


def _ontology(tmp_path: Path) -> Ontology:
    path = tmp_path / "toy.obo"
    path.write_text(OBO, encoding="utf-8")
    return Ontology.from_files(path)


def test_parse_follows_is_a_and_part_of_and_skips_obsolete(tmp_path: Path) -> None:
    path = tmp_path / "toy.obo"
    path.write_text(OBO, encoding="utf-8")
    parents = parse_obo(path)
    assert parents["CL:0000182"] == {"CL:0000066", "UBERON:0002107"}
    assert "UBERON:9999999" not in parents
    assert "part_of" not in parents  # typedef stanzas are not terms


def test_related_in_both_directions_but_not_siblings(tmp_path: Path) -> None:
    onto = _ontology(tmp_path)
    assert onto.related("UBERON:0001114", "UBERON:0002107")  # GTEx liver lobe vs liver
    assert onto.related("UBERON:0002107", "CL:0000182")  # liver vs hepatocyte
    assert onto.related("CL:0000182", "UBERON:0001114") is False  # siblings under liver
    assert onto.related("UBERON:0000955", "UBERON:0002107") is False
    assert onto.related("CL:0000182", "CL:0000182")
