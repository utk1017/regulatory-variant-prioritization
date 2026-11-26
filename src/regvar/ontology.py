"""Minimal OBO reader for tissue / cell-type relevance (UBERON + Cell Ontology).

Only ``is_a`` and ``part_of`` edges are followed: a hepatocyte is part of the liver, and GTEx's
"right lobe of liver" is part of the liver, so both are related to a disease mapped to "liver".
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from pathlib import Path

_RELATIONS = ("relationship: part_of ",)  # followed besides is_a


def parse_obo(path: Path) -> dict[str, set[str]]:
    """term -> direct parents (is_a and part_of), skipping obsolete terms."""
    parents: dict[str, set[str]] = {}
    term: str | None = None
    edges: set[str] = set()
    obsolete = in_term = False

    def flush() -> None:
        if in_term and term and not obsolete:
            parents.setdefault(term, set()).update(edges)

    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("["):
                flush()
                term, edges, obsolete, in_term = None, set(), False, line == "[Term]"
                continue
            if not in_term:
                continue
            if line.startswith("id: "):
                term = line[4:].split()[0]
            elif line.startswith("is_a: "):
                edges.add(line[6:].split()[0])
            elif line.startswith(_RELATIONS):
                edges.add(line.split()[2])
            elif line == "is_obsolete: true":
                obsolete = True
    flush()
    return parents


class Ontology:
    """Ancestor queries over one or more merged OBO graphs."""

    def __init__(self, graphs: Iterable[dict[str, set[str]]]) -> None:
        self._parents: dict[str, frozenset[str]] = {}
        merged: dict[str, set[str]] = {}
        for graph in graphs:
            for term, parents in graph.items():
                merged.setdefault(term, set()).update(parents)
        self._parents = {term: frozenset(parents) for term, parents in merged.items()}
        self.ancestors = cache(self._ancestors)

    @classmethod
    def from_files(cls, *paths: Path) -> Ontology:
        return cls(parse_obo(path) for path in paths)

    def __contains__(self, term: str) -> bool:
        return term in self._parents

    def parents(self, term: str) -> frozenset[str]:
        """Direct is_a / part_of parents (empty for unknown terms)."""
        return self._parents.get(term, frozenset())

    def _ancestors(self, term: str) -> frozenset[str]:
        seen: set[str] = set()
        stack = list(self._parents.get(term, ()))
        while stack:
            parent = stack.pop()
            if parent not in seen:
                seen.add(parent)
                stack.extend(self._parents.get(parent, ()))
        return frozenset(seen)

    def related(self, a: str, b: str) -> bool:
        """True if the terms are equal or one is an is_a / part_of ancestor of the other."""
        return a == b or b in self.ancestors(a) or a in self.ancestors(b)
