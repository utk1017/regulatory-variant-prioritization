"""The on-disk data layout, defined once.

data/
  raw/<source>/manifest.json     what was fetched (version, url, sha256)
  raw/<source>/<version>/        immutable downloads (written only by `regvar fetch`)
  runs/<run_id>/<step>/          step outputs + manifest.json
  runs/<run_id>/regional/        region extracts from remote sources (written by fetch-regions)
  cache/<name>/                  reusable expensive results (e.g. AlphaGenome scores)
  comparisons/<name>/            paired comparisons of runs (`regvar compare`)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataLayout:
    root: Path

    def raw(self, source: str, version: str) -> Path:
        return self.root / "raw" / source / version

    def raw_manifest(self, source: str) -> Path:
        return self.root / "raw" / source / "manifest.json"

    def run(self, run_id: str, step: str) -> Path:
        return self.root / "runs" / run_id / step

    def regional(self, run_id: str, source: str) -> Path:
        return self.root / "runs" / run_id / "regional" / f"{source}.parquet"

    def cache(self, name: str) -> Path:
        return self.root / "cache" / name

    def comparison(self, name: str) -> Path:
        return self.root / "comparisons" / name
