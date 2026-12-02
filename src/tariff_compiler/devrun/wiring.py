"""The real data a dev run and its scoring read, loaded the same way by every command that needs it
(``devrun/commands.py``, the GT-P dry run, the round-trip check): the bench, refused unless prereg/hashes.json pins
its bytes; each plan instance's prompt descriptor and IR meta, from its instance-table row (never from a model); and
a run's saved call records with every reply text replayed from the response cache ($0).

The replay check imports ``row_descriptor`` and ``row_meta`` under their old names ``_descriptor`` and ``_meta``
(frozen names, ``docs/contraction.md``), so those names stay bound here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.runs import preflight
from tariff_compiler.runs import records as call_records


def pinned_bench() -> preflight.Bench:
    """The bench (split + instance table); refuses ``bench_unpinned`` unless its bytes are the pinned ones."""
    bench = preflight.load_bench(paths.ROOT)
    if stale := preflight.bench_unpinned(paths.ROOT, bench.sha256):
        raise preflight.RunRefused("bench_unpinned", stale)
    return bench


def row_descriptor(row: dict[str, Any]) -> dict[str, Any]:
    """What the prompt says about an instance: utility, eiaid, sector, schedule."""
    return {"utility": row["utility"], "eiaid": row["eiaid"], "sector": row["sector"], "schedule": row["name"]}


def row_meta(row: dict[str, Any]) -> Meta:
    from tariff_compiler.bench.build import schedule_code

    return Meta(utility_eia_id=int(row["eiaid"]), schedule_code=schedule_code(row["name"]), sector=row["sector"],
                doc_sha256=row["doc_sha256"])


_descriptor, _meta = row_descriptor, row_meta  # frozen names (see above)


@dataclass(frozen=True)
class InstanceRows:
    """The instance-table rows of a plan's instances, by label."""

    rows: dict[str, dict[str, Any]]

    @classmethod
    def of(cls, bench: preflight.Bench, plan: Mapping[str, Any]) -> InstanceRows:
        wanted = {i["label"] for i in plan["instances"]}
        return cls({r["label"]: r for r in bench.rows if r["label"] in wanted})

    def descriptor(self, label: str) -> dict[str, Any]:
        return row_descriptor(self.rows[label])

    def meta(self, label: str) -> Meta:
        return row_meta(self.rows[label])


def load_records(out_dir: Path, cache: ResponseCache) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Saved job records, every attempt's reply text replayed from the response cache by its key ($0)."""
    return call_records.replay(out_dir, cache, lambda r: r["attempts"])
