"""The prereg-v0 pin (hillclimb v6 §3 step 3): what is hashed, and how the hashes are recomputed.

``prereg/hashes.json`` is written once at the pin. ``tests/test_prereg.py`` recomputes every entry, so any later
change to a pinned artifact, version, parameter or filter/scoring source fails the default suite until it is
logged in ``prereg/AMENDMENTS.md`` (with admitted counts before and after) and the entry is updated there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tariff_compiler import paths
from tariff_compiler.data.blobs import sha256_file

HASHES = paths.ROOT / "prereg" / "hashes.json"

ARTIFACTS = (
    "bench-v0/urdb_snapshot.json", "bench-v0/docs_manifest.jsonl", "bench-v0/manifest.json", "bench-v0/instances.jsonl",
    "bench-v0/yield.json", "bench-v0/sensitivity.json", "bench-v0/books.json", "bench-v0/panels_manifest.json",
    "bench-v0/split-v0.json", "bench-v0/split.json", "bench-v0/preinspected.json", "prereg/p05-plan.json",
    "prereg/openrouter_prices.json", "prereg/p05-prompt.md",
)
UNTRACKED = (".agent/project/spec.md", ".agent/project/hillclimb.md")  # git-ignored; hashed where present
SOURCES = (  # filter, extractor, split, scoring and sensitivity code (R3: changes are amendments)
    "src/tariff_compiler/bench/lexicon.py", "src/tariff_compiler/bench/gtr.py", "src/tariff_compiler/bench/build.py",
    "src/tariff_compiler/bench/split.py", "src/tariff_compiler/bench/plan.py", "src/tariff_compiler/data/extract.py",
    "src/tariff_compiler/data/urdb.py", "src/tariff_compiler/data/corpus.py", "src/tariff_compiler/engine/canon.py",
    "src/tariff_compiler/engine/contract.py", "src/tariff_compiler/engine/engine.py",
    "src/tariff_compiler/engine/pysam_worker.py", "src/tariff_compiler/engine/panels.py",
    "src/tariff_compiler/engine/mutate.py", "src/tariff_compiler/engine/sensitivity.py",
)


def versions() -> dict[str, Any]:
    from tariff_compiler.bench import lexicon, plan, split
    from tariff_compiler.data import extract
    from tariff_compiler.engine import contract, engine, sensitivity
    from tariff_compiler.llm import ledger, models

    return {
        "filter_version": lexicon.FILTER_VERSION,
        "extractor_version": extract.EXTRACTOR_VERSION,
        "token_cap": extract.TOKEN_CAP,
        "scoring_version": contract.SCORING_VERSION,
        "engine_version": engine.ENGINE_VERSION,
        "importer_version": None,
        "split_seed": split.SEED,
        "split_dev_fraction": split.DEV_FRACTION,
        "spike_plan_seed": plan.SEED,
        "scoring_parameters": {
            "eps_panel_rel": contract.EPS_PANEL_REL, "eps_panel_abs": contract.EPS_PANEL_ABS,
            "eps_d_rel": contract.EPS_D_REL, "eps_d_abs": contract.EPS_D_ABS, "ladder": list(contract.LADDER),
            "margin": contract.MARGIN, "material_rel": contract.MATERIAL_REL,
            "material_fixed_usd": contract.MATERIAL_FIXED_USD, "baseline_probe_hour": contract.BASELINE_PROBE_HOUR,
            "sensitivity_mutant_threshold": sensitivity.MUTANT_THRESHOLD,
        },
        "paid_run": {
            "soft_cap_usd": ledger.DEFAULT_SOFT_CAP_USD, "run_ceiling_usd": ledger.RUN_CEILING_USD,
            "sub_budgets_usd": dict(ledger.RUN_BUDGETS),
            "models": {m: {"endpoint": p.endpoint, "usd_per_m_in": p.usd_per_m_in, "usd_per_m_out": p.usd_per_m_out}
                       for m, p in sorted(models.ROSTER.items())},
            "prices_read_at": models.PRICES_READ_AT,
        },
    }


def compute(root: Path | None = None) -> dict[str, Any]:
    """Every pinned hash recomputed under ``root`` (default: the project root, read when called)."""
    root = paths.ROOT if root is None else root
    return {
        "artifacts": {p: sha256_file(root / p) for p in ARTIFACTS},
        "untracked": {p: sha256_file(root / p) for p in UNTRACKED if (root / p).exists()},
        "sources": {p: sha256_file(root / p) for p in SOURCES},
        "versions": versions(),
    }
