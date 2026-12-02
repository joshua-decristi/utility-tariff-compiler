"""The call records a paid run leaves, one JSON file per job at ``<run dir>/calls/<label>/<name>.json`` (git-ignored:
reply text included), and what is read back from them: reply texts replayed from the response cache ($0), and token
and charge totals per model.

A record is either one call (the P0.5 spike: ``status``, ``cache_key``, ``content`` and usage at its top level) or a
job of several attempts (B2, B2-n: the same fields per attempt under ``attempts``); ``attempts_of`` says which.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from tariff_compiler.llm.cache import ResponseCache
from tariff_compiler.llm.client import reply_content

CALLS_DIR = "calls"
TOKEN_FIELDS = ("calls", "cached", "prompt_tokens", "completion_tokens", "reasoning_tokens", "charged_usd",
                "prompt_tokens_over_estimate")

Record = dict[str, Any]


def write(out: Path, records: list[Record], name: Callable[[Record], str]) -> None:
    calls = out / CALLS_DIR
    calls.mkdir(parents=True, exist_ok=True)
    for rec in records:
        d = calls / rec["label"]
        d.mkdir(exist_ok=True)
        (d / f"{name(rec)}.json").write_text(json.dumps(rec, indent=2) + "\n")


def load(out_dir: Path) -> list[Record]:
    """A run's saved records as written, in path order."""
    return [json.loads(p.read_text()) for p in sorted((out_dir / CALLS_DIR).glob("*/*.json"))]


def replay(out_dir: Path, cache: ResponseCache, attempts_of: Callable[[Record], list[Record]]
           ) -> tuple[list[Record], dict[str, int]]:
    """Saved records in path order, each ok call's reply text replaced by the one the cache holds under its key, and
    counts of how the replay went."""
    recs, counts = [], {"from_cache": 0, "missing_in_cache": 0, "differs_from_saved": 0}
    for rec in load(out_dir):
        for a in attempts_of(rec):
            if a.get("status") == "ok":
                hit = cache.get(a["cache_key"])
                if hit is None:
                    counts["missing_in_cache"] += 1
                else:
                    counts["from_cache"] += 1
                    counts["differs_from_saved"] += int(reply_content(hit) != a.get("content"))
                    a["content"] = reply_content(hit)
        recs.append(rec)
    return recs, counts


def token_totals(calls: Iterable[tuple[str, Mapping[str, Any]]]) -> dict[str, dict[str, float]]:
    """Per model, in model order, over the ok calls of (model, call) pairs: calls, cache hits, tokens, charged $ and
    how often the prompt estimate fell short of a sent prompt."""
    tokens: dict[str, dict[str, float]] = {}
    for model, c in calls:
        if c["status"] != "ok":
            continue
        t = tokens.setdefault(model, dict.fromkeys(TOKEN_FIELDS, 0))
        t["calls"] += 1
        t["cached"] += int(c["cached"])
        t["prompt_tokens"] += c["prompt_tokens"]
        t["completion_tokens"] += c["completion_tokens"]
        t["reasoning_tokens"] += c.get("reasoning_tokens") or 0
        t["charged_usd"] = round(t["charged_usd"] + c["charged_usd"], 9)
        # Q16: the estimator (bytes/2 + 16 per message) must bound the real prompt tokens on tariff text
        t["prompt_tokens_over_estimate"] += int(not c["cached"] and c["prompt_tokens"] > c["prompt_tokens_est"])
    return dict(sorted(tokens.items()))
