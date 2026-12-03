"""``utc target-run``: the only command that sends test-split instances to a model, and it refuses unless both
conditions hold:

1. ``UTC_ALLOW_TEST`` is ``1`` in the environment the command is given (passed in, so tests never set the real one);
2. ``prereg/analysis-plan.md`` exists and is committed: tracked by git and unchanged from ``HEAD``, so the analysis is
   fixed before any test output exists.

Every missing condition is named in the refusal; nothing is read from the split, a plan or a document before both
hold. Once allowed, the run plan may name test instances only (a dev instance is refused: dev has its own runner);
each instance gets the pinned single-call retry baseline (B2) through the ``send`` the caller provides, which in the
CLI is the guarded client (paid calls still need ``UTC_ALLOW_PAID=1``). Each document is scanned for instruction-like
passages before it is sent; hits are logged by page and pattern name and never obeyed. Records go to the plan's
``run_dir`` as every other run's do; the return value is counts only.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.compiler.baselines import Send, compile_b2
from tariff_compiler.compiler.prompt import build_messages
from tariff_compiler.data.extract import instruction_hits
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.template import Descriptor
from tariff_compiler.runs import records as call_records

ALLOW = "UTC_ALLOW_TEST"
ANALYSIS_PLAN = "prereg/analysis-plan.md"
SPLIT = "bench-v0/split.json"


class TargetRefused(RuntimeError):
    def __init__(self, reasons: list[str], detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(", ".join(reasons))
        self.reasons = reasons
        self.detail = dict(detail or {})


def committed(root: Path, rel: str) -> bool:
    """Tracked by the git repository at ``root`` and identical to its ``HEAD`` copy."""
    def ok(*args: str) -> bool:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60).returncode == 0
    return ok("ls-files", "--error-unmatch", "--", rel) and ok("diff", "--quiet", "HEAD", "--", rel)


def refusals(env: Mapping[str, str], root: Path) -> list[str]:
    """Every condition that is not met (empty: the run may go ahead)."""
    out = []
    if env.get(ALLOW) != "1":
        out.append("allow_test_not_set")
    if not (root / ANALYSIS_PLAN).is_file():
        out.append("analysis_plan_missing")
    elif not committed(root, ANALYSIS_PLAN):
        out.append("analysis_plan_not_committed")
    return out


@dataclass(frozen=True)
class Deps:
    """What a target run reads and sends through, built only once the run is allowed."""

    pages_of: Callable[[str], list[str]]  # doc sha256 -> page texts
    descriptor_of: Callable[[str], Descriptor]  # label -> what the prompt says about the instance
    meta_of: Callable[[str], Meta | None]
    send: Send
    template: dict[str, str]
    log_hits: Callable[[str, str, list[list[Any]]], None]  # (label, doc sha256, [[page, pattern]])


def target_run(env: Mapping[str, str], root: Path, plan_path: Path | None,
               deps_for: Callable[[Mapping[str, Any]], Deps]) -> dict[str, Any]:
    """The run plan is checked only after both conditions hold, so a bare call still names every missing one."""
    reasons = refusals(env, root)
    if reasons:
        raise TargetRefused(reasons)
    if plan_path is None:
        raise TargetRefused(["run_plan_not_given"])
    plan = json.loads(plan_path.read_text())
    split = json.loads((root / SPLIT).read_text())
    not_test = sum(split["instances"].get(i["label"]) != "test" for i in plan["instances"])
    if not_test:
        raise TargetRefused(["plan_has_non_test_instances"], {"count": not_test})
    deps = deps_for(plan)
    records = []
    for inst in plan["instances"]:
        pages = deps.pages_of(inst["doc_sha256"])
        hits = [[p + 1, name] for p, name in instruction_hits(pages)]
        deps.log_hits(inst["label"], inst["doc_sha256"], hits)
        first = build_messages(deps.template, deps.descriptor_of(inst["label"]), pages)
        attempts = compile_b2(deps.send, deps.template, first, deps.meta_of(inst["label"]), int(plan["max_retries"]))
        records.append({"label": inst["label"], "doc_sha256": inst["doc_sha256"], "model": plan["model"],
                        "sample_index": 0, "instruction_hits": len(hits),
                        "attempts": [a.as_dict() for a in attempts]})
    call_records.write(root / plan["run_dir"], records, lambda r: r["model"].replace("/", "_"))
    atts = [a for r in records for a in r["attempts"]]
    return {"instances": len(records), "calls": len(atts), "ok": sum(a["status"] == "ok" for a in atts),
            "instruction_hits": sum(r["instruction_hits"] for r in records), "run_dir": plan["run_dir"]}
