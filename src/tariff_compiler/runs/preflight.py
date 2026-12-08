"""What a paid run checks before it may start, and the plan rules every run's validator shares.

Each failed check is a ``RunRefused`` with a reason code and IDs only, never content:

- ``oracle_not_a_system`` (``refuse_oracle``): a plan that says ``"oracle": true`` is given the answer key's pages, a
  diagnostic and never a system: no runner, reference set or decision reads it, and none runs it on the test split;
- ``bench_unpinned`` (``require_pinned``; ``pinned_bench`` loads the bench and checks it, the bench preflight of every
  $0 command): the split and instance table are the bytes whose sha256 ``prereg/hashes.json`` pins, so the dev check
  below cannot run on an edited file whose own ``sha256`` field is stale;
- ``non_dev_instance`` (``check_dev``): every instance's label and utility are dev in ``split.json``, and so is every
  utility citing its document, so no paid call sees a test document. It runs before any document is loaded or any prompt
  is built;
- ``document_unavailable`` (``load_documents``): every plan document loads with text; an extraction error or a
  document with no text is never sent as an empty document.

A plan that says ``"split": "test"`` takes the test side instead of ``check_dev``:

- ``test_not_allowed`` (``target_refusals``): ``UTC_ALLOW_TEST`` is ``1`` in the environment the run is given (an
  argument, so tests never set the real variable) and ``prereg/analysis-plan.md`` is tracked by git and unchanged
  from ``HEAD``, so the analysis is fixed before any test output exists. Every missing condition is named, by
  code and, in ``requires``, by the variable or file to set;
- ``non_test_instance`` (``check_test``): every instance's label and utility are test in ``split.json`` and its
  document is one the instance table knows.

A plan's own validator (``plan_invalid``) is built from ``identity_problems``, ``model_problems``, ``prompt_problem``
and ``worst_case_differs`` plus the rules of that plan.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler import paths, viewer
from tariff_compiler.bench.plan import DOC_TOKEN_LIMIT
from tariff_compiler.data.blobs import sha256_bytes, sha256_file
from tariff_compiler.llm.client import disables_reasoning
from tariff_compiler.llm.models import ModelNotAllowed, price_for

BENCH_FILES = ("bench-v0/split.json", "bench-v0/instances.jsonl")  # keys of prereg/hashes.json "artifacts"
HASHES = "prereg/hashes.json"
ALLOW_TEST = "UTC_ALLOW_TEST"
ANALYSIS_PLAN = "prereg/analysis-plan.md"
GIT_TIMEOUT_S = 60
GROUPS = ("short", "long", "all")  # length groups: up to DOC_TOKEN_LIMIT tokens, over it, both
ORACLE_LABEL = "oracle (uses the answer key; not a system)"
ORACLE_REFUSED = "oracle_not_a_system"

type Detail = str | int | float | bool | None | Sequence[Detail] | Mapping[str, Detail]  # JSON: IDs, codes, counts


class RunRefused(RuntimeError):
    """A run, or the scoring of one, refused before it sent or wrote anything: ``reason`` is a fixed code and
    ``detail`` holds IDs only."""

    def __init__(self, reason: str, detail: Detail = None, requires: Sequence[str] = ()) -> None:
        super().__init__(f"run refused: {reason}" + (f" {json.dumps(detail, default=str)}" if detail else ""))
        self.reason = reason
        self.detail = detail
        self.requires = list(requires)  # what to set or commit so the refusal clears, in words a person acts on


class DocumentUnavailable(Exception):
    """A document loader's refusal: ``cause`` is a fixed code (``not_in_manifest``, ``extract_error``, ``no_text``)."""

    def __init__(self, cause: str) -> None:
        super().__init__(cause)
        self.cause = cause


@dataclass
class Bench:
    split: dict[str, Any]
    rows: list[dict[str, Any]]
    index: viewer.Index
    sha256: dict[str, str]  # BENCH_FILES -> sha256 of the bytes ``split`` and ``rows`` were parsed from


def load_bench(root: Path) -> Bench:
    """The split and instance table, each parsed from the very bytes whose sha256 it reports."""
    raw = {f: (root / f).read_bytes() for f in BENCH_FILES}
    sp = json.loads(raw[BENCH_FILES[0]])
    rows = [json.loads(line) for line in raw[BENCH_FILES[1]].decode().splitlines() if line.strip()]
    return Bench(sp, rows, viewer.Index.build(sp, rows), {f: sha256_bytes(b) for f, b in raw.items()})


def bench_unpinned(root: Path, sha256: dict[str, str]) -> list[str]:
    """BENCH_FILES whose loaded bytes differ from (or are missing in) ``prereg/hashes.json`` artifacts."""
    pinned = json.loads((root / HASHES).read_text()).get("artifacts", {})
    return [f for f in BENCH_FILES if not pinned.get(f) or sha256.get(f) != pinned[f]]


def require_pinned(root: Path, sha256: dict[str, str]) -> None:
    """Refuses ``bench_unpinned`` (with the BENCH_FILES that differ) unless the loaded bytes are the pinned ones."""
    if stale := bench_unpinned(root, sha256):
        raise RunRefused("bench_unpinned", stale)


def pinned_bench(root: Path | None = None) -> Bench:
    """The bench (split + instance table) under ``root`` (the project root, read when called); refuses
    ``bench_unpinned`` unless its bytes are the pinned ones."""
    root = paths.ROOT if root is None else root
    bench = load_bench(root)
    require_pinned(root, bench.sha256)
    return bench


def check_dev(plan: dict[str, Any], split: dict[str, Any], index: viewer.Index) -> list[dict[str, str]]:
    """Instances that may not be sent (not dev): (label, reason) for each, IDs only."""
    bad = []
    for inst in plan["instances"]:
        label, u, doc = inst["label"], str(inst["eiaid"]), inst["doc_sha256"]
        if split["instances"].get(label) != "dev":
            reason = "label_not_dev"
        elif index.eiaid_of_label.get(label) != u:
            reason = "label_utility_mismatch"
        elif index.non_dev([u]):
            reason = "utility_not_dev"
        elif not index.eiaids_of_doc.get(doc):
            reason = "unknown_doc"
        elif index.non_dev(index.eiaids_of_doc[doc]):
            reason = "doc_cited_by_non_dev_utility"
        else:
            continue
        bad.append({"label": label, "reason": reason})
    return bad


def targets_test(plan: Mapping[str, Any]) -> bool:
    """The plan says it runs on the test split (``"split": "test"``); every other plan is a dev plan."""
    return plan.get("split") == "test"


def is_oracle(plan: Mapping[str, Any]) -> bool:
    """The plan says it is the oracle diagnostic (``"oracle": true``): it is given the answer key's pages."""
    return bool(plan.get("oracle"))


def refuse_oracle(*plans: Mapping[str, Any]) -> None:
    """``RunRefused(ORACLE_REFUSED)`` if any plan ``is_oracle``. Any code that builds a model input, a reference, a
    signal, or a routing, escalation, repair or abstain decision from a plan calls this on that plan first."""
    if any(is_oracle(p) for p in plans):
        raise RunRefused(ORACLE_REFUSED)


def committed(root: Path, rel: str) -> bool:
    """``rel`` is tracked by the git repository at ``root`` and identical to its ``HEAD`` copy (False when git does
    not answer within ``GIT_TIMEOUT_S``)."""
    def ok(*args: str) -> bool:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                  timeout=GIT_TIMEOUT_S).returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False
    return ok("ls-files", "--error-unmatch", "--", rel) and ok("diff", "--quiet", "HEAD", "--", rel)


TEST_REQUIRES = {"allow_test_not_set": f"{ALLOW_TEST}=1", "analysis_plan_missing": f"{ANALYSIS_PLAN} committed",
                 "analysis_plan_not_committed": f"{ANALYSIS_PLAN} committed"}


def refuse_test_run(reasons: Sequence[str]) -> RunRefused:
    """``test_not_allowed`` naming each missing condition by code and, in ``requires``, by variable and file."""
    return RunRefused("test_not_allowed", list(reasons), requires=[TEST_REQUIRES[r] for r in reasons])


def target_refusals(env: Mapping[str, str], root: Path) -> list[str]:
    """Every condition a test-split run lacks (empty: it may go ahead). Nothing else is read."""
    out = []
    if env.get(ALLOW_TEST) != "1":
        out.append("allow_test_not_set")
    if not (root / ANALYSIS_PLAN).is_file():
        out.append("analysis_plan_missing")
    elif not committed(root, ANALYSIS_PLAN):
        out.append("analysis_plan_not_committed")
    return out


def check_test(plan: dict[str, Any], split: dict[str, Any], index: viewer.Index) -> list[dict[str, str]]:
    """Instances a test-split run may not send (not test): (label, reason) for each, IDs only. A dev instance has its
    own runs; a label the split does not name (a typo) is refused the same way."""
    bad = []
    for inst in plan["instances"]:
        label, u, doc = inst["label"], str(inst["eiaid"]), inst["doc_sha256"]
        if split["instances"].get(label) != "test":
            reason = "label_not_test"
        elif index.eiaid_of_label.get(label) != u:
            reason = "label_utility_mismatch"
        elif index.split_utilities.get(u) != "test":
            reason = "utility_not_test"
        elif not index.eiaids_of_doc.get(doc):
            reason = "unknown_doc"
        else:
            continue
        bad.append({"label": label, "reason": reason})
    return bad


def gtr_on(rows: Iterable[dict[str, Any]], split: Mapping[str, Any], side: str) -> list[dict[str, Any]]:
    """The instance-table rows that are GT-R and whose label the split puts on ``side``, in table order."""
    return [r for r in rows if r["status"] == "gtr" and split["instances"].get(r["label"]) == side]


def dev_checked(bench: Bench) -> tuple[list[dict[str, Any]], int]:
    """The dev GT-R rows that pass ``check_dev`` (in table order), and how many it refused: the population every
    dev measure and dev plan draws from."""
    dev = gtr_on(bench.rows, bench.split, "dev")
    probe = {"instances": [{"label": r["label"], "eiaid": r["eiaid"], "doc_sha256": r["doc_sha256"]} for r in dev]}
    refused = {b["label"] for b in check_dev(probe, bench.split, bench.index)}
    return [r for r in dev if r["label"] not in refused], len(refused)


def group_of(row: Mapping[str, Any]) -> str:
    """An instance's length group: ``long`` when its document is over ``DOC_TOKEN_LIMIT`` tokens (the instance
    table's ``approx_tokens``, which every row has), else ``short``."""
    return "long" if int(row["approx_tokens"]) > DOC_TOKEN_LIMIT else "short"


def load_documents(plan: dict[str, Any], load_pages: Callable[[str], list[str]]) -> dict[str, list[str]]:
    """Page texts of every plan document, or ``RunRefused("document_unavailable", [{label, cause}])``. Call only
    after ``check_dev`` passed."""
    docs: dict[str, list[str]] = {}
    bad: list[dict[str, str]] = []
    for inst in plan["instances"]:
        sha = inst["doc_sha256"]
        try:
            pages = docs[sha] if sha in docs else load_pages(sha)
        except DocumentUnavailable as e:
            bad.append({"label": inst["label"], "cause": e.cause})
            continue
        if not any(p.strip() for p in pages):
            bad.append({"label": inst["label"], "cause": "no_text"})
            continue
        docs[sha] = pages
    if bad:
        raise RunRefused("document_unavailable", bad)
    return docs


# --- a planned instance, as every run reads it once its plan's checks have passed -------------------------------------

@dataclass(frozen=True)
class Instance:
    """A planned instance as a run reads it: its IDs and its document (the worst-case inputs stay in the plan)."""

    label: str
    eiaid: int
    doc_sha256: str
    complexity: str

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Instance:
        return cls(d["label"], d["eiaid"], d["doc_sha256"], d["complexity"])

    def ids(self) -> dict[str, Any]:
        """The IDs a call record starts with, in the record's key order."""
        return {"label": self.label, "eiaid": self.eiaid, "doc_sha256": self.doc_sha256, "complexity": self.complexity}

    def to_json(self) -> dict[str, Any]:
        return self.ids()


# --- the plan rules every run's validator shares (codes only) --------------------------------------------------------


def identity_problems(plan: dict[str, Any], experiment: str, split_sha256: str) -> list[str]:
    """The plan charges the run's experiment and was built on the split in use."""
    problems = []
    if plan.get("experiment") != experiment:
        problems.append(f"experiment:{plan.get('experiment')}")
    if plan.get("split_sha256") != split_sha256:
        problems.append("split_sha256_mismatch")
    return problems


def model_problems(models: Iterable[str], settings_of: Callable[[str], dict[str, Any]],
                   check: Callable[[str, dict[str, Any]], list[str]]) -> list[str]:
    """Per model, in order: refused by the guard's allow-list (nothing else is checked for it); the plan's own
    ``check`` of its request settings; reasoning disabled (or unset) where the provider makes it mandatory."""
    problems: list[str] = []
    for m in models:
        try:
            price = price_for(m)
        except ModelNotAllowed:
            problems.append(f"model_not_allowed:{m}")
            continue
        s = settings_of(m)
        problems += check(m, s)
        if price.reasoning_mandatory and (s.get("reasoning") is None or disables_reasoning(s.get("reasoning"))):
            problems.append(f"reasoning_disabled_on_mandatory:{m}")
    return problems


def prompt_problem(prompt: Mapping[str, Any], root: Path) -> str | None:
    """``prompt_missing`` or ``prompt_sha256_mismatch`` for a plan's ``prompt`` entry ({path, sha256}), else None."""
    if not prompt.get("path") or not (root / prompt["path"]).is_file():
        return "prompt_missing"
    if sha256_file(root / prompt["path"]) != prompt.get("sha256"):
        return "prompt_sha256_mismatch"
    return None


def worst_case_differs(recomputed: Mapping[str, float], recorded: Mapping[str, float]) -> bool:
    """The plan's recorded worst-case total is not the one its instances give (1e-6 $ tolerance)."""
    return abs(recomputed.get("total", 0) - recorded.get("total", -1)) > 1e-6
