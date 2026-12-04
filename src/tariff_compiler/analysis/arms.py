"""Every arm scored on dev, as one outcome per instance read from the runs that scored it ($0, nothing re-scored).

Each scoring command writes its per-instance rows to ``<run>/items.jsonl`` (git-ignored); an arm reads its own rows
from there and its list-price $ per instance from the row or, for the single-call runs whose rows carry no $, from
the run's call records (the tokens of B1's one call, or of every B2 attempt, at the model's list price; cached calls
counted, as everywhere else). Instances whose answer key gives no program, and instances a run did not reach, are
left out of the arm's outcomes; ``planned`` reads the instances its committed plan named, so an arm that scored fewer
is reported as partial rather than as a complete population.

``score`` is the pinned verifier score without V4 (hard fail, V2 failures, V5 flag): the one score every arm has.
``s_v4`` and ``s_prime`` (with two-family V4) exist only on the short-document runs that carry a reference set.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.llm.models import price_for
from tariff_compiler.runs import records as call_records
from tariff_compiler.runs.preflight import group_of

QWEN = "qwen/qwen3.8-flash"
SCORED = ("correct", "incorrect", "compile_failed")
GROUP_PLAN = "prereg/retrieval-default-plan.json"  # names every dev instance with its document size


@dataclass(frozen=True)
class Outcome:
    label: str
    eiaid: int | None
    group: str  # short | long
    status: str  # correct | incorrect | compile_failed
    hard_fail: bool
    score: tuple[float, ...]  # (hard fail, V2 failures, V5 flag)
    usd: float
    s_v4: tuple[float, ...] | None = None  # (hard fail, V2 failures, V4, V5 flag)
    s_prime: tuple[float, ...] | None = None  # (hard fail, V4, V5 flag)

    @property
    def correct(self) -> bool:
        return self.status == "correct"


Loader = Callable[[Path], list[Outcome]]


@dataclass(frozen=True)
class Arm:
    key: str
    name: str
    architecture: str  # what the chart colours by
    model: str
    population: str  # short | long | all: the dev instances the arm was run on
    source: str  # the run directory (or directories) it is read from
    load: Loader
    plans: tuple[str, ...]  # the committed plan file(s) naming every instance the arm was to run on


def _items(root: Path, run: str) -> list[dict[str, Any]]:
    path = root / run / "items.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _groups(root: Path) -> dict[str, str]:
    plan = json.loads((root / GROUP_PLAN).read_text())
    return {i["label"]: group_of(i) for i in plan["instances"]}


def _num(x: Any) -> float:
    """A score part as a number: the loop runs write V4 with no valid comparator as "worst"."""
    return math.inf if x == "worst" else float(x)


def _score3(row: Mapping[str, Any]) -> tuple[float, ...]:
    s = row.get("S")
    if not s:  # no reply, or V0 failed: a hard fail with nothing else measured
        return (1.0, 0.0, 0.0)
    s = [_num(x) for x in s]
    return (s[0], s[1], s[3]) if len(s) == 4 else tuple(s)


def _outcome(row: Mapping[str, Any], group: str, usd: float, **extra: Any) -> Outcome:
    return Outcome(row["label"], row.get("eiaid"), group, row["status"], bool(row["hard_fail"]), _score3(row),
                   round(float(usd), 9), **extra)


def loop_runs(config: str) -> Loader:
    """A configuration of the loop runs' scoring (B1, B2 per model, the repair loop, B2-n, the full system)."""
    def load(root: Path) -> list[Outcome]:
        out = []
        for item in _items(root, "runs/m4-dev"):
            for r in item["rows"]:
                if r["config"] == config and r["status"] in SCORED:
                    out.append(_outcome(r, "short", r["usd"], s_v4=tuple(_num(x) for x in r["S"]),
                                        s_prime=tuple(_num(x) for x in r["S_prime"])))
        return out
    return load


def _record_usd(root: Path, run: str, baseline: str) -> dict[tuple[str, str], float]:
    """(label, model) -> list-price $ of B1's call or of every B2 attempt, from the run's call records."""
    out: dict[tuple[str, str], float] = {}
    for rec in call_records.load(root / run):
        price = price_for(rec["model"])
        atts = [a for a in rec["attempts"] if a.get("status") == "ok"]
        if baseline == "B1":
            atts = [a for a in atts if a.get("index") == 0]
        out[rec["label"], rec["model"]] = sum(price.usage_usd(a["prompt_tokens"], a["completion_tokens"]) for a in atts)
    return out


def single_call(run: str, baseline: str, model: str) -> Loader:
    """One baseline and model of a single-call run (whole document or retrieved pages). A scored row whose call
    record is missing is an error, not a free call."""
    def load(root: Path) -> list[Outcome]:
        usd, groups = _record_usd(root, run, baseline), _groups(root)
        rows = [r for r in _items(root, run)
                if r["baseline"] == baseline and r["model"] == model and r["status"] in SCORED]
        if missing := sum((r["label"], model) not in usd for r in rows):  # never priced at $0 in silence
            raise ValueError(f"{run}: {missing} scored {baseline} rows of {model} have no call record")
        return [_outcome(r, groups[r["label"]], usd[r["label"], model]) for r in rows]
    return load


def agent_run(run: str) -> Loader:
    def load(root: Path) -> list[Outcome]:
        return [_outcome(r, r["group"], r["usd"]) for r in _items(root, run) if r["status"] in SCORED]
    return load


def workers_run(run: str) -> Loader:
    def load(root: Path) -> list[Outcome]:
        return [_outcome(r, r["group"], sum(float(w["usd"]) for w in r["by_worker"].values()))
                for r in _items(root, run) if r["status"] in SCORED]
    return load


def planned(root: Path, arm: Arm) -> list[int | None]:
    """The utility of every instance the arm's committed plans name (one entry per instance)."""
    return [i.get("eiaid") for plan in arm.plans for i in json.loads((root / plan).read_text())["instances"]]


def union(*loaders: Loader) -> Loader:
    def load(root: Path) -> list[Outcome]:
        return [o for f in loaders for o in f(root)]
    return load


WHOLE, LOOP, RETRIEVAL, AGENT, WORKERS = ("single call, whole document", "loop and selection",
                                          "single call, retrieved pages", "tool-calling agent", "workers")
CODE_MODE = "Code Mode"
# B1 and B2 ran under the baselines plan, the loop, B2-n and the full system under the loop plan
SINGLE_PLAN, LOOP_PLAN = ("prereg/m3-dev-plan.json",), ("prereg/m4-dev-plan.json",)
QWEN_PLAN, LONG_PLAN = ("prereg/qwen-dev-plan.json",), ("prereg/long-dev-plan.json",)
DEFAULT_K_PLAN = ("prereg/retrieval-default-plan.json",)
ARMS: tuple[Arm, ...] = (
    Arm("b1-glm-short", "B1 GLM", WHOLE, GLM, "short", "runs/m4-dev", loop_runs(f"B1|{GLM}"), SINGLE_PLAN),
    Arm("b1-deepseek-short", "B1 DeepSeek", WHOLE, DEEPSEEK, "short", "runs/m4-dev", loop_runs(f"B1|{DEEPSEEK}"),
        SINGLE_PLAN),
    Arm("b1-qwen-short", "B1 Qwen", WHOLE, QWEN, "short", "runs/qwen-dev", single_call("runs/qwen-dev", "B1", QWEN),
        QWEN_PLAN),
    Arm("b2-glm-short", "B2 GLM", WHOLE, GLM, "short", "runs/m4-dev", loop_runs(f"B2|{GLM}"), SINGLE_PLAN),
    Arm("b2-deepseek-short", "B2 DeepSeek", WHOLE, DEEPSEEK, "short", "runs/m4-dev", loop_runs(f"B2|{DEEPSEEK}"),
        SINGLE_PLAN),
    Arm("b2-qwen-short", "B2 Qwen", WHOLE, QWEN, "short", "runs/qwen-dev", single_call("runs/qwen-dev", "B2", QWEN),
        QWEN_PLAN),
    Arm("loop-glm-short", "Repair loop GLM", LOOP, GLM, "short", "runs/m4-dev", loop_runs("loop"), LOOP_PLAN),
    Arm("b2n-glm-short", "B2-n GLM (3 samples)", LOOP, GLM, "short", "runs/m4-dev", loop_runs("B2-n"), LOOP_PLAN),
    Arm("full-system-short", "Full system, dev proxy", LOOP, GLM, "short", "runs/m4-dev", loop_runs("full_system"),
        LOOP_PLAN),
    Arm("b1-glm-long", "B1 GLM", WHOLE, GLM, "long", "runs/long-dev", single_call("runs/long-dev", "B1", GLM),
        LONG_PLAN),
    Arm("b2-glm-long", "B2 GLM", WHOLE, GLM, "long", "runs/long-dev", single_call("runs/long-dev", "B2", GLM),
        LONG_PLAN),
    Arm("retrieval-k3-glm-long", "Retrieval k=3, B2 GLM", RETRIEVAL, GLM, "long", "runs/retrieval-k3",
        single_call("runs/retrieval-k3", "B2", GLM),
        ("prereg/retrieval-k3-plan.json",)),
    Arm("retrieval-k5-glm-long", "Retrieval k=5, B2 GLM", RETRIEVAL, GLM, "long", "runs/retrieval-k5",
        single_call("runs/retrieval-k5", "B2", GLM),
        ("prereg/retrieval-k5-plan.json",)),
    Arm("retrieval-k10-glm-long", "Retrieval k=10, B2 GLM", RETRIEVAL, GLM, "long", "runs/retrieval-k10",
        single_call("runs/retrieval-k10", "B2", GLM),
        ("prereg/retrieval-k10-plan.json",)),
    Arm("b2-glm-all", "B2 GLM, whole document", WHOLE, GLM, "all", "runs/m4-dev + runs/long-dev",
        union(loop_runs(f"B2|{GLM}"), single_call("runs/long-dev", "B2", GLM)), SINGLE_PLAN + LONG_PLAN),
    Arm("retrieval-glm-all", "Retrieval k=5, B2 GLM", RETRIEVAL, GLM, "all", "runs/retrieval-default",
        single_call("runs/retrieval-default", "B2", GLM), DEFAULT_K_PLAN),
    Arm("retrieval-deepseek-all", "Retrieval k=5, B2 DeepSeek", RETRIEVAL, DEEPSEEK, "all", "runs/retrieval-default",
        single_call("runs/retrieval-default", "B2", DEEPSEEK), DEFAULT_K_PLAN),
    Arm("agent-v0-all", "Agent DeepSeek, prompt v0", AGENT, DEEPSEEK, "all", "runs/agent-tune-v0",
        agent_run("runs/agent-tune-v0"),
        ("prereg/agent-tune-v0-plan.json",)),
    Arm("agent-v1-all", "Agent DeepSeek, prompt v1", AGENT, DEEPSEEK, "all", "runs/agent-tune-v1",
        agent_run("runs/agent-tune-v1"),
        ("prereg/agent-tune-v1-plan.json",)),
    Arm("workers-all", "Workers DeepSeek", WORKERS, DEEPSEEK, "all", "runs/workers-tune",
        workers_run("runs/workers-tune"),
        ("prereg/workers-tune-plan.json",)),
    Arm("code-mode-all", "Code Mode DeepSeek", CODE_MODE, DEEPSEEK, "all", "runs/code-mode-tune",
        agent_run("runs/code-mode-tune"),
        ("prereg/code-mode-tune-plan.json",)),
)
BY_KEY = {a.key: a for a in ARMS}

# Runs on the holdout alone, reported as totals: (arm key, run directory, loader)
HOLDOUT_RUNS: tuple[tuple[str, str, Loader], ...] = (
    ("agent-v1-all", "runs/agent-holdout", agent_run("runs/agent-holdout")),
    ("workers-all", "runs/workers-holdout", workers_run("runs/workers-holdout")),
    ("code-mode-all", "runs/code-mode-holdout", agent_run("runs/code-mode-holdout")),
)

# Arms with no committed result, and why (shown on the page; never a number)
NOT_RUN: tuple[tuple[str, str], ...] = (
    ("Agent DeepSeek, prompt v2", "committed with its plan, then dropped by the plan's shrink rule; never run"),
    ("Equal-spend self-consistency for the agent", "declined by its committed rule: the agent costs more than 3 "
                                                   "single calls (runs/agent-equal-spend/decision.json)"),
    ("Whole document over 20k tokens, DeepSeek and Qwen", "dropped by the long-document plan's shrink rule"),
    ("Agent driver choice (10 tune instances, three models)", "a selection run, not an arm: it picked DeepSeek"),
)
