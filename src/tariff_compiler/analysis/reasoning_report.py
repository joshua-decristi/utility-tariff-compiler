"""The reasoning-effort report ($0, from the committed plans, probe records and runs): GLM, DeepSeek and Qwen on the
retry baseline (B2) at reasoning effort high, each against its committed setting on the same instances.

A model's two rows of a length group are on P(m, g): the group's population labels scored and sent in both its
effort-high subset run and its committed run; "all" is the union over the groups with both. Qwen has no committed
long-document run, so its long effort-high row stands alone on its own scored and sent labels and stays out of "all".
Provider-billed $ is each ok attempt's cached reply's ``usage.cost``; the response cache is read only when it exists.
Every file read here may be absent (then "not run"). No instance label reaches the summary or the page.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

from tariff_compiler import holdout
from tariff_compiler.analysis import scorecard
from tariff_compiler.analysis.frontier_report import Rows
from tariff_compiler.analysis.oracle_report import Row, pair, rows_of
from tariff_compiler.analysis.scorecard_page import TUNE_COLUMNS, reasons, tune_value
from tariff_compiler.analysis.stats import mcnemar_exact
from tariff_compiler.devrun import frontier_plans as fp
from tariff_compiler.devrun import reasoning_plans as rp
from tariff_compiler.llm import models
from tariff_compiler.runs import lifecycle, records

CACHE = "data/cache/responses.sqlite"
TRANSPORT = "transport:"
NOT_RUN = "not run"
NO_COMMITTED = "no committed row"
NO_HIGH = "no effort-high run to pair with"
NO_SHARED = "no shared instance"
NO_ROWS = "no scored row of this model"
GROUPS = ("short", "long", "all")
GROUP_TITLES = {"short": "Up to 20k tokens", "long": "Over 20k tokens", "all": "All (groups with both rows)"}
STEPS = ("probe", "representative", "subset")
EXTRA_COLUMNS = ("Calls stopped at max_tokens", "Calls ended by a transport error (deadline or read timeout)",
                 "Reasoning tokens / instance", "Completion tokens / instance", "Billed $ / correct")


# --- reading ----------------------------------------------------------------------------------------------------------

def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def _scored(root: Path, run: str) -> bool:
    return (root / run / "score.json").is_file()


def _status(root: Path, run: str) -> str:
    marker = lifecycle.read_marker(root / run)
    if marker is None:
        return NOT_RUN
    return "completed" if lifecycle.completed(marker) else "started (partial)"


def committed_label(model: str) -> str:
    return f"{fp.reasoning_label(rp.COMMITTED[model])}, temperature 0"


def _usage_cost(response: str) -> float | None:
    cost = (json.loads(response).get("usage") or {}).get("cost")
    return float(cost) if isinstance(cost, (int, float)) else None


class Reader:
    """Reads each run's B2 rows, cards and call records once, and the cached replies' billed cost."""

    def __init__(self, root: Path, populations: Mapping[str, set[str]]) -> None:
        self.root, self.populations = root, populations
        self.rows = Rows(root, populations)
        self._b2: dict[tuple[str, str], dict[str, Row]] = {}
        self._recs: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
        self._costs: dict[str, float | None] = {}

    def b2(self, run: str, model: str) -> dict[str, Row]:
        if (run, model) not in self._b2:
            self._b2[run, model] = rows_of(self.root, run, model)
        return self._b2[run, model]

    def records(self, run: str, model: str) -> dict[str, Mapping[str, Any]]:
        """The run's sample-0 call records of ``model``, by label."""
        if (run, model) not in self._recs:
            self._recs[run, model] = {r["label"]: r for r in records.load(self.root / run)
                                      if r["model"] == model and r.get("sample_index", 0) == 0}
        return self._recs[run, model]

    def costs(self, keys: Iterable[str]) -> dict[str, float | None]:
        """Each key's cached reply's ``usage.cost`` (None: no reply or no cost)."""
        keys = list(keys)
        want = sorted({k for k in keys if k not in self._costs})
        path = self.root / CACHE
        if want and path.is_file():
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                for i in range(0, len(want), 500):
                    part = want[i:i + 500]
                    marks = ",".join("?" * len(part))
                    found = con.execute(f"SELECT key, response FROM responses WHERE key IN ({marks})", part).fetchall()
                    self._costs |= {k: _usage_cost(resp) for k, resp in found}
            finally:
                con.close()
        self._costs |= {k: None for k in want if k not in self._costs}
        return {k: self._costs[k] for k in keys}


# --- per-job facts ----------------------------------------------------------------------------------------------------

class Facts(NamedTuple):
    """Sums over a set of jobs' attempts: calls (ok or failed), finish reasons stop and length, transport failures,
    the ok attempts' reasoning tokens (null counted 0, and counted apart), completion tokens, charge, list $ and billed
    $ (missing counted apart)."""

    calls: int
    stop: int
    length: int
    transport: int
    reasoning: int
    reasoning_null: int
    completion: int
    charged: float
    list_usd: float
    billed: float
    billed_missing: int


def facts(rd: Reader, price: models.ModelPrice, recs: Iterable[Mapping[str, Any]], live_only: bool = False) -> Facts:
    """``price``: the run's model's, at which list $ is counted (an effort-high run's is the plans' own,
    ``rp.price_of``). ``live_only``: only attempts actually sent (not cached replays) count, as the ledger does."""
    atts = [a for r in recs for a in r["attempts"] if not (live_only and a.get("cached"))]
    oks = [a for a in atts if a.get("status") == "ok"]
    costs = rd.costs(a["cache_key"] for a in oks if a.get("cache_key"))
    billed = [costs.get(a.get("cache_key") or "") for a in oks]
    return Facts(
        calls=sum(a.get("status") in ("ok", "failed") for a in atts),
        stop=sum(a.get("finish_reason") == "stop" for a in atts),
        length=sum(a.get("finish_reason") == "length" for a in atts),
        transport=sum(a.get("status") == "failed" and str(a.get("error", "")).startswith(TRANSPORT) for a in atts),
        reasoning=sum(int(a.get("reasoning_tokens") or 0) for a in oks),
        reasoning_null=sum(a.get("reasoning_tokens") is None for a in oks),
        completion=sum(int(a.get("completion_tokens") or 0) for a in oks),
        charged=round(sum(float(a.get("charged_usd") or 0.0) for a in atts), 6),
        list_usd=round(sum(price.usage_usd(a.get("prompt_tokens") or 0, a.get("completion_tokens") or 0)
                           for a in oks), 6),
        billed=round(sum(b for b in billed if b is not None), 6),
        billed_missing=sum(b is None for b in billed))


def _billed(f: Facts) -> float | None:
    return None if f.billed_missing else f.billed


# --- rows -------------------------------------------------------------------------------------------------------------

def _row(rd: Reader, name: str, model: str, price: models.ModelPrice, parts: Sequence[tuple[str, Sequence[str]]]
         ) -> dict[str, Any]:
    """One row over the labels of each (run, labels) part, its runs' list $ at ``price``."""
    if not any(labels for _, labels in parts):
        return {"name": name, "status": NO_SHARED}
    cards = [rd.rows.cards(run, model)[x] for run, labels in parts for x in labels]
    f = facts(rd, price, [rd.records(run, model)[x] for run, labels in parts for x in labels])
    n, correct = len(cards), sum(c.correct for c in cards)
    billed = _billed(f)
    return {"name": name, "status": "scored", "cell": scorecard.cell(cards, scorecard.B2, counts_only=False),
            "stopped_at_max_tokens": f.length, "transport_errors": f.transport,
            "reasoning_tokens_per_instance": round(f.reasoning / n, 2), "reasoning_tokens_null": f.reasoning_null,
            "completion_tokens_per_instance": round(f.completion / n, 2),
            "billed_usd": billed, "billed_missing": f.billed_missing,
            "billed_usd_per_correct": round(billed / correct, 7) if billed is not None and correct else None}


def _pair_entry(model: str, group: str, high: Mapping[str, Row], committed: Mapping[str, Row],
                labels: Sequence[str]) -> dict[str, Any]:
    p = pair(high, committed, list(labels))
    return {"model": rp.NAMES[model], "group": group, "n": p.n, "high_correct": p.a, "committed_correct": p.b,
            "high_only": p.a_only, "committed_only": p.b_only,
            "difference_points": round(float(Fraction(100 * (p.a - p.b), p.n)), 4) if p.n else None,
            "mcnemar_one_sided_p": mcnemar_exact(p.a_only, p.b_only, "greater")}


def _sent(rows: Mapping[str, Row], population: set[str]) -> list[str]:
    return sorted(x for x in population if x in rows and rows[x].sent)


def _model(rd: Reader, m: str, high_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The model's tables (short, long, all) and its pairs."""
    tables: dict[str, list[dict[str, Any]]] = {}
    pairs: list[dict[str, Any]] = []
    paired: dict[str, tuple[str, str, list[str]]] = {}  # group -> (high run, committed run, P)
    low_name = f"{rp.NAMES[m]}, B2 — {committed_label(m)}"
    for g in ("short", "long"):
        plan = _json(rd.root / rp.plan_file(rp.subset_name(m, g)))
        high_run = plan["run_dir"] if plan is not None and _scored(rd.root, plan["run_dir"]) else None
        low_run = rp.COMMITTED_RUN.get((m, g))
        low_ok = low_run is not None and _scored(rd.root, low_run)
        pop = rd.populations[g]
        if high_run is None:
            low = {"name": low_name, "status": NO_HIGH if low_ok else NOT_RUN} if low_run else \
                {"name": low_name, "status": NO_COMMITTED}
            tables[g] = [low, {"name": high_name, "status": NOT_RUN}]
            continue
        H = rd.b2(high_run, m)
        if low_run is None or not low_ok:
            own = _sent(H, pop)
            tables[g] = [{"name": low_name, "status": NO_COMMITTED if low_run is None else NOT_RUN},
                         _row(rd, high_name, m, rp.price_of(m), [(high_run, own)])]
            continue
        C = rd.b2(low_run, m)
        P = [x for x in _sent(H, pop) if x in C and C[x].sent]
        paired[g] = (high_run, low_run, P)
        tables[g] = [_row(rd, low_name, m, models.price_for(m), [(low_run, P)]),
                     _row(rd, high_name, m, rp.price_of(m), [(high_run, P)])]
        pairs.append(_pair_entry(m, g, H, C, P))
    if paired:
        both = list(paired.values())
        tables["all"] = [_row(rd, low_name, m, models.price_for(m), [(lo, P) for _, lo, P in both]),
                         _row(rd, high_name, m, rp.price_of(m), [(hi, P) for hi, _, P in both])]
        H_all = {x: rd.b2(hi, m)[x] for hi, _, P in both for x in P}
        C_all = {x: rd.b2(lo, m)[x] for _, lo, P in both for x in P}
        pairs.append(_pair_entry(m, "all", H_all, C_all, sorted(H_all)))
    else:
        tables["all"] = [{"name": low_name, "status": NOT_RUN}, {"name": high_name, "status": NOT_RUN}]
    return {"name": rp.NAMES[m], "all_groups": list(paired), "groups": tables}, pairs


# --- sections other than the rows -------------------------------------------------------------------------------------

def _plans(root: Path, m: str) -> list[dict[str, Any]]:
    """The model's written plans, subset ones first, each group in ``CELLS`` order."""
    names = [f(m, g) for f in (rp.subset_name, rp.rep_name) for mm, g in rp.CELLS if mm == m]
    return [p for p in (_json(root / rp.plan_file(n)) for n in names) if p is not None]


def high_settings(root: Path, probe_plan: Mapping[str, Any] | None, m: str) -> dict[str, Any] | None:
    """The settings the model's plans send (the first written plan's), else its probe plan's primary, else None."""
    plans = _plans(root, m)
    if plans:
        return dict(plans[0]["models"][m])
    s = ((probe_plan or {}).get("settings") or {}).get(m)
    return None if s is None else dict(s["primary"])


def high_name(settings: Mapping[str, Any] | None, m: str) -> str:
    what = f"reasoning effort high, max_tokens {rp.MAX_TOKENS}" if settings is None else fp.reasoning_label(settings)
    return f"{rp.NAMES[m]}, B2 — {what}, temperature 0"


def _probe(entry: Mapping[str, Any], rec: Mapping[str, Any] | None) -> dict[str, Any]:
    out = {"variant": entry["variant"], "effort": (entry.get("reasoning") or {}).get("effort")}
    if rec is None:
        return out | {"status": NOT_RUN}
    return out | {"status": "made", "ok": bool(rec.get("ok")), "served_by": rec.get("served_by"),
                  "latency_s": rec.get("latency_s"), "reasoning_tokens": rec.get("reasoning_tokens"),
                  "charged_usd": rec.get("charged_usd"), "billed_usd": rec.get("provider_cost_usd"),
                  "problems": list(rec.get("problems") or [])}


def _settings(root: Path, probe_plan: Mapping[str, Any] | None) -> dict[str, Any]:
    pp = probe_plan or {}
    out: dict[str, Any] = {"probe_plan_written": probe_plan is not None, "models": {}}
    for m in rp.MODELS:
        price = rp.price_of(m)  # the route and prices the effort-high plans are sent and reserved at
        listing = (pp.get("listing") or {}).get(m)
        s = (pp.get("settings") or {}).get(m)
        plans = _plans(root, m)
        sent = dict(plans[0]["models"][m]) if plans else None
        variant = None if s is None or sent is None else \
            "primary" if sent == s.get("primary") else "fallback" if sent == s.get("fallback") else None
        out["models"][m] = {
            "name": rp.NAMES[m], "endpoint": price.endpoint, "provider": price.provider_name,
            "usd_per_m_in": price.usd_per_m_in, "usd_per_m_out": price.usd_per_m_out,
            "listing_read": listing is not None,
            "listing_efforts": None if listing is None else listing.get("supported_efforts"),
            "effort_sent": None if sent is None else (sent.get("reasoning") or {}).get("effort"),
            "variant": variant, "max_tokens": None if sent is None else sent.get("max_tokens"),
            "committed": committed_label(m),
            "not_run": list((pp.get("not_run") or {}).get(m, [])),
            "cell_exclusions": dict((pp.get("cell_exclusions") or {}).get(m, {})),
            "context_need": dict((pp.get("context_need") or {}).get(m, {})),
            "probes": [_probe(e, _json(root / e["out"])) for e in pp.get("probes", []) if e["model"] == m]}
    return out


def _representative(rd: Reader) -> list[dict[str, Any]]:
    out = []
    for m, g in rp.CELLS:
        name = rp.rep_name(m, g)
        entry: dict[str, Any] = {"name": name, "model": rp.NAMES[m], "group": g, "condition": rp.CONDITION[m, g]}
        plan = _json(rd.root / rp.plan_file(name))
        if plan is None:
            out.append(entry | {"status": NOT_RUN})
            continue
        run = plan["run_dir"]
        recs = rd.records(run, m)
        labels = [i["label"] for i in plan["instances"]]
        f = facts(rd, rp.price_of(m), [recs[x] for x in labels if x in recs])
        rows = rd.b2(run, m) if _scored(rd.root, run) else {}
        out.append(entry | {"status": _status(rd.root, run), "calls": f.calls, "stop": f.stop, "length": f.length,
                            "reasoning_tokens": f.reasoning, "reasoning_tokens_null": f.reasoning_null,
                            "completion_tokens": f.completion, "transport_errors": f.transport,
                            "charged_usd": f.charged, "list_usd": f.list_usd, "billed_usd": _billed(f),
                            "billed_missing": f.billed_missing,
                            "final_correct": sum(rows[x].correct for x in labels if x in rows) if rows else None})
    return out


def _subset_plans(root: Path) -> list[dict[str, Any]]:
    return [p for p in (_json(root / rp.plan_file(rp.subset_name(m, g))) for m, g in rp.CELLS) if p is not None]


def _sizing_of(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    """A subset plan's sizing block (the plan's own or its comparison block's); empty for a representative plan."""
    return plan.get("sizing") or plan["reasoning_effort"].get("sizing") or {}


def _sizing(root: Path) -> dict[str, Any] | None:
    s = next((_sizing_of(p) for p in _subset_plans(root)), None)
    if not s:
        return None
    keep = ("available_usd", "probe_spend_usd", "representative_spend_usd", "margin", "cells",
            "excluded_after_representative", "cap_refused_jobs", "sets", "chosen", "anecdotal", "sequence")
    return {k: s[k] for k in keep if k in s}


def _committed(rd: Reader) -> list[dict[str, Any]]:
    out = []
    for (m, g), run in rp.COMMITTED_RUN.items():
        entry: dict[str, Any] = {"model": rp.NAMES[m], "group": g, "run": run, "setting": committed_label(m)}
        if not _scored(rd.root, run):
            out.append(entry | {"status": NOT_RUN})
            continue
        cards = [c for x, c in rd.rows.cards(run, m).items() if x in rd.populations[g]]
        out.append(entry | ({"status": "scored", "k": sum(c.correct for c in cards), "n": len(cards)} if cards
                            else {"status": NO_ROWS}))
    return out


def _probe_spend(root: Path) -> dict[str, dict[str, float]]:
    out = {m: {"charged_usd": 0.0, "billed_usd": 0.0} for m in rp.MODELS}
    for p in sorted((root / rp.PROBE_DIR).rglob("*.json")):
        rec = json.loads(p.read_text())
        if rec.get("model") in out:
            t = out[rec["model"]]
            t["charged_usd"] = round(t["charged_usd"] + float(rec.get("charged_usd") or 0.0), 6)
            t["billed_usd"] = round(t["billed_usd"] + float(rec.get("provider_cost_usd") or 0.0), 6)
    return out


def _run_facts(rd: Reader, name: str, m: str) -> tuple[dict[str, Any] | None, Facts | None]:
    """The plan and its run's live attempts' facts (None when the plan is not written or never ran)."""
    plan = _json(rd.root / rp.plan_file(name))
    if plan is None or lifecycle.read_marker(rd.root / plan["run_dir"]) is None:
        return plan, None
    return plan, facts(rd, rp.price_of(m), rd.records(plan["run_dir"], m).values(), live_only=True)


def _spend(rd: Reader) -> dict[str, dict[str, Any]]:
    probes = _probe_spend(rd.root)
    out: dict[str, dict[str, Any]] = {}
    for m in rp.MODELS:
        steps: dict[str, Any] = {"probe": probes[m]}
        for step, of in (("representative", rp.rep_name), ("subset", rp.subset_name)):
            fs = [f for f in (_run_facts(rd, of(m, g), m)[1] for mm, g in rp.CELLS if mm == m) if f is not None]
            steps[step] = {"charged_usd": round(sum(f.charged for f in fs), 6),
                           "billed_usd": round(sum(f.billed for f in fs), 6),
                           "billed_missing": sum(f.billed_missing for f in fs)}
        out[m] = steps
    return out


def _runs(rd: Reader) -> list[dict[str, Any]]:
    out = []
    for of in (rp.rep_name, rp.subset_name):
        for m, g in rp.CELLS:
            name = of(m, g)
            plan, f = _run_facts(rd, name, m)
            if plan is None:
                out.append({"name": name, "plan": rp.plan_file(name), "written": False, "status": NOT_RUN})
                continue
            marker = lifecycle.read_marker(rd.root / plan["run_dir"]) or {}
            out.append({"name": name, "plan": rp.plan_file(name), "written": True,
                        "status": _status(rd.root, plan["run_dir"]), "scored": _scored(rd.root, plan["run_dir"]),
                        "cached_jobs": marker.get("cached_jobs"), "worst_case_usd": plan["worst_case_usd"]["total"],
                        "sized_usd": _sizing_of(plan).get("sized_usd"),
                        "charged_usd": None if f is None else f.charged,
                        "billed_usd": None if f is None else _billed(f)})
    return out


# --- the summary ------------------------------------------------------------------------------------------------------

def populations(root: Path) -> dict[str, set[str]]:
    """Each length group's dev tune labels: the whole-document entry plan's instances, holdout utilities left out."""
    held = holdout.holdout_utilities(root)
    out = {}
    for g in ("short", "long"):
        plan = _json(root / rp.ENTRY_PLAN["whole_document", g])
        out[g] = set() if plan is None else {i["label"] for i in plan["instances"] if str(i.get("eiaid")) not in held}
    return out


def summarize(root: Path) -> dict[str, Any]:
    probe_plan = _json(root / rp.PROBE_PLAN)
    rd = Reader(root, populations(root))
    by_model, pairs = {}, []
    for m in rp.MODELS:
        by_model[m], ps = _model(rd, m, high_name(high_settings(root, probe_plan, m), m))
        pairs += ps
    sizing = _sizing(root)
    return {
        "label": "dev", "report_rule": rp.REPORT_RULE,
        "measures": [{"key": k, "name": nm, "definition": d} for k, nm, d in scorecard.MEASURES],
        "population_n": {g: len(v) for g, v in rd.populations.items()},
        "settings": _settings(root, probe_plan),
        "representative": _representative(rd),
        "excluded_after_representative": None if sizing is None else sizing.get("excluded_after_representative"),
        "sizing": sizing,
        "committed": _committed(rd),
        "models": by_model,
        "pairs": pairs,
        "spend": _spend(rd),
        "runs": _runs(rd),
    }


# --- the page ---------------------------------------------------------------------------------------------------------

INTRO = ("Dev tune instances only. Exploratory: the same tune instances informed earlier choices, and there is no "
         "multiplicity correction. Counts with Wilson 95% intervals on the instance count. The one-sided exact "
         "McNemar test (effort high better) is reported and decides nothing. List $ is the reported tokens at the "
         "pinned prices (what the ledger charges and the guard reserves against); billed $ is what the provider "
         "recorded in each reply (`usage.cost`), usually lower. Written by `uv run utc dev-reasoning-report` from the "
         "committed plans, probe records and runs at $0.")


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cols: Sequence[str]) -> list[str]:
    return [_line(cols), _line(["---"] * len(cols))]


def _usd(x: Any, fmt: str = ".6f") -> str:
    return "—" if x is None else f"${x:{fmt}}"


def _val(x: Any) -> str:
    return "—" if x is None else str(x)


def _billed_text(x: float | None, missing: int) -> str:
    return f"— ({missing} without a billed cost)" if missing else _usd(x)


def _settings_page(s: Mapping[str, Any]) -> list[str]:
    lines = _table(["Model", "Endpoint", "Provider", "$/M in", "$/M out", "Listing efforts", "Effort sent",
                    "max_tokens", "Committed setting", "Not run (listing)", "Cells left out (context need)"])
    probes = _table(["Model", "Variant", "Effort", "Status", "Ok", "Served by", "Latency s", "Reasoning tokens",
                     "Charged $", "Billed $"])
    for m in s["models"].values():
        efforts = "—" if not m["listing_read"] else ", ".join(m["listing_efforts"] or []) or "none named"
        sent = NOT_RUN if m["effort_sent"] is None else \
            m["effort_sent"] + (f" ({m['variant']})" if m["variant"] else "")
        cells = "; ".join(f"{g}: {code} (needs {m['context_need'].get(g)} tokens)"
                          for g, code in m["cell_exclusions"].items()) or "—"
        lines.append(_line([m["name"], f"`{m['endpoint']}`", m["provider"], f"{m['usd_per_m_in']:g}",
                            f"{m['usd_per_m_out']:g}", efforts, sent, _val(m["max_tokens"]), m["committed"],
                            ", ".join(m["not_run"]) or "—", cells]))
        for p in m["probes"]:
            made = p["status"] != NOT_RUN
            probes.append(_line([m["name"], p["variant"], _val(p["effort"]), p["status"],
                                 ("yes" if p["ok"] else "no") if made else "—", _val(p.get("served_by")),
                                 _val(p.get("latency_s")), _val(p.get("reasoning_tokens")),
                                 _usd(p.get("charged_usd")), _usd(p.get("billed_usd"))]))
    note = [] if s["probe_plan_written"] else ["", f"Probe plan: {NOT_RUN} (not written)."]
    return [*lines, *note, "", "Probes:", "", *probes]


def _representative_page(reps: Sequence[Mapping[str, Any]], excluded: Mapping[str, Any] | None) -> list[str]:
    lines = _table(["Plan", "Model", "Group", "Condition", "Status", "Calls", "Stop", "Length", "Reasoning tokens",
                    "Completion tokens", "Transport errors", "Charged $", "List $", "Billed $", "Final correct"])
    for r in reps:
        head = [f"`{r['name']}`", r["model"], r["group"], r["condition"], r["status"]]
        if "calls" not in r:
            lines.append(_line([*head, *["—"] * 10]))
            continue
        lines.append(_line([*head, str(r["calls"]), str(r["stop"]), str(r["length"]), str(r["reasoning_tokens"]),
                            str(r["completion_tokens"]), str(r["transport_errors"]), _usd(r["charged_usd"]),
                            _usd(r["list_usd"]), _billed_text(r["billed_usd"], r["billed_missing"]),
                            "—" if r["final_correct"] is None else f"{r['final_correct']}/1"]))
    left = "not measured yet (no subset plan written)" if excluded is None else \
        "; ".join(f"{rp.NAMES.get(m, m)}: {', '.join(codes)}" for m, codes in excluded.items()) or "none"
    return [*lines, "", f"Left out after the representative runs: {left}."]


def _sizing_page(s: Mapping[str, Any] | None) -> list[str]:
    if s is None:
        return [f"{NOT_RUN.capitalize()}: no subset plan is written."]
    lines = [f"- Available: {_usd(s['available_usd'])} (probes {_usd(s['probe_spend_usd'])}, representative "
             f"{_usd(s['representative_spend_usd'])}); margin {s['margin']}.",
             f"- Jobs with a call refused by its own cap: {s['cap_refused_jobs']}.",
             f"- Anecdotal: {'yes' if s['anecdotal'] else 'no'}.", "", *_table(["Model", "Group", "Job $", "Chosen N"])]
    for m, by in s["cells"].items():
        for g, v in by.items():
            lines.append(_line([rp.NAMES.get(m, m), g, _usd(v), _val(s["chosen"].get(m, {}).get(g))]))
    lines += ["", *_table(["Set (cells)", "N"])]
    lines += [_line(["; ".join(f"{rp.NAMES.get(m, m)} {g}" for m, g in st["cells"]), str(st["n"])]) for st in s["sets"]]
    lines += ["", "Sequence: " + ", ".join(f"`{q['name']}` ({_usd(q['sized_usd'])})" for q in s["sequence"]) + "."]
    return lines


def _committed_page(rows: Sequence[Mapping[str, Any]], n: Mapping[str, int]) -> list[str]:
    lines = [f"Populations: {n['short']} up to 20k tokens, {n['long']} over.", "",
             *_table(["Model", "Group", "Run", "Setting", "Final correct"])]
    for r in rows:
        value = f"{r['k']}/{r['n']}" if r["status"] == "scored" else r["status"]
        lines.append(_line([r["model"], r["group"], f"`{r['run']}`", r["setting"], value]))
    return lines


def _extra(r: Mapping[str, Any]) -> list[str]:
    nulls = f" ({r['reasoning_tokens_null']} ok calls unreported, counted 0)" if r["reasoning_tokens_null"] else ""
    per_correct = f"— ({r['billed_missing']} without a billed cost)" if r["billed_missing"] else \
        _usd(r["billed_usd_per_correct"])
    return [str(r["stopped_at_max_tokens"]), str(r["transport_errors"]),
            f"{r['reasoning_tokens_per_instance']:g}{nulls}", f"{r['completion_tokens_per_instance']:g}", per_correct]


def _rows_table(rows: Sequence[Mapping[str, Any]], names: Mapping[str, str], keys: list[str]) -> list[str]:
    lines = _table(["Row", "n", *(col for col, _ in TUNE_COLUMNS), *EXTRA_COLUMNS])
    width = 1 + len(TUNE_COLUMNS) + len(EXTRA_COLUMNS)
    for r in rows:
        if "cell" not in r:
            lines.append(_line([r["name"], r["status"], *["—"] * (width - 1)]))
            continue
        c = r["cell"]
        lines.append(_line([r["name"], str(c["n"]), *(tune_value(c, key) for _, key in TUNE_COLUMNS), *_extra(r)]))
    return lines + reasons([(r["name"], r["cell"]) for r in rows if "cell" in r], keys, names)


def _model_page(mm: Mapping[str, Any], names: Mapping[str, str], keys: list[str]) -> list[str]:
    groups = ", ".join(mm["all_groups"]) or "none"
    lines = [f"Groups in All: {groups}."]
    for g in GROUPS:
        lines += ["", f"### {mm['name']}: {GROUP_TITLES[g]}", "", *_rows_table(mm["groups"][g], names, keys)]
    return lines


def _pairs_page(pairs: Sequence[Mapping[str, Any]]) -> list[str]:
    if not pairs:
        return [f"{NOT_RUN.capitalize()}: no model has both rows of a group."]
    lines = _table(["Model", "Group", "n", "High correct", "Committed correct", "High only", "Committed only",
                    "Difference (points)", "McNemar one-sided p"])
    for p in pairs:
        d = p["difference_points"]
        lines.append(_line([p["model"], p["group"], str(p["n"]), str(p["high_correct"]), str(p["committed_correct"]),
                            str(p["high_only"]), str(p["committed_only"]), "—" if d is None else f"{d:+.1f}",
                            f"{p['mcnemar_one_sided_p']:.4f}"]))
    return lines


def _spend_page(spend: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = _table(["Model", "Step", "Ledger charge $", "Provider billed $"])
    for m, steps in spend.items():
        for step in STEPS:
            x = steps[step]
            lines.append(_line([rp.NAMES[m], step, _usd(x["charged_usd"]),
                                _billed_text(x["billed_usd"], x.get("billed_missing", 0))]))
    return [*lines, "", "Live calls only (cached replays cost nothing). A failed call the provider billed is in the "
                        "ledger only, not in the billed column."]


def _runs_page(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = _table(["Plan", "Status", "Scored", "Cached jobs", "Worst case $", "Sized $", "Charged $", "Billed $"])
    for r in runs:
        if not r["written"]:
            lines.append(_line([f"`{r['plan']}`", f"{NOT_RUN} (no plan)", *["—"] * 6]))
            continue
        lines.append(_line([f"`{r['plan']}`", r["status"], "yes" if r["scored"] else "no", _val(r["cached_jobs"]),
                            _usd(r["worst_case_usd"]), _usd(r["sized_usd"]), _usd(r["charged_usd"]),
                            _usd(r["billed_usd"])]))
    return lines


def render(s: Mapping[str, Any]) -> str:
    names = {m["key"]: m["name"] for m in s["measures"]}
    keys = [m["key"] for m in s["measures"]]
    lines = ["# Reasoning effort high on the cheap models (dev)", "", INTRO, "",
             f"**Report rule.** {s['report_rule']}",
             "", "## Settings and probes", "", *_settings_page(s["settings"]),
             "", "## Representative tariffs", "",
             *_representative_page(s["representative"], s["excluded_after_representative"]),
             "", "## Subset sizing", "", *_sizing_page(s["sizing"]),
             "", "## Committed rows on the whole population", "", *_committed_page(s["committed"], s["population_n"])]
    for mm in s["models"].values():
        lines += ["", f"## {mm['name']}", "", *_model_page(mm, names, keys)]
    lines += ["", "## Paired", "", *_pairs_page(s["pairs"]),
              "", "## Spend", "", *_spend_page(s["spend"]),
              "", "## Runs", "", *_runs_page(s["runs"])]
    return "\n".join(lines) + "\n"


__all__ = ["Facts", "Reader", "committed_label", "facts", "high_name", "high_settings", "populations", "render",
           "summarize"]
