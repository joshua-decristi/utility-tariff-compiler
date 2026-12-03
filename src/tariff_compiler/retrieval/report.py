"""``docs/dev-retrieval.md``, generated from committed result files only ($0): keyword recall at each k, and each
retrieval arm beside the whole-document retry baseline on the same instances and model.

* ``arm_summary``: what ``utc dev-score --plan`` adds to a retrieval run's ``score.json`` (key ``by_length``): per
  length group (``short``: up to the 20k-token limit; ``long``: over; ``all``) and model, the retry baseline's (B2)
  correct at full coverage and hard fails (Wilson 95% on the instance count), and per instance the prompt and
  completion tokens the provider reported over all attempts and their cost at list price (cached calls counted, so a
  call an earlier run already paid for costs what it cost then).
* ``whole_document``: the same quantities for the whole-document retry baseline, from the committed baselines summary
  (``runs/dev-baselines/summary.json``: correct, hard fails) and the two run summaries behind it
  (``runs/m3-dev/summary.json`` for the short documents, ``runs/long-dev/summary.json`` for the long ones: tokens).
* ``render``: the page. Every number is dev; a rate carries its Wilson interval; an arm not run is "not run yet".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, DOC_TOKEN_LIMIT, GLM
from tariff_compiler.devrun.run import SavedB2Job
from tariff_compiler.llm.models import price_for
from tariff_compiler.retrieval.recall import GROUPS, K_GRID
from tariff_compiler.runs import stats
from tariff_compiler.runs.stats import exact_pct

NOT_RUN = "not run yet"
GROUP_NAME = {"short": "up to 20k tokens", "long": "over 20k tokens", "all": "all"}
MODEL_NAME = {GLM: "GLM", DEEPSEEK: "DeepSeek"}
WHOLE_RUNS = {"short": "m3-dev", "long": "long-dev"}  # the run summary holding each group's whole-document tokens


def group_of(approx_tokens: int) -> str:
    return "long" if approx_tokens > DOC_TOKEN_LIMIT else "short"


def _row(model: str, n: int, correct: int, hard: int, tokens: tuple[int, int]) -> dict[str, Any]:
    """One arm's row from its counts and its (prompt, completion) token totals."""
    prompt, completion = tokens
    return {"n": n, "correct_at_full_coverage": stats.rate(correct, n), "hard_fail": stats.rate(hard, n),
            "prompt_tokens_per_instance": round(prompt / n, 1),
            "completion_tokens_per_instance": round(completion / n, 1),
            "usd_per_instance": round(price_for(model).usage_usd(prompt, completion) / n, 6)}


def arm_summary(plan: Mapping[str, Any], items: Iterable[Mapping[str, Any]], records: Iterable[Mapping[str, Any]]
                ) -> dict[str, dict[str, Any]]:
    """Per group and model (only those the run's ``plan`` calls), from its B2 score rows and its call records; an
    instance whose answer key gives no program (``gt_unavailable``) is left out of every count."""
    group = {i["label"]: group_of(int(i["approx_tokens"])) for i in plan["instances"]}
    models = [c["model"] for c in plan["calls_per_instance"]]
    scored = {(r["label"], r["model"]): r for r in items if r["baseline"] == "B2" and r["status"] != "gt_unavailable"}
    tokens: dict[tuple[str, str], tuple[int, int]] = {}
    for job in map(SavedB2Job.from_json, records):
        ok = [a for a in job.attempts if a.status == "ok"]
        tokens[job.label, job.model] = (sum(a.prompt_tokens for a in ok), sum(a.completion_tokens for a in ok))
    out: dict[str, dict[str, Any]] = defaultdict(dict)
    for g in GROUPS:
        for m in models:
            keys = [(lab, m) for lab, gg in group.items() if g in ("all", gg) and (lab, m) in scored]
            if not keys:
                continue
            used = (sum(tokens.get(k, (0, 0))[0] for k in keys), sum(tokens.get(k, (0, 0))[1] for k in keys))
            out[g][m] = _row(m, len(keys), sum(scored[k]["status"] == "correct" for k in keys),
                             sum(bool(scored[k]["hard_fail"]) for k in keys), used)
    return dict(out)


def whole_document(baselines: Mapping[str, Any], run_summaries: Mapping[str, Mapping[str, Any] | None]
                   ) -> dict[str, dict[str, Any]]:
    """Per group and model: the whole-document retry baseline's row, or ``{"not_run": True}``. ``run_summaries``:
    the ``summary.json`` of ``WHOLE_RUNS`` by run name (None if absent)."""
    out: dict[str, dict[str, Any]] = {}
    for g in GROUPS:
        out[g] = {}
        for m in MODEL_NAME:
            b = baselines["table"][g].get(m) or {"not_run": True}
            runs = [run_summaries.get(WHOLE_RUNS[x]) for x in (("short", "long") if g == "all" else (g,))]
            per = [((s or {}).get("by_model") or {}).get(m) for s in runs]
            if b.get("not_run") or any(t is None for t in per):
                out[g][m] = {"not_run": True}
                continue
            used = (sum(int(t["prompt_tokens"]) for t in per if t), sum(int(t["completion_tokens"]) for t in per if t))
            out[g][m] = _row(m, b["n"], b["correct_at_full_coverage"]["k"], b["hard_fail"]["k"], used)
    return out


def _cells(r: Mapping[str, Any] | None) -> str:
    if not r or r.get("not_run"):
        return f"{NOT_RUN} | | | | |"
    return (f"{r['n']} | {exact_pct(r['correct_at_full_coverage'])} | {exact_pct(r['hard_fail'])} | "
            f"{r['prompt_tokens_per_instance']:,.0f} | ${r['usd_per_instance']:.5f} |")


HEADER = ["| Arm | Model | n (dev) | Correct at full coverage (dev) | Hard fail (dev) | Input tokens per instance "
          "(dev) | $ per instance (dev, list price) |", "| --- | --- | --- | --- | --- | --- | --- |"]


def _recall_lines(recall: Mapping[str, Any]) -> list[str]:
    lines = ["## Keyword recall of the answer key's schedule pages (dev, $0)", "",
             "Source: `runs/dev-retrieval/recall.json` (`utc retrieval-recall`). Answer-key pages: " +
             recall["answer_key_pages"] + ". Page recall = answer-key pages in the top k / answer-key pages; all "
             "pages = instances whose every answer-key page is in the top k; any page = at least one. Wilson 95% on "
             "the count (pages within a document are not independent, so the page interval is too narrow).", "",
             "| Documents | k | Instances | Page recall (dev) | All pages (dev) | Any page (dev) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for g in GROUPS:
        for k in K_GRID:
            t = recall["table"][g][str(k)]
            lines.append(f"| {GROUP_NAME[g]} | {k} | {t['instances']} | {exact_pct(t['page_recall'])} | "
                         f"{exact_pct(t['all_pages'])} | {exact_pct(t['any_page'])} |")
    for k in K_GRID:
        t = recall["holdout_totals"][str(k)]
        lines.append(f"| holdout (counts only, in the rows above) | {k} | {t['instances']} | " +
                     " | ".join(f"{t[m]['k']}/{t[m]['n']}" for m in ("page_recall", "all_pages", "any_page")) + " |")
    top = recall["table"]["all"][str(recall["largest_k"])]["page_recall"]
    verdict = "under" if recall["under_floor_at_largest_k"] else "at or over"
    lines += ["", f"Page recall at k = {recall['largest_k']} over all dev instances is {exact_pct(top)}, {verdict} the "
              f"{100 * recall['recall_floor']:.0f}% floor."]
    if recall["under_floor_at_largest_k"]:
        lines.append("Keyword search misses too many schedule pages: **embedding search is listed for the owner** "
                     "(not built yet).")
    return lines


def render(recall: Mapping[str, Any], k_arms: Mapping[int, Mapping[str, Any] | None],
           default: Mapping[str, Any] | None, whole: Mapping[str, Mapping[str, Any]]) -> str:
    """``k_arms``: per k, the k run's ``by_length`` (None: not run yet). ``default``: {"k", "plan", "by_length"} of the
    default-k run (``by_length`` None until it is scored), or None before the default k is chosen."""
    lines = ["# Dev retrieval (generated by `utc dev-retrieval-report`, $0)", "",
             "Dev only. Retrieval sends the top k pages of a BM25 page index (query: the descriptor's utility, sector "
             "and schedule name and fixed generic terms; never the answer key) in place of the whole document, in page "
             "order behind their page numbers, to the retry baseline B2 (one call, one V0/V1 retry; sample 0, "
             "temperature 0). Rates are Wilson 95% on instance counts, not clustered by utility. Tokens are the "
             "provider's reported prompt tokens over all attempts; $ is list price on reported usage, cached calls "
             "counted.", ""]
    lines += _recall_lines(recall)
    lines += ["", "## k on the long tune instances, GLM (dev)", "",
              "Each k run is GLM's retry baseline on the 39 dev instances over 20k tokens (all tune: the holdout has "
              "none), beside the whole-document row for the same instances and model.", "", *HEADER,
              f"| whole document | GLM | {_cells(whole['long'].get(GLM))}"]
    for k in K_GRID:
        arm = k_arms.get(k)
        lines.append(f"| top {k} pages | GLM | {_cells((arm or {}).get('long', {}).get(GLM))}")
    lines += ["", "## Default k on every dev instance, GLM and DeepSeek (dev)", ""]
    if default is None:
        lines.append(f"Default k: {NOT_RUN} (chosen by `utc plan-retrieval-default` once the three k runs are scored: "
                     "most correct, a tie to the smaller k).")
        by: Mapping[str, Any] = {}
    else:
        lines.append(f"Default k = {default['k']} (plan `{default['plan']}`). Holdout instances are in these totals "
                     "and never listed.")
        by = default.get("by_length") or {}
    lines += ["", "| Documents | " + HEADER[0][2:], "| --- " + HEADER[1]]
    for g in GROUPS:
        for m in MODEL_NAME:
            lines.append(f"| {GROUP_NAME[g]} | whole document | {MODEL_NAME[m]} | {_cells(whole[g].get(m))}")
            lines.append(f"| {GROUP_NAME[g]} | top k pages | {MODEL_NAME[m]} | {_cells((by.get(g) or {}).get(m))}")
    return "\n".join(lines) + "\n"
