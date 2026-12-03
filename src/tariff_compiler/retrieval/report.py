"""``docs/dev-retrieval.md``, generated from committed result files only ($0): keyword recall at each k, and each
retrieval arm beside the whole-document retry baseline on the same instances and model.

Each retrieval run's rows are its score's ``by_length`` (``devrun.score.by_length``, written by ``utc dev-score
--plan``): per length group and model, correct at full coverage, hard fails, and tokens and $ per instance.

* ``whole_document``: the same quantities for the whole-document retry baseline, from the committed baselines summary
  (``runs/dev-baselines/summary.json``: correct, hard fails) and the two run summaries behind it
  (``runs/m3-dev/summary.json`` for the short documents, ``runs/long-dev/summary.json`` for the long ones: tokens).
* ``render``: the page. Every number is dev; a rate carries its Wilson interval; an arm not run is "not run yet",
  and a row a plan's shrink rule dropped (whole document, or a model left out of the default-k run) says so (that
  run is not pending).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tariff_compiler.bench.plan import DEEPSEEK, GLM
from tariff_compiler.devrun import score as score_mod
from tariff_compiler.diagnosis.report import DROPPED, absent_reason
from tariff_compiler.retrieval.recall import K_GRID
from tariff_compiler.runs.preflight import GROUPS
from tariff_compiler.runs.stats import exact_pct

NOT_RUN = "not run yet"
GROUP_NAME = {"short": "up to 20k tokens", "long": "over 20k tokens", "all": "all"}
MODEL_NAME = {GLM: "GLM", DEEPSEEK: "DeepSeek"}
WHOLE_RUNS = {"short": "m3-dev", "long": "long-dev"}  # the run summary holding each group's whole-document tokens


def whole_document(baselines: Mapping[str, Any], run_summaries: Mapping[str, Mapping[str, Any] | None]
                   ) -> dict[str, dict[str, Any]]:
    """Per group and model: the whole-document retry baseline's row, or ``{"not_run": True}`` (with ``"dropped":
    True`` when the baselines summary's sources show a plan's shrink rule dropped that model there). ``run_summaries``:
    the ``summary.json`` of ``WHOLE_RUNS`` by run name (None if absent)."""
    out: dict[str, dict[str, Any]] = {}
    for g in GROUPS:
        out[g] = {}
        for m in MODEL_NAME:
            b = baselines["table"][g].get(m) or {"not_run": True}
            runs = [run_summaries.get(WHOLE_RUNS[x]) for x in (("short", "long") if g == "all" else (g,))]
            per = [((s or {}).get("by_model") or {}).get(m) for s in runs]
            if b.get("not_run") or any(t is None for t in per):
                dropped = b.get("not_run") and absent_reason(baselines.get("sources", {}), g, m) == DROPPED
                out[g][m] = {"not_run": True, "dropped": True} if dropped else {"not_run": True}
                continue
            used = (sum(int(t["prompt_tokens"]) for t in per if t), sum(int(t["completion_tokens"]) for t in per if t))
            out[g][m] = score_mod.length_row(m, b["n"], b["correct_at_full_coverage"]["k"], b["hard_fail"]["k"], used)
    return out


def _cells(r: Mapping[str, Any] | None) -> str:
    if not r or r.get("not_run"):
        return f"{DROPPED if r and r.get('dropped') else NOT_RUN} | | | | |"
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
           default: Mapping[str, Any] | None, whole: Mapping[str, Mapping[str, Any]],
           k_selection: Mapping[str, Any] | None) -> str:
    """``k_arms``: per k, the k run's ``by_length`` (None: not run yet). ``default``: {"k", "plan", "by_length",
    "dropped_models"} of the default-k run (``by_length`` None until it is scored; ``dropped_models``: models the
    shrink rule left out of it, shown as dropped, not pending), or None before the default k is chosen. ``k_selection``:
    the committed k plans' ``selection`` (their instance count and the holdout left out), None if not written."""
    lines = ["# Dev retrieval (generated by `utc dev-retrieval-report`, $0)", "",
             "Dev only. Retrieval sends the top k pages of a BM25 page index (query: the descriptor's utility, sector "
             "and schedule name and fixed generic terms; never the answer key) in place of the whole document, in page "
             "order behind their page numbers, to the retry baseline B2 (one call, one V0/V1 retry; sample 0, "
             "temperature 0). Rates are Wilson 95% on instance counts, not clustered by utility. Tokens are the "
             "provider's reported prompt tokens over all attempts; $ is list price on reported usage, cached calls "
             "counted.", ""]
    lines += _recall_lines(recall)
    if k_selection is None:
        population = f"the dev instances over 20k tokens (k plans {NOT_RUN})"
    else:
        left = int(k_selection["holdout_left_out"])
        tune = "all tune: the holdout has none" if left == 0 else f"tune only: {left} holdout left out"
        population = f"the {k_selection['n']} dev instances over 20k tokens ({tune})"
    lines += ["", "## k on the long tune instances, GLM (dev)", "",
              f"Each k run is GLM's retry baseline on {population}, beside the whole-document row for the same "
              "instances and model.", "", *HEADER,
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
    dropped = set((default or {}).get("dropped_models") or ())
    lines += ["", "| Documents | " + HEADER[0][2:], "| --- " + HEADER[1]]
    for g in GROUPS:
        for m in MODEL_NAME:
            arm = {"not_run": True, "dropped": True} if m in dropped else (by.get(g) or {}).get(m)
            lines.append(f"| {GROUP_NAME[g]} | whole document | {MODEL_NAME[m]} | {_cells(whole[g].get(m))}")
            lines.append(f"| {GROUP_NAME[g]} | top k pages | {MODEL_NAME[m]} | {_cells(arm)}")
    return "\n".join(lines) + "\n"
