"""Two- and three-family cross-model agreement (V4) and the per-length baseline summary, on invented outputs and a
table comparator (tolerance ratios given by hand). Expected values follow the spec's V4: integer tolerance units,
0 if equivalent (ratio <= 1), else max(1, floor(ratio)); a reference-family output is compared with the other
families' outputs and V4 is the larger; a member with no runnable program is left out; with no valid comparator V4
is the worst value."""

from __future__ import annotations

import math

import pytest

from tariff_compiler.diagnosis.baselines import Output, agreement, rows, summarize
from tariff_compiler.orchestrator.select import Comparator

GLM, DS, QWEN = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash"
RATIO = {frozenset(("g", "d")): 3.7, frozenset(("g", "q")): 0.5, frozenset(("d", "q")): 12.2}


def cmp() -> Comparator:
    return Comparator(lambda a, b: (RATIO[frozenset((a["id"], b["id"]))] <= 1.0, RATIO[frozenset((a["id"], b["id"]))]))


def out(model, status="incorrect", canon=True, label="L1", hard=False, v2=0, v5=False) -> Output:
    cid = {GLM: "g", DS: "d", QWEN: "q"}[model]
    return Output(label, model, status, hard, v2, v5, {"id": cid} if canon else None)


@pytest.mark.parametrize(("present", "want"), [
    # all three runnable: GLM max(floor 3.7, 0) = 3; DeepSeek max(3, 12) = 12; Qwen max(0, 12) = 12
    ({GLM: out(GLM), DS: out(DS), QWEN: out(QWEN)},
     {GLM: (3.0, 3.0), DS: (3.0, 12.0), QWEN: (None, 12.0)}),
    # Qwen ran but has no runnable program: left out as a comparator; its own V4 is the worst value
    ({GLM: out(GLM), DS: out(DS), QWEN: out(QWEN, "compile_failed", canon=False)},
     {GLM: (3.0, 3.0), DS: (3.0, 3.0), QWEN: (None, math.inf)}),
    # DeepSeek not runnable: GLM's only two-family comparator is gone (worst); three-family keeps Qwen (0)
    ({GLM: out(GLM), DS: out(DS, "compile_failed", canon=False), QWEN: out(QWEN)},
     {GLM: (math.inf, 0.0), DS: (math.inf, math.inf), QWEN: (None, 0.0)}),
    # Qwen not run on this instance: three-family is undefined
    ({GLM: out(GLM), DS: out(DS)}, {GLM: (3.0, None), DS: (3.0, None)}),
    # DeepSeek not run: neither is defined for GLM
    ({GLM: out(GLM), QWEN: out(QWEN)}, {GLM: (None, None), QWEN: (None, None)}),
])
def test_two_and_three_family_v4_by_hand(present, want):
    got = agreement(present, cmp())
    assert {m: (v["v4_two"], v["v4_three"]) for m, v in got.items()} == want


def test_scores_flags_and_not_run_cells_by_hand():
    """Short group, two instances, all three models; long group, GLM and DeepSeek only.
    L1: GLM wrong (V2 1), DeepSeek right, Qwen wrong. L2: everyone right and agreeing (ratio 0.5).
    L3 (long): GLM wrong, DeepSeek right, disagreeing (3.7)."""
    ratio = {"L1": RATIO, "L2": {k: 0.5 for k in RATIO}, "L3": RATIO}
    inst = [
        {GLM: out(GLM, v2=1), DS: out(DS, "correct"), QWEN: out(QWEN)},
        {GLM: out(GLM, "correct", label="L2"), DS: out(DS, "correct", label="L2"), QWEN: out(QWEN, "correct", label="L2")},
        {GLM: out(GLM, label="L3"), DS: out(DS, "correct", label="L3")},
    ]
    rs = rows(inst, {"L1": "short", "L2": "short", "L3": "long"}.__getitem__,
              lambda lab: Comparator(lambda a, b: (ratio[lab][frozenset((a["id"], b["id"]))] <= 1,
                                                   ratio[lab][frozenset((a["id"], b["id"]))])))
    by = {(r["label"], r["model"]): r for r in rs}
    assert by[("L1", GLM)]["S_two"] == (0, 1, 3.0, 0) and by[("L1", GLM)]["S_prime_three"] == (0, 3.0, 0)
    assert by[("L1", QWEN)]["S_two"] is None and by[("L3", GLM)]["v4_three"] is None
    s = summarize(rs, {"short": {GLM, DS, QWEN}, "long": {GLM, DS}})["table"]
    g = s["short"][GLM]
    assert (g["n"], g["correct_at_full_coverage"]["k"]) == (2, 1)
    # GLM short: the wrong L1 output is flagged by two- and three-family V4 (3); the right L2 one by neither (0)
    assert (g["v4_two"]["flags_wrong"]["k"], g["v4_two"]["flags_wrong"]["n"], g["v4_two"]["flags_right"]["k"]) == (1, 1, 0)
    assert g["v4_three"]["auroc"] == 1.0 and g["S_prime_three"]["flags_right"]["n"] == 1
    # DeepSeek short: right on L1 yet flagged (3 vs GLM; 12 vs Qwen): a false flag; nothing wrong to catch
    d = s["short"][DS]
    assert (d["v4_three"]["flags_right"]["k"], d["v4_three"]["flags_wrong"]["n"], d["v4_three"]["auroc"]) == (1, 0, None)
    assert s["short"][QWEN]["v4_two"] is None and s["short"][QWEN]["v4_three"]["flags_wrong"]["k"] == 1
    assert s["long"][QWEN] == {"not_run": True} and s["long"][GLM]["v4_three"] is None
    assert s["all"][GLM]["n"] == 3 and s["all"][QWEN] == {"not_run": True}
