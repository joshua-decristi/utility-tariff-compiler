"""Golden files for the written formats.

Plans, run rows, score rows, trace spans and report tables are written by code that may be retyped (dicts
become records parsed once at the edge). A record type that spells ``10`` as ``10.0``, sorts keys that were written
in insertion order, drops a ``None`` field, writes ``Infinity`` where ``"worst"`` was written, or escapes non-ASCII
text would change a committed file format. These tests build each format from invented inputs that contain exactly
those cases and compare the bytes (volatile values masked) with ``tests/golden/``. Run rows and trace spans are
covered by the scripted runs of ``test_scripted_runs.py``; plans, score rows and report tables are here. Each is
serialized the way its writer in ``*/wiring.py`` serializes it (plans ``indent=2`` in insertion order; score summaries
``indent=2, sort_keys``; item rows one ``sort_keys`` line each).

The golden files are **characterization** output recorded before a large refactor.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np

from scripted_world import (
    DS,
    FLAT,
    GLM,
    GOOD_L1,
    PAGES,
    ROWS,
    SPLIT,
    WRONG_L2,
    check_golden,
    desc,
    root_with_prompts,
)
from tariff_compiler import viewer
from tariff_compiler.bench import plan as spike_plan_mod
from tariff_compiler.compiler.baselines import Attempt
from tariff_compiler.devrun import b3, m4score
from tariff_compiler.devrun import plan as m3plan_mod
from tariff_compiler.devrun import plan as m4plan
from tariff_compiler.devrun import score as score_mod
from tariff_compiler.engine.contract import Profile
from tariff_compiler.engine.engine import BillEngine
from tariff_compiler.orchestrator.trace import jsonable
from tariff_compiler.spike import prompt as spike_prompt


def _plan_text(p: dict) -> str:
    return json.dumps(p, indent=2) + "\n"  # devrun/wiring.py, devrun/m4wiring.py, pipeline.py


def test_plans_for_every_runner_keep_their_bytes(tmp_path):
    """The spike, baselines, loop and B3 plans from invented rows: non-ASCII plan text, integer token counts and an
    integer slice in a float field, ``None`` (no EIA-861 zip), insertion-ordered keys."""
    root = root_with_prompts(tmp_path)
    spike = spike_plan_mod.build_plan(
        ROWS[:2], copy.deepcopy(SPLIT), prompt_sha256=spike_prompt.sha256(root / spike_plan_mod.PROMPT_PATH)
    )
    m3 = m3plan_mod.build_plan(
        ROWS[:2], SPLIT, viewer.Index.build(SPLIT, ROWS[:2]), root=root, descriptor_of=desc, eia861_zip_sha256=None
    )
    (root / m4plan.PLAN_FILE).write_text(_plan_text(m3))
    m4 = m4plan.build_loop_plan(m3, root)
    b3plan = b3.build_plan(m3, slice_usd=1)  # an int slice in a float field
    for name, p in (("p05", spike), ("m3", m3), ("m4", m4), ("b3", b3plan)):
        check_golden(f"plans/{name}-plan.json", _plan_text(p))
    # non-ASCII ("§" in the plan text) is written escaped, as json.dumps' default does
    assert "\\u00a7" in _plan_text(m3) and "§" in m3["plan"]


GT = {
    "L1": {
        "label": "L1",
        "eiaid": 1,
        "sector": "Residential",
        "name": "Schedule R",
        "fixedchargefirstmeter": 10,
        "fixedchargeunits": "$/month",
        "energyratestructure": [[{"rate": 0.10}]],
        "energyweekdayschedule": FLAT,
        "energyweekendschedule": FLAT,
    },
    "L2": {
        "label": "L2",
        "eiaid": 2,
        "sector": "Commercial",
        "name": "Schedule G",
        "energyratestructure": [[{"rate": 0.09}]],
        "energyweekdayschedule": FLAT,
        "energyweekendschedule": FLAT,
    },
}


def _att(i: int, status: str, content: str = "") -> dict:
    return Attempt(
        i, status, content=content, finish_reason="stop", prompt_tokens=500, completion_tokens=300, charged_usd=0.0
    ).as_dict()


def test_single_call_score_rows_summary_and_report_table_keep_their_bytes(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    np.save(d / "c.npy", np.full(8760, 1.0))
    panel = [Profile("c", str(d / "c.npy"), np.full(8760, 1.0))]
    plan = {
        "instances": [
            {"label": "L1", "eiaid": 1, "doc_sha256": "d1", "complexity": "flat"},
            {"label": "L2", "eiaid": 2, "doc_sha256": "d2", "complexity": "flat"},
        ],
        "calls_per_instance": [{"model": GLM, "sample_index": 0}, {"model": DS, "sample_index": 0}],
    }
    records = [
        {"label": "L1", "model": GLM, "sample_index": 0, "attempts": [_att(0, "ok", GOOD_L1)]},
        {"label": "L1", "model": DS, "sample_index": 0, "attempts": [_att(0, "ok", "no JSON"), _att(1, "ok", GOOD_L1)]},
        {"label": "L2", "model": GLM, "sample_index": 0, "attempts": [_att(0, "ok", WRONG_L2)]},
        {"label": "L2", "model": DS, "sample_index": 0, "attempts": [_att(0, "failed")]},
    ]
    with BillEngine(cache_path=tmp_path / "bills.sqlite", workers=1) as engine:
        rows = score_mod.score_dev(
            plan,
            records,
            gt_for=GT.__getitem__,
            pages_for=PAGES.__getitem__,
            panel_for=lambda s: panel,
            engine=engine,
            meta_for=lambda lab: None,
            eia_price_for=lambda u, s: 0.11 if u == 1 else None,
        )
    s = score_mod.summarize(rows, records)
    check_golden("scores/m3-rows.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    check_golden("scores/m3-summary.json", json.dumps(s, indent=2, sort_keys=True) + "\n")
    check_golden(
        "scores/m3-results.md", score_mod.render(s, {"commit": "c0ffee", "status": "completed", "plan_sha256": "p"})
    )


def _loop_row(config: str, label: str, status: str, v4: float, s: list, decision: str | None = None) -> dict:
    return {
        "config": config,
        "label": label,
        "eiaid": 1 if label == "i0" else 2,
        "status": status,
        "hard_fail": False,
        "usd": 0.001 if label == "i0" else 2,
        "reason": "x",
        "v4": v4,
        "S": s,
        "S_prime": [0, v4, 0],
        "decision": decision,
        "decision_reason": "clean" if decision else None,
        "replay_cache_miss": False,
        "b2n_selection": "majority",
    }


def test_loop_summary_and_report_table_keep_their_bytes_with_infinity_and_none():
    """V4 'worst' (an infinite disagreement) must be written as the string ``"worst"``; a ``None`` decision, integer
    dollars and the not-run configurations keep their spelling."""
    items = []
    for label, status, v4 in (("i0", "correct", 0), ("i1", "incorrect", math.inf), ("i2", "compile_failed", 3.0)):
        rows = [
            _loop_row(c, label, status, v4, [0, 1 if v4 else 0, v4, 0], "accept" if c == "full_system" else None)
            for c in ("loop", "full_system", "B2-n", f"B2|{GLM}")
        ]
        items.append({"label": label, "rows": rows})
    s = m4score.summarize(items)
    text = json.dumps(s, indent=2, sort_keys=True) + "\n"
    assert "Infinity" not in text and '"worst"' in text
    check_golden("scores/m4-summary.json", text)
    der = {
        "r_max": 1,
        "correct_by_r": {"1": 2, "2": 2, "3": 2},
        "loop_mean_usd_by_r": {"1": 1e-05},
        "n": 3,
        "loop_mean_usd": 1e-05,
        "b2_glm_mean_usd": 4.2e-05,
    }
    tau = {
        "tau_v4": None,
        "coverage_by_tau": {"0": 0.5, "None": 1.0},
        "instances_in_coverage": 3,
        "replay_cache_miss": 0,
    }
    check_golden(
        "scores/m4-results.md",
        m4score.render(s, der, tau, {"runs": {"loop": {"commit": "c0ffee"}}, "cache_misses": {}}),
    )
    check_golden("scores/m4-items.jsonl", "".join(json.dumps(jsonable(it), sort_keys=True) + "\n" for it in items))
