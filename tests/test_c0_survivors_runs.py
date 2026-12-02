"""C0 (hillclimb v10 §12.1 G): checks for runner behaviour the mutation baseline found unchecked or checked only by
chance. Protected from contraction-base on.

The scripted world of ``tests/test_c0_e2e.py`` (invented documents, canned replies, fake transport, $0).
"""

from __future__ import annotations

import json
import threading
from typing import Any

from c0_world import GLM, PAGES, Scripted, client, desc
from tariff_compiler.devrun import plan as m4plan
from tariff_compiler.devrun.run import RunDeps as M4Deps, run_b2n, run_loop
from tariff_compiler.devrun.run import run_dev
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.ledger import Ledger
from test_c0_e2e import M4_TABLE, _dev_deps, _m3_world


class Overlap:
    """Wraps a transport and records the most calls ever in flight at once. The first call waits (at most
    ``wait_s``) for a second one to arrive, so a run with two workers overlaps for certain, and a run with one
    worker shows ``max_in_flight == 1`` after a single bounded wait."""

    def __init__(self, inner: Any, wait_s: float = 1.0) -> None:
        self.inner, self.wait_s = inner, wait_s
        self.lock, self.second = threading.Lock(), threading.Event()
        self.in_flight = self.max_in_flight = self.calls = 0

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        with self.lock:
            self.in_flight += 1
            self.calls += 1
            first = self.calls == 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            if self.in_flight >= 2:
                self.second.set()
        try:
            if first:
                self.second.wait(self.wait_s)
            return self.inner.post_json(url, body, timeout)
        finally:
            with self.lock:
                self.in_flight -= 1


def test_a_one_worker_b2n_run_sends_one_call_at_a_time(tmp_path):
    t = Scripted(M4_TABLE)
    led = Ledger(tmp_path / "ledger.sqlite")
    m3, bench, by = _m3_world(tmp_path, t, led)
    root = tmp_path / "root"
    (root / m4plan.PLAN_FILE).write_text(json.dumps(m3, indent=2) + "\n")
    plan = m4plan.build_loop_plan(m3, root)

    def m4deps(transport: Any) -> M4Deps:
        return M4Deps(plan=plan, split=bench.split, index=bench.index, bench_sha256=bench.sha256,
                      descriptor_of=lambda lab: desc(by[lab]),
                      meta_of=lambda lab: Meta(utility_eia_id=by[lab]["eiaid"], schedule_code=by[lab]["name"].lower()),
                      load_pages=PAGES.__getitem__, client=client(tmp_path, transport, led),
                      commit=lambda: ("c0ffee", False), out_dir=tmp_path / "runs" / "m4-dev", root=root)

    run_dev(_dev_deps(tmp_path, m3, bench, by, t, led), workers=1)
    run_loop(m4deps(t), workers=1)
    (tmp_path / "runs" / "m4-dev" / "derivation.json").write_text(json.dumps({"n": 3}))
    probe = Overlap(t)
    run_b2n(m4deps(probe), workers=1)
    assert (probe.calls, probe.max_in_flight) == (4, 1)  # samples 1 and 2 on both instances, one at a time
    assert all(b["model"] == GLM for b in t.calls[-4:])
