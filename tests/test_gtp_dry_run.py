"""Checks on ``gtp/e5.py`` at its public interface, for mutants an earlier suite let through.

``utc gtp-e5-dry-run`` is driven end to end on an invented world: an invented baselines-style plan, split and bench,
invented URDB snapshot rows (flattened as the snapshot CSV is) and invented one-page documents; nothing under ``data/``
is read. Expected values come from the module's pinned set rule and output contract (docstring: the manifest is one
sorted-key JSON line per item; the summary is totals only, indented 2 with sorted keys, plus the plan path, the plan's
sha256 and the sha256 of the manifest's bytes) and from the GT-P characterization literal ($10.50 -> $8.61 for label
"La", pinned by test_gtp's characterization test).
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from tariff_compiler import holdout, viewer
from tariff_compiler.data import urdb
from tariff_compiler.devrun import plan as devrun_plan
from tariff_compiler.devrun import wiring as devrun_wiring
from tariff_compiler.gtp import e5
from tariff_compiler.gtp import ops as g
from tariff_compiler.ir.importer import import_record
from tariff_compiler.spike import wiring as spike_wiring

SPLIT = {
    "sha256": "S" * 64,
    "utilities": {"1": "dev", "7": "dev", "3": "test"},
    "instances": {"La": "dev", "Lb": "dev", "Lc": "dev", "Ld": "dev", "Lx": "test", "Lz": "dev"},
}
INSTANCES = [
    {"label": "La", "eiaid": 1, "doc_sha256": "d1"},
    {"label": "Lb", "eiaid": 7, "doc_sha256": "d7"},
    {"label": "Lc", "eiaid": 1, "doc_sha256": "d1"},
    {"label": "Ld", "eiaid": 1, "doc_sha256": "d1"},
]
INDEX_ROWS = [
    *INSTANCES,
    {"label": "Lx", "eiaid": 3, "doc_sha256": "d3"},
    {"label": "Lz", "eiaid": 1, "doc_sha256": "d1"},
]
PAGES = {"d1": ["Customer Charge: $10.50 per month"], "d7": ["Basic Charge $0.40 per day\nEnergy 9.12¢ per kWh"]}
# snapshot rows as the CSV flattens them (strings); Lc's schedule is not 12x24, so its import fails; Ld has no row;
# Lz is not in the plan
SNAPSHOT = [
    {
        "label": "La",
        "eiaid": "1",
        "sector": "Residential",
        "name": "R",
        "fixedchargefirstmeter": "10.5",
        "fixedchargeunits": "$/month",
    },
    {
        "label": "Lb",
        "eiaid": "7",
        "sector": "Residential",
        "name": "R",
        "fixedchargefirstmeter": "0.4",
        "fixedchargeunits": "$/day",
    },
    {
        "label": "Lc",
        "eiaid": "1",
        "sector": "Residential",
        "name": "R",
        "energyratestructure/period0/tier0rate": "0.1",
        "energyweekdayschedule": "[[0]]",
        "energyweekendschedule": "[[0]]",
    },
    {
        "label": "Lz",
        "eiaid": "1",
        "sector": "Residential",
        "name": "R",
        "fixedchargefirstmeter": "9.99",
        "fixedchargeunits": "$/month",
    },
]
LOCK = holdout.Lock(frozenset({"7"}), True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The dry run's inputs and outputs pointed at an invented world under tmp_path."""
    plan_path = tmp_path / "prereg" / "m3-dev-plan.json"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(json.dumps({"instances": INSTANCES}, indent=1) + "\n")
    index = viewer.Index.build(SPLIT, INDEX_ROWS)
    calls = {"snapshot": 0, "pages": []}

    def rows():
        calls["snapshot"] += 1
        yield from (dict(r) for r in SNAPSHOT)

    def pages_for(sha):
        calls["pages"].append(sha)
        return list(PAGES[sha])

    monkeypatch.setattr(devrun_plan, "PLAN_PATH", plan_path)
    monkeypatch.setattr(devrun_wiring, "pinned_bench", lambda: SimpleNamespace(split=SPLIT, index=index))
    monkeypatch.setattr(urdb, "iter_snapshot_rows", rows)
    monkeypatch.setattr(spike_wiring, "_pages_loader", lambda: pages_for)
    monkeypatch.setattr(holdout, "load", lambda *a, **k: LOCK)
    out = tmp_path / "out"  # neither out/work/gtp nor out/runs/gtp-e5 exists yet
    monkeypatch.setattr(e5, "ITEMS", out / "work" / "gtp" / "e5-items.jsonl")
    monkeypatch.setattr(e5, "BLOBS", out / "work" / "gtp" / "blobs")
    monkeypatch.setattr(e5, "SUMMARY", out / "runs" / "gtp-e5" / "dry-run.json")
    return SimpleNamespace(plan_path=plan_path, index=index, calls=calls, pages_for=pages_for, tmp=tmp_path)


def _expected(world, blob_root):
    """The set the pinned rule gives for INSTANCES: GTs imported from the snapshot rows (Lc's import fails, Ld has no
    row), built by ``build_set`` over the same documents."""
    gts = {
        "La": import_record(urdb.row_to_urdb_json(SNAPSHOT[0]), "d1").program,
        "Lb": import_record(urdb.row_to_urdb_json(SNAPSHOT[1]), "d7").program,
    }
    return e5.build_set({"instances": INSTANCES}, SPLIT, world.index, gts.get, world.pages_for, LOCK, blob_root)


def test_dry_run_refuses_a_non_dev_plan_before_any_urdb_row_or_document_is_read(world):
    world.plan_path.write_text(json.dumps({"instances": [*INSTANCES, {"label": "Lx", "eiaid": 3, "doc_sha256": "d3"}]}))
    with pytest.raises(e5.GTPRefused) as e:
        e5.dry_run()
    assert e.value.reason == "non_dev_instance" and e.value.detail == [{"label": "Lx", "reason": "label_not_dev"}]
    assert world.calls == {"snapshot": 0, "pages": []}
    assert not e5.ITEMS.exists() and not e5.SUMMARY.exists()


def test_build_set_refusal_names_each_non_dev_instance(world):
    plan = {"instances": [*INSTANCES, {"label": "Lx", "eiaid": 3, "doc_sha256": "d3"}]}
    with pytest.raises(e5.GTPRefused) as e:
        e5.build_set(plan, SPLIT, world.index, lambda lab: None, world.pages_for, LOCK, world.tmp)
    assert (e.value.reason, e.value.detail) == ("non_dev_instance", [{"label": "Lx", "reason": "label_not_dev"}])


def test_dry_run_with_no_gt_writes_the_manifest_into_a_new_directory(world, monkeypatch):
    """No item is built, so no blob creates the work directory first: the manifest's own directory is created."""
    monkeypatch.setattr(urdb, "iter_snapshot_rows", lambda: iter(()))
    summary = e5.dry_run()
    assert (summary["items"], summary["ok"], summary["by_op"]["value_price"]) == (8, 0, {"gt_unavailable": 4})
    assert len(e5.ITEMS.read_text().splitlines()) == 8 and not e5.BLOBS.exists()


def test_dry_run_writes_the_sorted_key_manifest_and_a_totals_only_summary_with_the_plan_and_manifest_hashes(world):
    summary = e5.dry_run()
    manifest = e5.ITEMS.read_text()
    rows = [json.loads(ln) for ln in manifest.splitlines()]
    want_rows, want_summary = _expected(world, world.tmp / "blobs2")
    assert manifest == "".join(json.dumps(r, sort_keys=True) + "\n" for r in want_rows)
    assert rows == want_rows
    want_summary |= {
        "plan": "prereg/m3-dev-plan.json",
        "plan_sha256": hashlib.sha256(world.plan_path.read_bytes()).hexdigest(),
        "items_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
    }
    assert summary == want_summary
    assert e5.SUMMARY.read_text() == json.dumps(want_summary, indent=2, sort_keys=True) + "\n"
    assert e5.SUMMARY.read_text().startswith('{\n  "by_op": {')  # 2-space indent, sorted keys
    # facts of the invented world, by hand: 4 instances, 8 items; Lc (import failed) and Ld (no row) have no GT
    assert (summary["instances"], summary["items"]) == (4, 8)
    reasons = {(r["label"], r["op"]): (r["status"], r["reason"]) for r in rows}
    no_gt = [v for (lab, _), v in reasons.items() if lab in ("Lc", "Ld")]
    assert no_gt == [("skipped", "gt_unavailable")] * 4
    # La's value op is the GT-P characterization: $10.50 -> $8.61 under the pinned seed and label "La"
    la = next(r for r in rows if (r["label"], r["op"]) == ("La", "value_price"))
    assert la["status"] == "ok" and la["seed"] == g.SEED
    blob = (e5.BLOBS / la["doc_blob"][:2] / la["doc_blob"]).read_bytes()
    assert blob == json.dumps(["Customer Charge: $8.61 per month"]).encode()
    assert world.calls["snapshot"] == 1 and sorted(set(world.calls["pages"])) == ["d1", "d7"]
    # run again over the existing output directories: same bytes (deterministic), and it does not fail on them
    first = (manifest, e5.SUMMARY.read_text())
    assert e5.dry_run() == summary and (e5.ITEMS.read_text(), e5.SUMMARY.read_text()) == first


def test_dry_run_rows_carry_ids_ops_and_outcomes_and_blobs_are_canonical_json(world):
    e5.dry_run()
    rows = [json.loads(ln) for ln in e5.ITEMS.read_text().splitlines()]
    skipped = {"label", "eiaid", "doc_sha256", "op", "side", "seed", "status", "reason"}
    built = skipped | {"detail", "checks"}
    for r in rows:
        if r["reason"] == "gt_unavailable":
            assert set(r) == skipped
        elif r["status"] == "ok":
            assert set(r) == built | {"doc_blob", "gt_blob"}
        else:
            assert set(r) == built
        assert r["side"] == ("holdout" if r["eiaid"] == 7 else "tune") and r["seed"] == "gtp-v1"
    oks = [r for r in rows if r["status"] == "ok"]
    assert oks and any(r["label"] == "Lb" for r in oks)
    for r in oks:  # content-addressed, sorted keys, non-ASCII kept as is (Lb's page prints "¢")
        for key in ("doc_blob", "gt_blob"):
            data = (e5.BLOBS / r[key][:2] / r[key]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == r[key]
            assert data == json.dumps(json.loads(data), sort_keys=True, ensure_ascii=False).encode()
        gt = json.loads((e5.BLOBS / r["gt_blob"][:2] / r["gt_blob"]).read_bytes())
        assert "fixed_charges" in gt and gt != {}
    lb_doc = next((e5.BLOBS / r["doc_blob"][:2] / r["doc_blob"]).read_bytes() for r in oks if r["label"] == "Lb")
    assert "¢".encode() in lb_doc


def test_summarize_counts_by_op_reason_side_check_and_candidate_reason():
    rows = [
        {
            "op": "value_price",
            "side": "tune",
            "status": "ok",
            "reason": "ok",
            "checks": {"old_absent": True, "new_present": True},
            "detail": {"candidate_reasons": {"value_not_printed": 2}},
        },
        {
            "op": "value_price",
            "side": "holdout",
            "status": "ok",
            "reason": "ok",
            "checks": {"old_absent": True, "new_present": False},
            "detail": {"candidate_reasons": {"value_not_printed": 3, "not_distinctive": 1}},
        },
        {"op": "value_price", "side": "tune", "status": "skipped", "reason": "gt_unavailable"},
        {
            "op": "format_split",
            "side": "holdout",
            "status": "skipped",
            "reason": "no_candidate",
            "checks": None,
            "detail": {"candidate_reasons": {"too_small": 4}},
        },
        {"op": "format_split", "side": "tune", "status": "skipped", "reason": "no_candidate", "detail": None},
        {"op": "format_split", "side": "tune", "status": "ok", "reason": "ok"},
        {"op": "value_price", "side": "holdout", "status": "skipped", "reason": "gt_unavailable"},
    ]
    assert e5.summarize(rows, 3, 9) == {
        "gtp_version": "gtp-v1",
        "seed": "gtp-v1",
        "max_items": 150,
        "instances": 9,
        "items": 7,
        "over_cap": 3,
        "ok": 3,
        "skipped": 4,
        "by_op": {"format_split": {"no_candidate": 2, "ok": 1}, "value_price": {"gt_unavailable": 2, "ok": 2}},
        "by_side": {"tune": {"items": 4, "ok": 2}, "holdout": {"items": 3, "ok": 1}},
        "validator_checks": {"value_price": {"new_present:fail": 1, "new_present:pass": 1, "old_absent:pass": 2}},
        "candidate_skip_reasons": {
            "format_split": {"too_small": 4},
            "value_price": {"not_distinctive": 1, "value_not_printed": 5},
        },
    }
    assert list(e5.summarize(rows, 0, 1)["by_op"]["value_price"]) == ["gt_unavailable", "ok"]  # sorted reasons
