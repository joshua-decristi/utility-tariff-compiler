"""``V2Result.failing``: the (path, code) pairs of the checked constants that do not pass, in document order. A constant
of value 0 is not checked (``zero_exempt``) and so is never a failure, the same rule ``v2`` counts ``failures`` by."""

from __future__ import annotations

from tariff_compiler.ir.model import RateProgram
from tariff_compiler.verify.v2 import V2Result, v2

PAGES = ["Rate schedule", "Customer Charge: $12.00 per month. Energy Charge: 10.0¢ per kWh"]


def const(value: float, unit: str, quote: str) -> dict[str, object]:
    return {"value": value, "unit": unit, "charge_class": "base",
            "provenance": {"spans": [{"page": 2, "quote": quote}], "op": "identity"}}


def test_failing_leaves_out_passing_and_zero_exempt_constants_and_keeps_document_order():
    r = V2Result(by_path={"/a": "value_not_in_quote", "/b": "ok", "/c": "zero_exempt", "/d": "no_span"})
    assert r.failing() == [("/a", "value_not_in_quote"), ("/d", "no_span")]


def test_failing_agrees_with_the_failure_count_of_v2():
    program = RateProgram.model_validate({
        "fixed_charges": [const(12.0, "$/month", "Customer Charge: $12.00 per month"),
                          const(0.0, "$/month", "Customer Charge"),
                          const(7.0, "$/month", "Customer Charge: $12.00 per month")]})
    r = v2(program, PAGES)
    assert (r.failures, r.zero_exempt) == (1, 1)
    assert r.failing() == [("/fixed_charges/2", "value_not_in_quote")]
