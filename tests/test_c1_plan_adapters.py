"""Round trips of the declared plan adapters (hillclimb §12.3): the frozen tests hand ``m4score.derive``,
``choose_tau`` and ``score_instance`` a plan's JSON wrapped in ``LoopPlan.from_json`` / ``DevPlan.from_json``, so
those parsers must keep every key they read exactly as the JSON holds it. Invented plans only."""

from __future__ import annotations

from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tariff_compiler.devrun.plan import DevPlan, LoopPlan

PROPS = settings(derandomize=True, max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])

text = st.text(max_size=12)
money = st.floats(min_value=0, max_value=10, allow_nan=False)
small = st.integers(min_value=0, max_value=50)
json_leaf = st.none() | st.booleans() | small | money | text
model_settings = st.dictionaries(text, st.recursive(json_leaf, lambda c: st.dictionaries(text, c, max_size=3),
                                                    max_leaves=6), max_size=3)
ids = {"label": text, "eiaid": st.integers(min_value=1, max_value=99999), "doc_sha256": text, "complexity": text}
prompt = st.fixed_dictionaries({"path": text, "retry_overhead_tokens_est": small})


def loop_plans() -> st.SearchStrategy[dict[str, Any]]:
    loop = st.fixed_dictionaries({"r_max_run": small, "r_max_grid": st.lists(small, max_size=4), "slice_usd": money})
    b2n = st.fixed_dictionaries({"n_max": small, "max_schema_retries": small, "temperature_samples_1_plus": money,
                                 "slice_usd": money})
    instance = st.fixed_dictionaries(ids | {"loop_worst_usd": money})
    return st.fixed_dictionaries({"instances": st.lists(instance, max_size=4), "settings": model_settings,
                                  "prompt": prompt, "loop": loop, "b2n": b2n,
                                  "procedures": st.dictionaries(text, text, max_size=4)})


def dev_plans() -> st.SearchStrategy[dict[str, Any]]:
    call = st.fixed_dictionaries({"model": text, "sample_index": small,
                                  "temperature": st.sampled_from([0, 0.0, 0.7, 1])})
    return st.fixed_dictionaries({"experiment": text, "instances": st.lists(st.fixed_dictionaries(ids), max_size=4),
                                  "calls_per_instance": st.lists(call, max_size=3),
                                  "models": st.dictionaries(text, model_settings, max_size=3), "prompt": prompt,
                                  "max_schema_retries": small, "slice_usd": money})


@PROPS
@given(plan=loop_plans())
def test_property_loop_plan_round_trip(plan):
    assert LoopPlan.to_json(LoopPlan.from_json(plan)) == plan


@PROPS
@given(plan=dev_plans())
def test_property_dev_plan_round_trip(plan):
    assert DevPlan.to_json(DevPlan.from_json(plan)) == plan
