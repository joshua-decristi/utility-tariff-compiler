"""Energy-spec plans: the price table their calls are sent and reserved at."""

from __future__ import annotations

import pytest

from tariff_compiler.bench.plan import GLM
from tariff_compiler.devrun import reasoning_plans as rp


def test_an_energy_spec_plan_sends_glm_at_the_effort_high_table_only_when_it_records_it_unchanged() -> None:
    plan = {"name": "energy-spec-rep", "experiment": "spec_refinement", "price_overrides": rp.override_block()}
    glm = rp.plan_prices(plan)[GLM]
    # the effort-high route and price, not the roster's lower GLM input price
    assert (glm.endpoint, glm.usd_per_m_in, glm.usd_per_m_out) == ("relace/fp4", 0.0399, 0.0815)
    changed = {**plan["price_overrides"], GLM: {**plan["price_overrides"][GLM], "usd_per_m_out": 0.0784}}
    for edit in ({"price_overrides": changed}, {"experiment": "routing"}):
        with pytest.raises(rp.RunRefused) as e:
            rp.plan_prices(plan | edit)
        assert e.value.reason == "price_overrides_not_the_rule's"
