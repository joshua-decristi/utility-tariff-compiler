"""V5 coarse plausibility (spec §10.1): one sector-typical panel load; the candidate's bill per kWh against the
utility's EIA-861 total average price for the sector; flag if the ratio is outside [0.1, 3.0].

The load is the sector panel's first profile (the probe base of ``engine/contract.py``) with the record's
applicability scaling, simulated through the one scoring path (``canonical`` program -> PySAM). Bill per kWh =
annual bill / annual kWh of that scaled profile. No per-utility judgment: the price comes from
``data/eia861.py`` (bundled rows, Q18). V5 abstains (``flag = False``, ``status = "abstain"``) when the utility
and sector have no EIA price or the candidate has no runnable program.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from tariff_compiler.engine.contract import ProbeContext
from tariff_compiler.engine.engine import BillEngine, EngineError, Job

LOW, HIGH = 0.1, 3.0


V5Status = Literal["ok", "flag", "abstain"]


@dataclass(frozen=True)
class V5Result:
    status: V5Status
    reason: str = ""
    ratio: float | None = None
    bill_per_kwh: float | None = None
    eia_price: float | None = None

    @property
    def flag(self) -> bool:
        return self.status == "flag"

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reason": self.reason, "ratio": None if self.ratio is None else round(self.ratio, 4),
                "bill_per_kwh": None if self.bill_per_kwh is None else round(self.bill_per_kwh, 6), "eia_price": self.eia_price}


def v5(engine: BillEngine, canon: dict[str, Any] | None, ctx: ProbeContext, eia_price: float | None) -> V5Result:
    if eia_price is None or eia_price <= 0:
        return V5Result("abstain", "no_eia_price")
    if canon is None:
        return V5Result("abstain", "not_runnable", eia_price=eia_price)
    base, s = ctx.panel[0], ctx.scale[0]
    try:
        annual = float(engine.bills(canon, [Job(base.path, (s,) * 12)])[0].sum())
    except EngineError as e:
        return V5Result("abstain", f"engine_error:{e.reason}", eia_price=eia_price)
    kwh = float(base.kwh.sum()) * s
    per_kwh = annual / kwh
    ratio = per_kwh / eia_price
    return V5Result("flag" if not LOW <= ratio <= HIGH else "ok", "", ratio, per_kwh, eia_price)
