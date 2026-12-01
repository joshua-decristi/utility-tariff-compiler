"""PySAM worker process: JSON lines on stdin -> JSON lines on stdout.

Request:  {"id": n, "rates": <ElectricityRates dict>, "jobs": [{"profile": "<.npy path>",
           "month_scale": [12 floats] | null, "add": [[hour, kwh], ...] | null}]}
Response: {"id": n, "bills": [[12 monthly bills], ...]} or {"id": n, "error": "..."}

Runs untrusted rate programs inside a C extension, so it lives in its own process; the parent
enforces a wall-clock timeout and an RSS ceiling and restarts it on violation.
"""

from __future__ import annotations

import json
import sys

import numpy as np

HOURS = 8760
_MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_OF_HOUR = np.repeat(np.arange(12), [d * 24 for d in _MONTH_DAYS])


def main() -> None:
    import PySAM.Utilityrate5 as ur

    profiles: dict[str, np.ndarray] = {}
    for line in sys.stdin:
        req = json.loads(line)
        try:
            m = ur.new()
            m.Lifetime.analysis_period = 1
            m.Lifetime.inflation_rate = 0
            m.Lifetime.system_use_lifetime_output = 0
            m.SystemOutput.gen = [0.0] * HOURS
            m.SystemOutput.degradation = [0]
            m.Load.load_escalation = [0]
            m.ElectricityRates.assign(req["rates"])
            bills = []
            for job in req["jobs"]:
                path = job["profile"]
                if path not in profiles:
                    profiles[path] = np.load(path)
                load = profiles[path].copy()
                if job.get("month_scale"):
                    load *= np.asarray(job["month_scale"])[MONTH_OF_HOUR]
                for h, kwh in job.get("add") or []:
                    load[h] += kwh
                m.Load.load = load.tolist()
                m.execute(0)
                bills.append(list(m.Outputs.year1_monthly_utility_bill_w_sys))
            out = {"id": req["id"], "bills": bills}
        except Exception as e:  # report, keep serving
            out = {"id": req["id"], "error": f"{type(e).__name__}: {str(e).strip()[:300]}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
