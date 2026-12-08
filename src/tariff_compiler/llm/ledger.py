"""Persisted spend ledger with transactional reservations.

One SQLite file is the global source of truth across processes and agents. Every paid call:

1. ``reserve``: under SQLite's write lock (``BEGIN IMMEDIATE``), refuse if
   committed + outstanding reservations + this call's worst case > soft cap, or if the same
   holds for the call's experiment sub-budget. Unknown experiments are refused (fail closed).
2. ``commit``: reconcile from provider-reported usage. The committed charge is the larger of
   the provider-reported cost and tokens x list price, so a discount or a unit surprise in the
   provider's cost field can never make the ledger under-count.
3. ``mark_errored``: the call failed after it may have reached the provider. The reservation
   stays held (counts against the cap) until ``reconcile_errored`` records the real charge.

Run limits (the owner's; raised 2026-12-07 from $7.00 / $6.75): a $10.00 ceiling for the whole run, an in-code
soft cap of $9.75, and three sub-budgets (spike $1.00, dev_runs $3.25, unallocated $0.50) seeded into every
new ledger file; further sub-budgets are added by the owner with ``set_budget``. Only the models in
``models.ALLOWED_MODELS`` can be reserved. A ledger may be built with a *lower* soft cap (tests), never a higher one,
and the sub-budgets can never sum above the soft cap. The soft cap stored in a ledger file is raised only by
``set_soft_cap`` (the owner's command), never above the in-code constant.
A probe that finds a missing usage field or a cost above the worst case calls ``stop``: every later
reservation is refused until the owner clears it.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tariff_compiler.llm.models import ALLOWED_MODELS

RUN_CEILING_USD = 10.00
DEFAULT_SOFT_CAP_USD = 9.75
RUN_BUDGETS: dict[str, float] = {"spike": 1.00, "dev_runs": 3.25, "unallocated": 0.50}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS budgets (experiment TEXT PRIMARY KEY, cap_usd REAL NOT NULL CHECK (cap_usd >= 0));
CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    experiment TEXT NOT NULL REFERENCES budgets(experiment),
    model TEXT NOT NULL,
    prompt_tokens_est INTEGER NOT NULL,
    max_tokens INTEGER NOT NULL,
    reserved_usd REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('reserved', 'errored', 'committed')),
    provider_cost_usd REAL,
    computed_cost_usd REAL,
    charged_usd REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    error TEXT,
    settled_at TEXT,
    route TEXT,
    served_provider TEXT
);
"""


class BudgetRefused(RuntimeError):
    """The guard refused a reservation; nothing was sent."""


class PaidWorkStopped(BudgetRefused):
    """A probe (or the owner) stopped all paid work; see ``Ledger.stop_reason``."""


@dataclass(frozen=True)
class Totals:
    committed_usd: float
    held_usd: float  # outstanding reservations, including errored calls not yet reconciled
    soft_cap_usd: float

    @property
    def headroom_usd(self) -> float:
        return self.soft_cap_usd - self.committed_usd - self.held_usd


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


class Ledger:
    def __init__(self, path: Path, soft_cap_usd: float = DEFAULT_SOFT_CAP_USD, busy_timeout_s: float = 60.0):
        if not 0 <= soft_cap_usd <= DEFAULT_SOFT_CAP_USD:
            raise ValueError(f"soft cap must be within [0, {DEFAULT_SOFT_CAP_USD}] (run ceiling {RUN_CEILING_USD})")
        self.path = Path(path)
        self.busy_timeout_s = busy_timeout_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=60)
        try:
            con.executescript(_SCHEMA)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("INSERT OR IGNORE INTO meta VALUES ('soft_cap_usd', ?)", (repr(soft_cap_usd),))
            if con.execute("SELECT COUNT(*) FROM budgets").fetchone()[0] == 0:
                scale = min(1.0, soft_cap_usd / sum(RUN_BUDGETS.values()))
                con.executemany("INSERT INTO budgets VALUES (?, ?)", [(k, v * scale) for k, v in RUN_BUDGETS.items()])
            con.commit()
        finally:
            con.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """A write transaction holding SQLite's RESERVED lock for its whole duration."""
        con = sqlite3.connect(self.path, timeout=self.busy_timeout_s, isolation_level=None)
        try:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            con.execute("COMMIT")
        finally:
            con.close()

    # --- configuration ------------------------------------------------------------------

    @staticmethod
    def _cap(con: sqlite3.Connection) -> float:
        """The stored soft cap, never above the run's soft cap whatever the file says."""
        return min(float(con.execute("SELECT value FROM meta WHERE key='soft_cap_usd'").fetchone()[0]), DEFAULT_SOFT_CAP_USD)

    def soft_cap(self) -> float:
        con = sqlite3.connect(self.path)
        try:
            return self._cap(con)
        finally:
            con.close()

    def budgets(self) -> dict[str, float]:
        con = sqlite3.connect(self.path)
        try:
            return dict(con.execute("SELECT experiment, cap_usd FROM budgets ORDER BY experiment").fetchall())
        finally:
            con.close()

    def set_budget(self, experiment: str, cap_usd: float) -> None:
        """Owner tool: move money between sub-budgets. Refused if the sub-budgets would sum above the soft cap."""
        with self._tx() as con:
            others = con.execute("SELECT COALESCE(SUM(cap_usd), 0) FROM budgets WHERE experiment != ?", (experiment,)).fetchone()[0]
            if others + cap_usd > self._cap(con) + 1e-9:
                raise BudgetRefused(f"sub-budgets would sum to {others + cap_usd:.2f} > soft cap {self._cap(con):.2f}")
            con.execute(
                "INSERT INTO budgets VALUES (?, ?) ON CONFLICT(experiment) DO UPDATE SET cap_usd=excluded.cap_usd",
                (experiment, cap_usd),
            )

    def set_soft_cap(self, cap_usd: float) -> float:
        """Owner tool: change the soft cap stored in this ledger file. Refused above the in-code soft cap (the run's
        ceiling holds whatever the file says) and below what the sub-budgets already sum to (they never sum above the
        cap). Returns the cap now in force."""
        if not 0 <= cap_usd <= DEFAULT_SOFT_CAP_USD:
            raise BudgetRefused(f"soft cap {cap_usd:.2f} is outside [0, {DEFAULT_SOFT_CAP_USD}] (run ceiling {RUN_CEILING_USD})")
        with self._tx() as con:
            allotted = con.execute("SELECT COALESCE(SUM(cap_usd), 0) FROM budgets").fetchone()[0]
            if allotted > cap_usd + 1e-9:
                raise BudgetRefused(f"sub-budgets sum to {allotted:.2f} > soft cap {cap_usd:.2f}")
            con.execute("UPDATE meta SET value=? WHERE key='soft_cap_usd'", (repr(cap_usd),))
            return self._cap(con)

    def stop(self, reason: str) -> None:
        """Stop all paid work (a probe found the cost bound broken); every later reservation is refused."""
        with self._tx() as con:
            con.execute("INSERT INTO meta VALUES ('paid_stop', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (f"{_now()} {reason[:300]}",))

    def stop_reason(self) -> str | None:
        con = sqlite3.connect(self.path)
        try:
            row = con.execute("SELECT value FROM meta WHERE key='paid_stop'").fetchone()
        finally:
            con.close()
        return row[0] if row else None

    def clear_stop(self, note: str) -> None:
        """Owner only: resume paid work after a stop was investigated."""
        with self._tx() as con:
            con.execute("DELETE FROM meta WHERE key='paid_stop'")
            con.execute("INSERT INTO meta VALUES ('paid_stop_cleared', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (f"{_now()} {note[:300]}",))

    # --- accounting -------------------------------------------------------------------

    @staticmethod
    def _sums(con: sqlite3.Connection, experiment: str | None = None) -> tuple[float, float]:
        where, args = ("WHERE experiment = ?", (experiment,)) if experiment else ("", ())
        committed, held = con.execute(
            f"""SELECT COALESCE(SUM(CASE WHEN status='committed' THEN charged_usd END), 0),
                       COALESCE(SUM(CASE WHEN status IN ('reserved','errored') THEN reserved_usd END), 0)
                FROM calls {where}""",
            args,
        ).fetchone()
        return float(committed), float(held)

    def totals(self, experiment: str | None = None) -> Totals:
        with self._tx() as con:
            c, h = self._sums(con, experiment)
            cap = self._cap(con)
            if experiment:
                row = con.execute("SELECT cap_usd FROM budgets WHERE experiment=?", (experiment,)).fetchone()
                cap = float(row[0]) if row else 0.0
        return Totals(c, h, cap)

    def reserve(
        self,
        experiment: str,
        model: str,
        prompt_tokens_est: int,
        max_tokens: int,
        worst_case_usd: float,
        route: str | None = None,
    ) -> str:
        if worst_case_usd < 0 or prompt_tokens_est < 0 or max_tokens <= 0:
            raise ValueError("invalid reservation")
        if model not in ALLOWED_MODELS:
            raise BudgetRefused(f"model {model!r} is not on the allow-list {sorted(ALLOWED_MODELS)}")
        with self._tx() as con:
            stop = con.execute("SELECT value FROM meta WHERE key='paid_stop'").fetchone()
            if stop is not None:
                raise PaidWorkStopped(f"paid work is stopped: {stop[0]}")
            row = con.execute("SELECT cap_usd FROM budgets WHERE experiment=?", (experiment,)).fetchone()
            if row is None:
                raise BudgetRefused(f"experiment {experiment!r} has no sub-budget")
            cap = self._cap(con)
            c, h = self._sums(con)
            if c + h + worst_case_usd > cap:
                raise BudgetRefused(
                    f"global soft cap: committed {c:.4f} + held {h:.4f} + worst case {worst_case_usd:.4f} > {cap:.2f}"
                )
            ec, eh = self._sums(con, experiment)
            if ec + eh + worst_case_usd > float(row[0]):
                raise BudgetRefused(
                    f"sub-budget {experiment!r}: committed {ec:.4f} + held {eh:.4f} + worst case {worst_case_usd:.4f} > {row[0]:.2f}"
                )
            rid = uuid.uuid4().hex
            con.execute(
                "INSERT INTO calls (id, created_at, experiment, model, prompt_tokens_est, max_tokens, reserved_usd, status, route) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved', ?)",
                (rid, _now(), experiment, model, prompt_tokens_est, max_tokens, worst_case_usd, route),
            )
            return rid

    def commit(
        self,
        reservation_id: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        computed_cost_usd: float,
        provider_cost_usd: float | None,
        served_provider: str | None = None,
    ) -> float:
        """Settle a reservation from provider usage; returns the charged amount."""
        charged = max(computed_cost_usd, provider_cost_usd or 0.0)
        with self._tx() as con:
            cur = con.execute(
                "UPDATE calls SET status='committed', prompt_tokens=?, completion_tokens=?, computed_cost_usd=?, "
                "provider_cost_usd=?, charged_usd=?, settled_at=?, served_provider=? WHERE id=? AND status IN ('reserved','errored')",
                (prompt_tokens, completion_tokens, computed_cost_usd, provider_cost_usd, charged, _now(), served_provider,
                 reservation_id),
            )
            if cur.rowcount != 1:
                raise KeyError(f"no open reservation {reservation_id}")
        return charged

    def mark_errored(self, reservation_id: str, error: str) -> None:
        """The reservation keeps counting against every cap until reconciled."""
        with self._tx() as con:
            cur = con.execute(
                "UPDATE calls SET status='errored', error=? WHERE id=? AND status='reserved'", (error[:200], reservation_id)
            )
            if cur.rowcount != 1:
                raise KeyError(f"no open reservation {reservation_id}")

    def reconcile_errored(self, reservation_id: str, charged_usd: float, note: str) -> None:
        """Record the real charge of an errored call (e.g. from the provider's usage page)."""
        if charged_usd < 0:
            raise ValueError("charge must be >= 0")
        with self._tx() as con:
            cur = con.execute(
                "UPDATE calls SET status='committed', charged_usd=?, error=COALESCE(error,'') || ' | reconciled: ' || ?, "
                "settled_at=? WHERE id=? AND status='errored'",
                (charged_usd, note[:200], _now(), reservation_id),
            )
            if cur.rowcount != 1:
                raise KeyError(f"no errored reservation {reservation_id}")

    def by_model(self) -> dict[str, dict[str, float]]:
        con = sqlite3.connect(self.path)
        try:
            rows = con.execute(
                "SELECT model, experiment, COUNT(*), COALESCE(SUM(CASE WHEN status='committed' THEN charged_usd END), 0) "
                "FROM calls GROUP BY model, experiment ORDER BY model, experiment").fetchall()
        finally:
            con.close()
        return {f"{m}|{e}": {"calls": n, "committed_usd": round(c, 6)} for m, e, n, c in rows}

    def open_reservations(self) -> list[tuple[str, str, str, float, str | None]]:
        with self._tx() as con:
            return con.execute(
                "SELECT id, experiment, status, reserved_usd, error FROM calls WHERE status IN ('reserved','errored') ORDER BY created_at"
            ).fetchall()
