"""Persisted spend ledger with transactional reservations (spec §14.3).

One SQLite file is the global source of truth across processes and agents. Every paid call:

1. ``reserve``: under SQLite's write lock (``BEGIN IMMEDIATE``), refuse if
   committed + outstanding reservations + this call's worst case > soft cap, or if the same
   holds for the call's experiment sub-budget. Unknown experiments are refused (fail closed).
2. ``commit``: reconcile from provider-reported usage. The committed charge is the larger of
   the provider-reported cost and tokens x list price, so a discount or a unit surprise in the
   provider's cost field can never make the ledger under-count.
3. ``mark_errored``: the call failed after it may have reached the provider. The reservation
   stays held (counts against the cap) until ``reconcile_errored`` records the real charge.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SOFT_CAP_USD = 2.75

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
    settled_at TEXT
);
"""


class BudgetRefused(RuntimeError):
    """The guard refused a reservation; nothing was sent."""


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
        self.path = Path(path)
        self.busy_timeout_s = busy_timeout_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=60)
        try:
            con.executescript(_SCHEMA)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("INSERT OR IGNORE INTO meta VALUES ('soft_cap_usd', ?)", (repr(soft_cap_usd),))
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

    def soft_cap(self) -> float:
        con = sqlite3.connect(self.path)
        try:
            return float(con.execute("SELECT value FROM meta WHERE key='soft_cap_usd'").fetchone()[0])
        finally:
            con.close()

    def set_budget(self, experiment: str, cap_usd: float) -> None:
        with self._tx() as con:
            con.execute(
                "INSERT INTO budgets VALUES (?, ?) ON CONFLICT(experiment) DO UPDATE SET cap_usd=excluded.cap_usd",
                (experiment, cap_usd),
            )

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
            cap = float(con.execute("SELECT value FROM meta WHERE key='soft_cap_usd'").fetchone()[0])
            if experiment:
                row = con.execute("SELECT cap_usd FROM budgets WHERE experiment=?", (experiment,)).fetchone()
                cap = float(row[0]) if row else 0.0
        return Totals(c, h, cap)

    def reserve(self, experiment: str, model: str, prompt_tokens_est: int, max_tokens: int, worst_case_usd: float) -> str:
        if worst_case_usd < 0 or prompt_tokens_est < 0 or max_tokens <= 0:
            raise ValueError("invalid reservation")
        with self._tx() as con:
            row = con.execute("SELECT cap_usd FROM budgets WHERE experiment=?", (experiment,)).fetchone()
            if row is None:
                raise BudgetRefused(f"experiment {experiment!r} has no sub-budget")
            cap = float(con.execute("SELECT value FROM meta WHERE key='soft_cap_usd'").fetchone()[0])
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
                "INSERT INTO calls (id, created_at, experiment, model, prompt_tokens_est, max_tokens, reserved_usd, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved')",
                (rid, _now(), experiment, model, prompt_tokens_est, max_tokens, worst_case_usd),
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
    ) -> float:
        """Settle a reservation from provider usage; returns the charged amount."""
        charged = max(computed_cost_usd, provider_cost_usd or 0.0)
        with self._tx() as con:
            cur = con.execute(
                "UPDATE calls SET status='committed', prompt_tokens=?, completion_tokens=?, computed_cost_usd=?, "
                "provider_cost_usd=?, charged_usd=?, settled_at=? WHERE id=? AND status IN ('reserved','errored')",
                (prompt_tokens, completion_tokens, computed_cost_usd, provider_cost_usd, charged, _now(), reservation_id),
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

    def open_reservations(self) -> list[tuple[str, str, str, float, str | None]]:
        with self._tx() as con:
            return con.execute(
                "SELECT id, experiment, status, reserved_usd, error FROM calls WHERE status IN ('reserved','errored') ORDER BY created_at"
            ).fetchall()
