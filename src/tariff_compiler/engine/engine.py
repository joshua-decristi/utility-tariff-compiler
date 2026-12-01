"""Parent side of the PySAM subprocess (spec §7.3, §15): wall-clock timeout + RSS watchdog
(RLIMIT_AS is unreliable on macOS), restart on violation, and a bill cache keyed by
(canonical program hash, job key) so probes are computed once per program.

Each cached row also records the measured worker seconds of the simulation that produced it, so
a run replayed entirely from cache still knows what the cold computation cost (compute gate).
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import select
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tariff_compiler.engine.canon import program_hash, to_pysam_rates


# Part of every bill-cache key: bump when the worker, the PySAM version or to_pysam_rates changes.
# "/timed" was added with the per-row `seconds` column so that every live row carries its timing.
ENGINE_VERSION = "pysam-7.1.1/rates-1/timed"


class EngineError(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Job:
    profile: str  # path to an 8760 .npy
    month_scale: tuple[float, ...] | None = None
    add: tuple[tuple[int, float], ...] | None = None

    def key(self) -> str:
        blob = json.dumps([self.profile, self.month_scale, self.add], separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def payload(self) -> dict[str, Any]:
        return {"profile": self.profile, "month_scale": list(self.month_scale) if self.month_scale else None,
                "add": [list(a) for a in self.add] if self.add else None}


def _rss_mb(pid: int) -> float:
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out) / 1024 if out else 0.0
    except (subprocess.SubprocessError, ValueError):
        return 0.0


class _Worker:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-m", "tariff_compiler.engine.pysam_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.n = 0

    def request(self, rates: dict[str, Any], jobs: list[dict[str, Any]], timeout_s: float, rss_limit_mb: float) -> list[list[float]]:
        self.n += 1
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"id": self.n, "rates": rates, "jobs": jobs}) + "\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineError("timeout", f">{timeout_s}s")
            ready, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 0.5))
            if ready:
                line = self.proc.stdout.readline()
                if not line:
                    raise EngineError("worker_died", str(self.proc.poll()))
                resp = json.loads(line)
                if "error" in resp:
                    raise EngineError("pysam_error", resp["error"])
                return resp["bills"]
            if _rss_mb(self.proc.pid) > rss_limit_mb:
                raise EngineError("rss_limit", f">{rss_limit_mb}MB")

    def kill(self) -> None:
        self.proc.kill()
        self.proc.wait()


@dataclass
class BillEngine:
    cache_path: Path | None = None
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    timeout_s: float = 60.0
    rss_limit_mb: float = 1500.0
    # jobs: distinct jobs per call (a repeat within one call is simulated once). sim_seconds: worker
    # wall time of the simulations run now.
    stats: dict[str, float] = field(default_factory=lambda: {
        "jobs": 0, "simulations": 0, "sim_seconds": 0.0, "cache_hits": 0, "cache_hits_timed": 0})

    def __post_init__(self) -> None:
        self._pool: queue.Queue[_Worker] = queue.Queue()
        self._spawned = 0
        self._lock = threading.Lock()
        self._timed: dict[tuple[str, str], float] = {}  # (program, job) -> seconds of its one cold simulation
        if self.cache_path:
            Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(self.cache_path)
            con.execute("CREATE TABLE IF NOT EXISTS bills (program TEXT, job TEXT, bills TEXT, seconds REAL, PRIMARY KEY (program, job))")
            if "seconds" not in {r[1] for r in con.execute("PRAGMA table_info(bills)")}:
                con.execute("ALTER TABLE bills ADD COLUMN seconds REAL")  # pre-timing cache file
            con.commit()
            con.close()

    def _acquire(self) -> _Worker:
        with self._lock:
            if self._pool.empty() and self._spawned < self.workers:
                self._spawned += 1
                return _Worker()
        return self._pool.get()

    def close(self) -> None:
        while not self._pool.empty():
            self._pool.get().kill()

    def __enter__(self) -> BillEngine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def seconds_per_simulation(self) -> tuple[float | None, int]:
        """Mean cold cost over every distinct (program, job) this engine simulated or read back with a
        recorded timing, and how many that is. Each row counts once however often it is reused, so a
        cold run and its full cache replay give the same figure."""
        with self._lock:
            n = len(self._timed)
            return (sum(self._timed.values()) / n if n else None), n

    def _cached(self, prog: str, keys: Sequence[str]) -> dict[str, tuple[list[float], float | None]]:
        if not self.cache_path:
            return {}
        con = sqlite3.connect(self.cache_path, timeout=60)
        try:
            out = {}
            for i in range(0, len(keys), 500):
                chunk = list(keys[i : i + 500])
                q = f"SELECT job, bills, seconds FROM bills WHERE program=? AND job IN ({','.join('?' * len(chunk))})"
                out.update({j: (json.loads(b), sec) for j, b, sec in con.execute(q, [prog, *chunk])})
            return out
        finally:
            con.close()

    def _store(self, prog: str, rows: list[tuple[str, list[float]]], seconds_each: float) -> None:
        if not self.cache_path or not rows:
            return
        con = sqlite3.connect(self.cache_path, timeout=60)
        try:
            with con:
                con.executemany("INSERT OR IGNORE INTO bills (program, job, bills, seconds) VALUES (?, ?, ?, ?)",
                                [(prog, j, json.dumps(b), seconds_each) for j, b in rows])
        finally:
            con.close()

    def bills(self, canon: dict[str, Any], jobs: Sequence[Job]) -> np.ndarray:
        """Monthly bills, shape (len(jobs), 12)."""
        prog = f"{ENGINE_VERSION}:{program_hash(canon)}"
        keys = [j.key() for j in jobs]
        cached = self._cached(prog, keys)
        uniq_keys = set(keys)  # repeats within one call are simulated once, so stats count them once
        timed_hits = {k: cached[k][1] for k in uniq_keys if k in cached and cached[k][1] is not None}
        with self._lock:
            self.stats["jobs"] += len(uniq_keys)
            self.stats["cache_hits"] += sum(1 for k in uniq_keys if k in cached)
            self.stats["cache_hits_timed"] += len(timed_hits)
            self._timed.update({(prog, k): s for k, s in timed_hits.items()})
        have = {k: b for k, (b, _) in cached.items()}
        todo = [(k, j) for k, j in zip(keys, jobs, strict=True) if k not in have]
        if todo:
            uniq = list(dict(todo).items())
            w = self._acquire()
            t0 = time.monotonic()
            try:
                got = w.request(to_pysam_rates(canon), [j.payload() for _, j in uniq], self.timeout_s, self.rss_limit_mb)
            except EngineError as e:
                if e.reason == "pysam_error":
                    self._pool.put(w)
                else:
                    w.kill()
                    with self._lock:
                        self._spawned -= 1
                raise
            elapsed = time.monotonic() - t0
            self._pool.put(w)
            each = elapsed / len(uniq)  # one worker request: its wall time shared evenly by its jobs
            with self._lock:
                self.stats["simulations"] += len(uniq)
                self.stats["sim_seconds"] += elapsed
                self._timed.update({(prog, k): each for k, _ in uniq})
            rows = [(k, b) for (k, _), b in zip(uniq, got, strict=True)]
            have.update(dict(rows))
            self._store(prog, rows, each)
        return np.asarray([have[k] for k in keys], dtype=float)
