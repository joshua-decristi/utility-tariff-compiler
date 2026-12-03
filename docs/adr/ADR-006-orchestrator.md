# ADR-006: Deterministic orchestrator, selection and two-family V4

Status: provisional, built with the repair loop (2026-12-01). Ratification: delegated to the owner's review.
Code: `src/tariff_compiler/orchestrator/` (`machine.py`, `select.py`, `trace.py`); dev runs `src/tariff_compiler/devrun/m4*.py`;
plan `prereg/m4-dev-plan.json`.

## Decision

The compile loop is one state machine, implemented once (`Orchestrator.run`) and driven by a `send(messages, k)`
callable per tier. The same code makes paid calls (`ClientSender`: guard, ledger, cache, run slice), replays a finished
run at $0 (`CacheSender`: cache only; a request the run never made is a counted `cache_miss`, never a call) and runs on
fake senders in tests. Every transition records a reason code; transitions, verifications, selections and outcomes are
JSONL spans that `orchestrator.trace.load_spans` loads into DuckDB.

| Item                              | Rule                                                                                                                                                                                                                                                                                                                               |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Clean                             | V0 passes, no V1 finding, runnable (P + canonicalization accept it), 0 V2 failures, and no V5 flag when V5 is on                                                                                                                                                                                                                   |
| Repair feedback                   | the pinned IR prompt's retry section with the previous reply and its failed checks: V0/V1 lines exactly as B2's retry (so a V0/V1-only repair replays B2's cached call), then `runnable (P): <reason>` when V1 is clean, `provenance (V2): <code> at <path> (value <v> <unit>; cited page <p>)`, and the V5 line. No document text |
| CompileFailed                     | no reply (`api_error`, `refused:<guard>`, `not_sent:<why>`), or a V0 failure with no repair left (`schema_retries_exhausted`)                                                                                                                                                                                                      |
| Replay cache miss                 | in a $0 cache replay, a request the replayed run never made (system compile or reference member) ends the instance `Abstain(replay_cache_miss)`, never `compile_failed`: the replay cannot say what the system would have done. The best guess is the latest reply, as for any abstain                                             |
| Best guess                        | the selected candidate at the highest tier reached, else that tier's latest compile **with a reply**; a tier is reached when a compile there returned a reply                                                                                                                                                                      |
| Fan-out                           | the reference set is B2 config, sample 0, per family, compiled once per instance (cache). At the cheap tier the system's candidate stands for its own family; at an escalated tier every family is a reference                                                                                                                     |
| Equivalence                       | `contract.score(a, b, symmetric_sizing=True).correct` (the scoring contract, bill-immaterial differences equivalent)                                                                                                                                                                                                               |
| Clusters                          | connected components of equivalence among runnable candidates (chaining is a known, pre-registered limitation)                                                                                                                                                                                                                     |
| Selection                         | largest cluster; ties: fewest V2 failures (cluster's best member), cheapest model (in + out list $ per 1M tokens), candidate order. Representative inside the winner by the same keys                                                                                                                                              |
| V4                                | `d = 0` if equivalent else `max(1, floor(ratio))`, ratio = max(panel, probe) tolerance ratio; worst (`inf`) if a side is not runnable. Reference-family item: max d over the other families' members. Other item: mean over leave-one-family-out groups                                                                            |
| Select → Accept (cheap tier)      | V4 of the selected candidate ≤ tau_v4                                                                                                                                                                                                                                                                                              |
| Tier precedence (escalated tiers) | the escalated output is selected; Accept iff its cluster holds ≥ 1 reference member                                                                                                                                                                                                                                                |
| Hard limits                       | calls per instance, list-price $ per instance (spent $ from reported usage, cached calls included, so a replay takes the run's path), wall-clock per instance, global guard (a `refused` attempt ends all calls for the instance). They gate Repair, FanOut and Escalate; the first compile is gated by the global guard           |
| Escalation                        | built and tested on fake senders only. The real sender refuses `openai/gpt-6.1-terra` (and every model but GLM and DeepSeek) as a `refused:ModelNotAllowed` attempt before anything is reserved or sent. The escalation context (`ESCALATION_NOTE`) is not part of a pinned prompt                                                 |

## Two families only (the owner's model roster)

V4 has one cross-family comparator and is reported as **two-family V4**. A second GLM sample is reported beside it as a
same-model proxy and never mixed in. With two outputs that disagree, selection is always a tie and the tie-break decides.
The dev full system has one tier (no escalation): where the design would escalate, it abstains (`v4_over_tau`).

The dev full system is a **labelled proxy** (prereg amendment 5, plan procedure `full_system`): no paid call is planned
for it. It replays the repair loop run's calls (V5 off) with V5 on, so a V5-driven repair that run never made ends
`Abstain(replay_cache_miss)`. Misses are shown per row in `docs/m4-dev-results.md`, left out of tau_v4's coverage and
never picked as a trace. At the cheap tier with two families the system candidate reaches Select only when clean
(0 V2 failures) and GLM is the cheaper model, so every two-way disagreement is a tie the system candidate wins: the
DeepSeek reference is never the full system's output on dev (to revisit when a third family is added).

## Consequences

- R_max, n (B2-n) and tau_v4 are chosen on dev by the rules written in `prereg/m4-dev-plan.json` before any paid loop call.
- The spike's V4 (`spike/score.py`, `contract.compare`) counts a bill-immaterial difference as disagreement; the loop's V4
  counts it as 0. Spike numbers are not recomputed.
- Static HTML traces (`utc m4-traces`) show transitions, calls, verification codes and the verdict: IDs, codes and
  numbers only.

## Derivation rule for the analysis-plan parameters (added 2026-12-01 ~20:05 EST)

The R_max, n and tau_v4 proposed for the analysis plan are derived on **every dev GT-R instance within the benchmark's
token cap** (150k tokens), using the procedures already in `prereg/m4-dev-plan.json`, unchanged. The values derived
from the 74 baselines-plan instances (documents up to 20k tokens) are reported beside them and are not the proposal.

Order of events: this rule was committed after the repair loop run completed (marker commit b51df4d, 2026-12-02 00:55 UTC)
and before `utc m4-derive-n` ran. No R_max, n or tau_v4 value derived from the loop run had been seen when it was
written. The loop run's summary, which shows decision and repair counts, had been printed.
