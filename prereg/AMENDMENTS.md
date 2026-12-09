# Amendments to prereg-v0

Rule (hillclimb v6 R3): after the `prereg-v0` tag, code may change only to match the spec or the pinned text, with a
synthetic fixture that fails before and passes after. Each change gets one entry here with the admitted counts
(GT-R instances / docs / utilities, dev and test) before and after, and the updated entries of `prereg/hashes.json`.
Changing a pinned parameter is the owner's. Yield, spike results and audit results are never a reason for a change.


## Amendment 1 (2026-12-01, M2): GLM reasoning setting in the P0.5 plan

- **What.** `prereg/p05-plan.json` pinned one setting for every call: `"reasoning": {"enabled": false}`,
  `"max_tokens": 4096`. It now pins settings per model (`"models"`): `z-ai/glm-5.3-flash` →
  `{"reasoning": {"effort": "low"}, "max_tokens": 16384}`; `deepseek/deepseek-v4.1-flash` →
  `{"reasoning": {"enabled": false}, "max_tokens": 4096}` (unchanged). Each probe entry carries its model's spike
  reasoning setting and a `max_tokens`: GLM 1024, DeepSeek 256 (the DeepSeek probe already run). `utc probe` reads
  these from the plan. Code: `bench/plan.py` (`MODEL_SETTINGS`, `PROBES`, `worst_case_usd`), `llm/probe.py`
  (reasoning and `max_tokens` are arguments), `cli.py` (`cmd_probe`).
- **Why (a fix to match the spec, not a tuning).** GLM 5.3 Flash lists reasoning as mandatory (public
  `/api/v1/models`, read 2026-12-01: `"mandatory": true, "supported_efforts": ["max", "high", "low"]`) and the M1.5
  probe with `{"enabled": false}` got HTTP 400 (DECISIONS.md D6). Spec §14.3 allows "reasoning is disabled or
  capped" and requires that `max_tokens` "covers reasoning". "low" is the lowest listed effort. 16384 = the spec's
  4096 output tokens (§14.4) plus 12288 (3× the output) for reasoning; the guard reserves the full 16384 at the
  output price for every GLM call, so the cap is also the cost bound. Without this the spike has no GLM arm.
- **Status: owner queue D7** (a pinned parameter, applied by default under hillclimb §5 "do not stop to ask").
  If the owner rejects it, the GLM spike results are discarded and the spike reruns DeepSeek-only.
- **Worst case.** $0.100457 → **$0.180637** (GLM $0.045783 → $0.125963; DeepSeek $0.054674 unchanged), within
  the $1.00 spike sub-budget and the $4.75 soft cap.
- **Hashes.** `prereg/p05-plan.json` `69abad87…5395ebd` → `d17da827…379065a9`;
  `src/tariff_compiler/bench/plan.py` `f98cacc4…d48df419d` → `bb8a9ec0…2639ced9`.
- **Admitted counts: unchanged** (no filter, split or scoring code changed). GT-R dev 113 instances / 49 docs /
  20 utilities, test 137 / 74 / 33; GT-R-unknown dev 16 / 2 / 1, test 10 / 6 / 3. The 20 plan instances are
  byte-identical (`plan-spike --amend` refuses to change them).
- **Check.** `tests/test_spike_run.py::test_prereg_v0_plan_fails_validation_and_the_amended_plan_passes_with_the_same_instances`:
  the prereg-v0 plan (`tests/fixtures/p05-plan-prereg-v0.json`, sha256 checked against the tag) fails
  `validate_plan` with `reasoning_disabled_on_mandatory:z-ai/glm-5.3-flash`; the amended plan passes. The runner
  refuses any plan that fails `validate_plan`.

## Amendment 2 (2026-12-01, M2): the P0.5 prompt pointer (DECISIONS.md Q12, option b)

- **What.** The plan's `prompt.path` / `prompt.sha256` were `null` at the tag ("added before the run"). They are now
  `prereg/p05-prompt.md` / `b28d7f2e…0a09709`, and the prompt file is added to the pinned artifacts in
  `prereg/hashes.json` (`prereg.ARTIFACTS`). `overhead_tokens_est` stays 3000: the prompt's instructions,
  descriptor and 100 page markers measure 2076 estimator tokens (closed-book prompt: 1493).
- **Why.** Hillclimb §2.2: the prompt is planned in a committed file before the run. Q12 offered (a) a separate
  file or (b) this entry; (b) keeps one plan, and the runner checks the file against the recorded hash.
- **Admitted counts: unchanged** (as in amendment 1). Plan hash: included in amendment 1's `d17da827…` (both
  changes were written by one `utc plan-spike --amend`).

## Amendment 3 (2026-12-01, M3 fix run 2, code review M3-round1 F1): V2 `sum` summands are the spans

- **What.** `verify/v2.py` `op: "sum"`. Before (owner-ratification I4 as pinned in M3): every number inside up to 5
  cited quotes was pooled and any 1-3 of them could be the summands (`itertools.combinations`, no bound: one
  constant with 5 quotes of ~80 numbers took 10.5 s, and a dense rate table let a chance value pass). Now, as spec
  §10.1 says ("sum of ≤3 same-page same-unit spans"): the spans are the summands. At most 3 spans
  (`sum_too_many_spans`), all on one page (`sum_pages_differ`, unchanged), every span located (else its code:
  a span that does not locate no longer drops out of the sum); one number from each span, distinct numbers, same
  cents mark, exact sum (as printed or in dollars, unchanged); a span holding more than 8 numbers cannot be a
  summand (`value_not_in_quote`). The search is at most 8^3 products. `identity` and `unit_conversion` are unchanged.
- **Why (a fix to match the spec, not a tuning).** The pinned I4 text ("`sum` = 1-3 occurrences") departed from
  §10.1's "spans" and left the search unbounded. No spike, yield or audit result was looked at or used; the M3 dev
  run has not happened, so no scored result depends on the old rule. The 8-number cap is new (spec gives none):
  **owner queue Q28**.
- **Fixtures** (`tests/test_verify.py`, synthetic page `SUM_PAGES`; code before -> after):
  `test_v2_sum_summands_are_the_spans` four cited spans 1+2+4 (+8) `ok` -> `sum_too_many_spans`; a 9-number span
  plus a rider `ok` -> `value_not_in_quote`; two numbers in one span `ok` -> `value_not_in_quote`; three spans of
  which two sum to the value `ok` -> `value_not_in_quote`; a third span not on the page `ok` -> `quote_not_on_page`;
  `test_v2_sum_on_dense_quotes_is_bounded` three 40-number spans `keyword_class_missing` (a 3-subset found) ->
  `value_not_in_quote`. The single-span sum cases of M3 (4.10¢ + 2.15¢ and 1 + 2 + 4 cents in one quote) are
  re-written as one span per number (`ok`, unchanged result); boundary cases: an 8-number span is a summand (`ok`),
  one printed number cited twice is not (`value_not_in_quote`). Mutants of each bound (3 -> 4/5 spans, 8 -> 7/9
  numbers, `>` -> `>=`, each guard removed): 9/9 killed.
- **Admitted counts: unchanged** (V2 is not part of the GT-R filter, split or scoring of labels): GT-R dev 113 /
  49 / 20, test 137 / 74 / 33; GT-R-unknown dev 16 / 2 / 1, test 10 / 6 / 3. Dev-run plan unchanged
  (`prereg/m3-dev-plan.json` `1df49a1a…a2c434`). `verify/v2.py` is not in `prereg/hashes.json`:
  `8d0a3480…eb8b05` -> `04ecae23…1415b6`.
- **Prompt.** `prereg/m3-ir-prompt.md` is unchanged ("give spans whose quotes contain those numbers"); whether it
  should say "one span per number" (an output-format fix that re-writes the plan's prompt sha256 and worst case) is
  **owner queue Q28**.

## Amendment 4 (2026-12-01, M3 fix run 2, code review M3-round1 F2): caps and sha pin on the EIA-861 input

- **What.** `data/eia861.py`, `devrun/wiring.py`, `cli.py`. The zip (network-sourced) is now refused before it is
  written (`download`) or parsed (`build_table`) when its sha256 differs from the plan's
  `v5_source.eia861_zip_sha256` (`zip_sha256_differs_from_plan`; `utc eia861 --download` keeps the zip on disk).
  Before decompressing, the central directory is checked: zip ≤ 100 MB, member ≤ 50 MB declared and ratio ≤ 200,
  the workbook's parts ≤ 200 MB declared in all and ratio ≤ 200 each (`member_over_size_cap`,
  `member_ratio_over_cap`, `xlsx_over_size_cap`, `xlsx_ratio_over_cap`; a member holding more than it declares fails
  its CRC: `zip_corrupt`). Decompression and the openpyxl parse run in a child interpreter (wall clock 300 s,
  stdout ≤ 16 MB via RLIMIT_FSIZE, RLIMIT_AS 2 GB where the OS enforces it; `parse_timeout`,
  `parse_output_over_cap`, `parse_failed`). `utc eia861` exits 2 with the code.
- **Why.** Hillclimb R6 ("parse in a subprocess with caps") applied to the only other untrusted input V5 reads.
- **Result: unchanged.** The 2025 zip (`f59f6c73…a396`: member 0.48 MB, ratio 1.02; parts 2.9 MB, ratio ≤ 10.3)
  rebuilds `data/work/eia861_prices.json` byte-identical (sha256 `3cd8ffe9…40f65d` before and after): 2,566
  utility-sector prices, 261 of 3,366 rows imputed. Admitted counts unchanged (as in amendment 3).
- **Fixtures** (`tests/test_verify.py`): a member declaring 60 MB, a 4 MB zero member (ratio ~1000), a workbook part
  with ratio ~1000, parts declaring 250 MB, a member holding more than declared, a 1 ms child timeout, a layout error
  raised in the child, a zip with other bytes than the pin (build and download, plan read by `wiring.eia861_table`).
  The three tests fail on the previous code (it has no refusal); 13/13 mutants killed (each check removed, the child bypassed, the caps moved).
  **Correction (2026-12-01, test review M3-round2 F1, R9):** the "13/13" above was wrong. Six mutants survived the
  full suite (417 passed): `zip_over_size_cap`, `member_missing`, `parse_output_over_cap` and `parse_failed` each
  removed, the child's RLIMIT_FSIZE dropped, `MAX_RATIO` doubled. No code changed; one test was added
  (`test_eia861_refusal_codes_for_size_name_crash_and_output_and_the_ratio_boundary`, synthetic zips): zip cap one
  byte under the zip, member under another name, a non-xlsx zip as member (child crash), a 10-byte output cap, the
  child run alone with a 10-byte cap (stdout 11 bytes, non-zero exit), member ratio 200:1 accepted / 200,001:1000
  refused. Each of the six mutants, and the ratio `>` -> `>=`, now fails that test alone (418 = 1 failed, 417 passed).
  Not pinned by any row: the exact boundary of `MAX_ZIP_BYTES`, `MAX_MEMBER_BYTES`, `MAX_XLSX_BYTES` and
  `OUTPUT_CAP` (only "well over" is tested), `RLIMIT_AS` (not enforced on macOS), `PARSE_TIMEOUT_S` (the 1 ms row
  passes `timeout_s`). Admitted counts unchanged (no code change).
  `data/eia861.py` is not in `prereg/hashes.json`: `ec16d206…5f38` -> `2e52433a…ec91`.

## Amendment 5 (2026-12-01, M4 fix run 3, code review M4-round1 MF1): the dev full system is a labelled proxy; replay cache misses get their own reason code

- **What.** Before any M4 paid call (no `runs/m4-dev/` exists). `orchestrator/machine.py`: in a $0 cache replay, a
  request the replayed run never made (`CacheSender` `not_sent:cache_miss`) now ends `CompileFailed ->
  Abstain(replay_cache_miss)` (was `compile_failed`), and a reference member missing from the cache ends
  `FanOut -> Abstain(replay_cache_miss)` (was Select on a partial reference set). `devrun/m4score.py`: tau_v4's
  coverage is over the replays that did not end `replay_cache_miss` (misses left out of numerator and denominator,
  reported as `replay_cache_miss` and `instances_in_coverage`); loop and full-system rows carry a
  `replay_cache_miss` flag, the summary counts it per row, the results table has a "Replay misses" column and labels
  the row "Full system, dev proxy (two families, no escalation, V5 repairs not run)". `devrun/m4wiring.py`:
  `pick_traces` never picks a replay that ended `replay_cache_miss`. `devrun/m4plan.py`: procedure `tau_v4` amended,
  procedure `full_system` added, and `validate_plan` now also rebuilds `procedures` (a plan file with other
  procedure text is refused, `procedures_mismatch`).
- **Why (a wrong result, not a tuning).** The H1 loop runs with V5 off; the full system replays it with V5 on. Where
  V5 flags a candidate, the repair request carries a V5 line the loop never sent, so the replay cannot know the
  system's answer. It was labelled `compile_failed` (the same as a real compile failure), silently dropped from the
  population tau_v4 is chosen on, and could be picked as the §16 "correct abstain" trace. Option (b) of the review:
  the dev full system is a proxy at $0; no paid call is added (the V5-driven repairs are not planned).
- **Fixtures (fail before, pass after; 6 tests fail on the previous code).** `tests/test_orchestrator.py`
  `test_a_replay_cache_miss_abstains_with_its_own_reason_code_not_compile_failed` (a repair miss with a mid tier
  present: abstain, best guess the earlier reply, mid not sent; a DeepSeek reference miss: `FanOut -> Abstain`);
  `tests/test_m4dev.py`: the V5 world (EIA $10/kWh) now expects `... not_sent:cache_miss, replay_cache_miss`, the
  row flag, the per-row count 1, decisions `{"abstain:replay_cache_miss": 1}`, tau over 0 instances with 2 misses
  (tau 0), the table's last cell `1`, and a loop replay against an empty cache labelled `replay_cache_miss`;
  `pick_traces` with a miss item first in label order picks the same traces as without it; `tau_coverage` with a
  miss outcome keeps the 4-instance values; the plan with `procedures.full_system` removed is `procedures_mismatch`.
  Mutants (one at a time, exact inverse, sha256 verified): 12/12 killed.
- **Plan.** `prereg/m4-dev-plan.json` `b9c45059…3cf0559b` -> `19c99c09…0ff3a453`; only
  `procedures.tau_v4` (text) and `procedures.full_system` (new) differ. Worst cases unchanged: loop $0.738111,
  B2-3 $0.648887, combined $1.386998 <= $1.50.
- **Admitted counts: unchanged** (no filter, split, label or scoring-of-labels code changed): GT-R dev 113 / 49 / 20,
  test 137 / 74 / 33; GT-R-unknown dev 16 / 2 / 1, test 10 / 6 / 3. None of the changed files is in
  `prereg/hashes.json`.

## Amendment 6 (2026-12-01, M4 fix run 3): re-pin of the runbook after the owner's v7

- **What.** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `8e6b1cd8…2a94ddd73` ->
  `3c1fcc1f…c56643f216`. No other entry changed.
- **Why.** `tests/test_prereg.py::test_pinned_spec_and_runbook_hash` failed at the start of this fix run (453 passed,
  1 failed) because the git-ignored runbook changed after commit 676b1d3: its status line now reads "v7
  (2026-12-01)", written for the owner to paste ("the hard stop is removed ...; §11 is new ... Nothing in §1–§7
  changes a rule you are already following"). The implementer did not edit the runbook; this entry records the new
  bytes so the pin again detects any later change. **For the orchestrator to confirm** that v7 is the owner's text.
- **Admitted counts: unchanged** (no code changed).


## Amendment 7 (2026-12-01, M4 fix run 4): re-pin of the runbook after the owner's v7.1

- **What.** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `3c1fcc1f…c56643f216` ->
  `76c765a3…560017e8fa7871`. No other entry changed.
- **Why.** `tests/test_prereg.py::test_pinned_spec_and_runbook_hash` failed in this fix run (454 passed, 1 failed)
  because the git-ignored runbook changed after commit e607b25 (file mtime 2026-12-01 19:42). Its status line now
  reads "v7.1 (2026-12-01)", and its "What changed in v7.1" line says only §11 was revised (milestones reordered and
  renumbered; "Section numbers are unchanged" for §1–§10 per v7). Its "On reading this" line asks for a re-pin with an
  amendment entry as amendment 6 did. The implementer did not edit the runbook; this entry records the new bytes so
  the pin again detects any later change. **For the orchestrator to confirm** that v7.1 is the owner's text. The
  STATE.md update and the two §11.3 steps that v7.1 asks for are the orchestrator's and were not done here.
- **Admitted counts: unchanged** (no code changed).


## Amendment 8 (2026-12-01 ~20:05 EST, orchestrator): runbook re-pin; dev holdout drawn; derivation rule

- **What.** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `76c765a3…` -> `05b5d66b…`. The runbook
  changed again after amendment 7's pin (mtime 19:54 EST, v7.1 status line). The orchestrator confirms v6 → v7 → v7.1
  as the owner's edits: the owner maintains this git-ignored file and directed the session to follow it. The owner
  has not pasted the v7.1 start line in chat; recorded in DECISIONS.md D9.
- **Added.** `prereg/dev-holdout.json` (§11.3 step 1): 6 holdout utilities, 15 M3-plan instances; tune = the other 9
  plan utilities (59 instances) and every other dev utility. Drawn by the pinned rule; never redrawn. PNM (15473),
  already seen by agents through the fixture and exposures, is in holdout; that is listed in the file.
- **Added.** ADR-006 derivation rule for the analysis-plan R_max, n and tau_v4 (§11.3 step 2), committed before
  `utc m4-derive-n` ran.
- **Admitted counts: unchanged** (no code changed).


## Amendment 9 (2026-12-01, M5 implementer): runbook re-pin; M5 additions pinned before any E5 paid call

- **What.** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `05b5d66b…` -> `ac182bd6…6eb8df8`. No
  other entry changed. The git-ignored runbook changed after amendment 8's pin (file mtime 2026-12-01 20:11 EST); its
  status line now reads "v8 (2026-12-01)": §12 adds a contraction step after M5 and before §8, E10 is dropped, and
  "nothing else changed". M5's scope is unaffected. `tests/test_prereg.py::test_pinned_spec_and_runbook_hash` failed
  in the M5 suite run (488 passed, 1 failed). The implementer did not edit the runbook. **For the orchestrator to
  confirm** that v8 is the owner's text.
- **Added, not changed (no pinned source, artifact, parameter or benchmark definition touched;
  `engine/mutate.py` and `bench/lexicon.py` are unchanged):**
  - the dev-holdout lock in code (`src/tariff_compiler/holdout.py`): on while `prereg/dev-holdout.json` exists and
    no valid end marker `prereg/dev-holdout-unlocked.json` (written only at E3's end, naming the holdout file's
    sha256 and the E3 end commit) exists; `utc inspect` refuses holdout items (`holdout_locked`, logged); per-item
    reporters list tune items only and count holdout ones;
  - the IR mutation library (`src/tariff_compiler/ir/mutate.py`, spec §10.3) beside the pinned P0.4 URDB-JSON
    operators;
  - the GT-P builder (`src/tariff_compiler/gtp/`, spec §12) with its pinned seed `gtp-v1` and the E5 set rule
    (M3 plan documents, `value_price` + format ops 1-4 in rotation by sha256(label), at most 150 items), fixed here
    before any E5 paid call;
  - B3 runner code (`src/tariff_compiler/devrun/b3.py`), refused by the guard; no B3 plan is committed or run.
- **Admitted counts: unchanged** (GT-R, split, labels and scoring code untouched).

## Amendment 10 (2026-12-01, M5 fix run 2, test review M5-round1 F1/F2): runbook re-pin; GT-P validators re-read the new form

- **What (runbook).** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `ac182bd6…6eb8df8` ->
  `80dd1409…57531ac`. No other entry changed. The git-ignored runbook changed after amendment 9's pin (file mtime
  2026-12-01 20:53 EST); its status line now reads "v9 (2026-12-01)": §12 (the contraction) is rewritten as two
  graded loops, "nothing outside §12 changed except the references to it in §9". M5's scope is unaffected.
  `tests/test_prereg.py::test_pinned_spec_and_runbook_hash` failed in this run (492 passed, 1 failed). The
  implementer did not edit the runbook. **For the orchestrator to confirm** that v9 is the owner's text.
- **What (GT-P validators, `src/tariff_compiler/gtp/ops.py`, pinned for E5 by amendment 9).** No op, seed, set rule
  or reason code changed; the validators now check what their docstrings and spec §12 say they check:
  - op 1 (`validate_cents_dollars`) and op 2 (`validate_per_day_month`) are callable functions that re-read the new
    pages **at each re-printed span** (new `apply_edits_spans` gives the spans): `value_preserved` reads the number
    printed there (op 1: cents x 0.01 or the dollar amount equals the value; op 2: the amount converts back at the
    printed precision). Before, op 1's `value_preserved` was a tautology (the numbers it checked had been selected
    by value), and op 2 selected its numbers by value too. `new_present`: one number per span in the new form (op 1:
    the new denomination; op 2: followed by the new period word).
  - op 4 (`validate_held_out`) `new_present`: each break sits strictly inside its occurrence and the number's two
    halves are printed on either side of it. Before, it was `len(inserts) == len(occs)`, always True when called.
  - Fixtures (invented, `tests/test_gtp.py`): one hand-made bad output per check for ops 1-4 (old form left, one
    re-print short, a cent off, a period word or cents mark not changed, a re-print V2 reads with another code, a
    break outside or at the edge of the number). Before: the op 1/op 2 validators did not exist as functions and the
    op 4 break rows returned `new_present` True; after: each row fails exactly the listed checks.
- **Admitted counts: unchanged.** E5 dry run (`utc gtp-e5-dry-run`, $0) before and after: 148 items, 129 ok, 19
  skipped (tune 118 / 106 ok, holdout 30 / 23 ok); `runs/gtp-e5/dry-run.json` and the git-ignored item manifest are
  byte-identical (compared with `cmp`, not opened). GT-R, split, labels and scoring code untouched.

## Amendment 11 (2026-12-01, M5 fix run 3, code review M5-round1-code F1/F2): op 4 adjacency gate; sensitivity examples filtered to tune

- **What (GT-P op 4, `src/tariff_compiler/gtp/ops.py`, pinned for E5 by amendment 9).** `format_held_out` now
  applies only where **every** printed occurrence of the candidate value is a recognized adjacent pattern: a "$"
  before the number (`_DOLLAR_BEFORE`) or a unit after it (`_UNIT_AFTER`, the pattern op 3 already uses: "per
  month", "/kWh", "¢ per kWh"). Otherwise the candidate is skipped and counted as `occurrence_not_recognized`, as
  ops 1-3 do. Integer values go through the same gate ("first 100 kWh" is not a recognized occurrence). Before, op 4
  inserted a line break into every number that read as the value, with no adjacency check, so "Zone 1.25" and
  "Section 1.25(b)" were split too (and an integer charge could split "per 100 kWh"), against spec §12 ("only to
  recognized adjacent patterns, skipped cases are counted"). A spec-conformance fix (R3), not a tuning: no seed,
  set rule, other op, validator or reason code changed. `GTP_VERSION`/`SEED` unchanged (the E5 output is
  byte-identical, below).
- **Fixture (invented, `tests/test_gtp.py::test_op4_applies_only_where_every_occurrence_is_a_recognized_adjacent_pattern`).**
  "Customer Charge $1.25 per month / Zone 1.25 ... Section 1.25(b)" and "$100.00 per month / first 100 kWh" are
  skipped (`occurrence_not_recognized`, pages untouched); "1.25 per month", "$1.25" and "9.12¢ per kWh" are split.
  Before: the first row returned `ok` with 3 occurrences split (test failed); after: passes.
- **Admitted counts: unchanged.** E5 dry run (`utc gtp-e5-dry-run`, $0) before and after: 148 items, 129 ok, 19
  skipped (tune 118 / 106 ok, holdout 30 / 23 ok); op 4: 18 ok, 0 skipped, 0 candidate skips, before and after.
  `runs/gtp-e5/dry-run.json` byte-identical (`cmp`). A totals-only count over the same run: op 4's gate examined 23
  occurrences across the 18 items, 23 recognized, 0 not (each item's first seeded candidate already sat in a
  recognized pattern). GT-R, split, labels and scoring code untouched.
- **What (reporter, `src/tariff_compiler/pipeline.py`, not pinned).** `pipeline.sensitivity` passes
  `missed_material_examples` and `identity_failures` through `holdout.load().tune_only` after `redact_non_dev`, and
  writes `missed_material_examples_holdout_withheld` / `identity_failures_holdout_withheld` (counts). Holdout or
  unknown-utility examples are withheld while the lock is on (hillclimb v7.1 §11.3). `engine/sensitivity.py`
  (pinned) is unchanged; the P0.4 gate inputs (rates, counts) are unchanged. Committed files: a totals-only count
  finds 0 holdout examples in `bench-v0/sensitivity.json` (0 examples) and in `runs/p06/sensitivity-dev.json`
  (3 examples, 0 holdout); neither file was rewritten.

## Amendment 12 (2026-12-01, C0 implementer): runbook v10 re-pin; C0 safety net added (no rule, parameter or benchmark change)

- **What (runbook).** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `80dd1409…57531ac` ->
  `f974253c…2ce9b3cfa5`. No other entry changed. The git-ignored runbook changed after amendment 10's pin (file mtime
  2026-12-01 21:35 EST); its status line reads "v10 (2026-12-01)": §13 (documentation pass) is new and §12 (the
  contraction) is revised after a second review (findings ledger, plateau rule, rename map in `contraction/`, the
  loops' scripts in C0, `tools/replay_check.py`). `tests/test_prereg.py::test_pinned_spec_and_runbook_hash` failed at
  the start of C0 (258 passed, 1 failed with `-x`). The implementer did not edit the runbook. **For the orchestrator to
  confirm** that v10 is the owner's text (the C0 brief names v10).
- **Added, not changed (no pinned source, artifact, parameter, seed or benchmark definition touched; the 15 sealed
  files are byte-identical):**
  - `runs/gtp-e5/dry-run.json` gains one field, `items_sha256` (sha256 of the git-ignored item manifest, which names
    every built document and GT blob by content hash), so the replay check covers the GT-P items' content and not only
    their count (§12.1 B). Every other field is unchanged (`git diff`: one line added); the E5 counts are unchanged
    (148 items, 129 ok, 19 skipped). Code: `src/tariff_compiler/gtp/e5.py` (`dry_run` writes the hash; build rule, ops,
    seed and validators untouched).
  - `utc replay-keys` (`src/tariff_compiler/replay_keys.py`, `cli.py`): re-derives every saved call's cache key from its
    plan and document at $0 (dev only; counts only). At C0: 715 saved keys, 715 equal, 0 differ, 0 not re-derived;
    605 cache rows, 0 whose stored request re-hashes differently.
  - checks, tools and baselines only: `tools/` (replay check, mutation harness, check_test_diff, annotations_only,
    scorecard, gate), `tests/test_c0_*.py` + `tests/c0_world.py` + `tests/golden/`, `docs/*-baseline.json`,
    `docs/contraction.md`, `contraction/rename_map.json`, `[tool.mypy]`/`[tool.ruff]`/`[tool.mutmut]` in
    `pyproject.toml`, `.github/workflows/ci.yml`, dev dependencies mypy, ruff, mutmut, pytest-cov.
  - one test isolation fix (not a weakening): `tests/test_llm_guard.py::test_load_key_reads_env_file_without_exporting_it_and_fails_closed`
    now starts from a fresh redaction list; the mutation harness runs each test twice in one process, where the test's
    own registration made its first assertion fail. All assertions unchanged.
- **Admitted counts: unchanged** (GT-R, split, labels and scoring code untouched).

## Amendment 13 (2026-12-01, C0 fix run, Haiku manual verification): two committed M4 results refreshed (Q50); C0 checks added

- **Committed results refreshed, not changed in substance (Q50).** `runs/m4-dev/derivation.json` and
  `runs/m4-dev/score.json` (committed at `m4-dev-scored`) predate the counter `replay_differs_from_run_holdout_withheld`
  that amendment 10 (M5 fix run 2, F5) added to `m4score.derive` / `m4wiring.m4_score`, so `tools/replay_check.py`
  reported 2 mismatches ("only replay"). Both files were regenerated by the $0 cache replay of `utc m4-derive-n` and
  `utc m4-dev-score` in the replay check's scratch root (no paid call, no network) and copied in: each gains exactly that
  one line, value `0`; every other byte is identical (`git diff --numstat`: `1 0` per file), and `docs/m4-dev-results.md`
  is unchanged. Replay check before: 2 mismatches, 0 cache-key mismatches; after: 0 and 0.
- **Added, not changed** (no pinned source, parameter, seed or benchmark definition touched; the 15 sealed files are
  byte-identical): `tests/test_c0_survivors_*.py` (checks for behaviour the mutation baseline found unchecked, at
  public interfaces, invented inputs only); `tools/mutation.py` re-runs a mutant whose mutmut worker failed outside the
  tests (exit 35, a harness error, not a verdict) before recording it; `tools/mutation_equivalent.json` (C0's list of
  survivors no test should kill, each with its class and reason).
- **Admitted counts: unchanged** (GT-R, split, labels and scoring code untouched).


## Amendment 14 (2026-12-02 06:20 EST, orchestrator): runbook re-pin for v11

- **What.** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `f974253c…` -> `b64dec3f…`. Hillclimb v11
  (06:16 EST) changes how the graded loops end (§12.2, §12.4–§12.6, §12.8, §13.4). It is the owner's edit.
- **Timing.** The C1 loop workflow was stopped at a cycle boundary: cycle 9's gate had passed at e937485, and cycle 10's
  grading had finished. Cycle 10's refactor had just started and was stopped before it touched any file. No gate had
  failed on the pin.
- **Admitted counts: unchanged** (no code changed).

## Amendment 15 (2026-12-02, C1 cycle 18 follow-up implementer): runbook re-pin for v12

- **What.** `prereg/hashes.json` `untracked[".agent/project/hillclimb.md"]` `b64dec3f…` -> `88e16c2b…0f51f07`. No other
  entry changed. The git-ignored runbook was replaced at 13:53 EST by "Runbook v12 (2026-12-02)", which states that it
  replaces v11 whole and keeps v11 beside it as `hillclimb.v11.md`; that file's sha256 equals the amendment 14 pin
  (`b64dec3f…`), so v11 is unchanged and only the active runbook moved. v12 §2 step 1 says the pin must be renewed
  with an amendment entry. The implementer did not edit either runbook.
- **Why now.** The gate on cycle 18's commit (1d7a3c5) failed only on
  `tests/test_prereg.py::test_pinned_spec_and_runbook_hash[.agent/project/hillclimb.md]` (prereg, suite_green and
  tests_pass_and_skip all name that one test; every other gate passed). Cycle 18's code did not cause it.
- **Admitted counts: unchanged** (no code, pinned source, parameter or benchmark definition changed).

## Amendment 16 (2026-12-02, steering files reorganised at the owner's request): runbook renamed to `plan.md` and revised; spec cut to the sections in force

- **What.** Two `untracked` entries of `prereg/hashes.json`, its `note`, the matching path in
  `src/tariff_compiler/prereg.py` (`UNTRACKED`), and the description of the pin in `prereg/README.md`. No pinned
  source, parameter, artifact or benchmark definition changed.
- **`.agent/project/hillclimb.md` `88e16c2b…0f51f07` is replaced by `.agent/project/plan.md` `5e0cadb5…4aba825`.**
  Renamed because it is no longer a loop runbook: it holds the rules, the money and the milestones. The v12 text is
  kept unchanged as `.agent/project/archive/hillclimb.v12.md` (sha256 equals the amendment 15 pin). Changes from v12:
  - a section on the steering-file layout (five live files, an archive, no progress log);
  - contraction recorded as stopped, with A0 reduced to tagging it;
  - precedence restated: the plan decides timing, scope, models and money; a new arm may change what the model is
    given and add loop states, never how a candidate is scored;
  - money: the ceiling ($7.00) and soft cap ($6.75) are stated as a code change with a ledger migration and an
    amendment at the start of A1, because the cap is a pinned constant and is also stored in the live ledger; the
    guard's reservation rule is written out (it was in spec §14.3);
  - rules restored from v11 that v12 had dropped: no agent opens per-item run outputs directly; reviewers never get
    per-item files; a benchmark bug means a departure from the pinned text and the lexicon goes to the owner
    unchanged; no check is loosened and expected values never come from the code's own output; no new document
    fetching; document text stays out of git; the test command takes its environment as an argument;
  - holdout made consistent: choices are made on tune instances from completed runs, holdout is run once per arm at
    its final setting, and the lock stays on for the whole run;
  - A1 gains the cap change as its first step and a logged viewer for single model outputs; A3 gains an explicit
    holdout step and an equal-spend baseline step; A4's routing guard after the critic is defined in code terms;
    Qwen's call settings are stated; the label audit is added to the parked list.
- **`.agent/project/spec.md` `f48d3cdc…6a23a9f` -> `ddfa618a…e632483`.** The file is now a cut of spec v4.2: the
  glossary and §4, §5, §6, §7, §8, §10, §12, §13, §15, §16, §17 and §23, each copied unchanged under its original
  number, below a new header. Left out: the status header, the "spec on a page" list, §1 to §3, §9, §11, §14
  (providers, roster, budget enforcement, cost plan), §18 to §22, §24 and §25. The plan file now decides those
  topics, or they are history. The full v4.2 text is kept unchanged as `.agent/project/archive/spec.v4.2.md`
  (sha256 equals the previous pin, `f48d3cdc…`).
- **Why.** The owner asked for the steering files to be compacted to five live files and for the runbook to carry a
  name that says what it is. The sections of the spec that define the benchmark, the scoring contract and the
  verifiers are word for word what was pinned before. The plan's changes from v12 follow an independent review of
  the reorganised files.
- **Admitted counts: unchanged** (no code path, pinned source, parameter or benchmark definition changed).

## Amendment 17 (2026-12-02, implementer): comments and docstrings of thirteen pinned sources reworded

- **What.** Comments and docstrings only, in 13 of the 15 pinned sources: citations of the git-ignored steering
  files, of their section numbers, of phase and milestone names and of review ids were replaced by the reason in
  plain words. No code line changed. `bench/lexicon.py` was left untouched (any edit to it goes to the owner first)
  and `engine/pysam_worker.py` had nothing to change.
- **Proof that only prose changed.** `tests/test_pinned_sources.py` compares each pinned file's syntax tree, with
  docstrings removed, against the same file at tag `contraction-done` (5f11263); all 15 are equal. Nothing in `src/`
  reads a module's `__doc__`. The test fails on any changed code line (checked by changing one constant in
  `bench/split.py` and undoing it).
- **Hashes** (`prereg/hashes.json` `sources`, `src/tariff_compiler/` omitted). A second, same-day commit rewrapped
  over-long reworded lines in five of these files (`bench/split.py`, `bench/plan.py`, `data/extract.py`,
  `engine/canon.py`, `engine/mutate.py`); the hashes below are the final ones, and the tree check above still holds:
  - `bench/gtr.py` `f25b5d8d…14b2c277` -> `dbc8a3ed…c9838f64`
  - `bench/build.py` `976e8459…67652729` -> `02b7fb65…84a6c771`
  - `bench/split.py` `2fdcadbf…97a19f3f` -> `6b1b9626…94d8253b`
  - `bench/plan.py` `bb8a9ec0…2639ced9` -> `f9ed8ac8…940ecbf5`
  - `data/extract.py` `1e8d5344…abd6be1c` -> `485887a9…03952b5d`
  - `data/urdb.py` `bbbe93bc…3e76456f` -> `d8c6f17d…83c2dd86`
  - `data/corpus.py` `646dd0b0…e613ba1e` -> `60d749ba…c092ab55`
  - `engine/canon.py` `a89e117c…cf04834d` -> `1e4e1333…fb1a95a9`
  - `engine/contract.py` `bf4322bd…766851a6` -> `a0409793…ce88f490`
  - `engine/engine.py` `7060ffff…a92dd476` -> `e8fa6433…40fef9f8`
  - `engine/panels.py` `55f680c3…163a8959` -> `b47d3ac9…c25a3f47`
  - `engine/mutate.py` `014ff5a6…7fe78f29` -> `f3c15716…9d1eec1b`
  - `engine/sensitivity.py` `7b68276b…4bda0dda` -> `291270ec…872460c0`
- **Admitted counts: unchanged**, recounted after the edit from `bench-v0/split.json` and the instance table (totals
  only): GT-R dev 113 instances / 49 documents / 20 utilities, test 137 / 74 / 33; GT-R-unknown dev 16 / 2 / 1,
  test 10 / 6 / 3. Same as before. Every pinned artifact, version and parameter hash is unchanged.

## Amendment 18 (2026-12-02, implementer): plan file re-pinned after an edit made outside this step

- **What.** `prereg/hashes.json` `untracked[".agent/project/plan.md"]` `5e0cadb5…4aba825` -> `88fe0dfa…923e7427`. No
  other entry changed.
- **Why.** The git-ignored plan file was modified at 2026-12-02 15:57:27 EST, six minutes after tag `contraction-done`
  (15:51:57) and at the same second as the two other steering files, which record that step's suite run. This step's
  implementer did not edit it and did not read a copy of the earlier version, so what changed is not described here.
  From then on `tests/test_prereg.py::test_pinned_spec_and_runbook_hash[.agent/project/plan.md]` failed (seen on the
  first suite run of this step, before any file was edited); every other test passed. The owner or orchestrator
  should confirm the edit was intended; if not, this entry is reverted by its inverse.
- **Admitted counts: unchanged** (no code, pinned source, parameter or benchmark definition changed).

## Amendment 19 (2026-12-02, implementer; live values appended by the orchestrator): run ceiling $7.00, soft cap $6.75, Qwen on the roster, sub-budgets for the remaining work

- **What (code and pinned values).** `llm/ledger.py`: `RUN_CEILING_USD` 5.00 -> 7.00, `DEFAULT_SOFT_CAP_USD`
  4.75 -> 6.75, and a new owner method `set_soft_cap` (`utc ledger set-soft-cap --usd X`) that raises the soft cap
  stored in a ledger file, refusing a value above the in-code cap or below what the sub-budgets already sum to.
  `llm/models.py`: `qwen/qwen3.8-flash` joins the roster, pinned to endpoint `alibaba/us-east-1` (provider Alibaba)
  at $0.15 / $0.47 per 1M tokens; the guard refuses every other id. `PRICES_READ_AT` 2026-12-01T19:35Z ->
  2026-12-02T23:09Z (Qwen's listing; GLM and DeepSeek are unchanged). `prereg/openrouter_prices.json` gains Qwen's
  listing (model level, its three endpoints, which list tools and structured outputs, and `read_at_by_model`); the
  GLM and DeepSeek entries are unchanged. `prereg/hashes.json`: `artifacts["prereg/openrouter_prices.json"]`
  `c0d2b930…dddd2d6` -> `2b16df75…8692836`; `versions.paid_run` soft cap 4.75 -> 6.75, ceiling 5.0 -> 7.0, Qwen
  added to `models`, `prices_read_at` as above. The seeded sub-budgets of a new ledger file (spike $1.00, dev_runs
  $3.25, unallocated $0.50) are unchanged. ADR-010 records the roster change.
- **Endpoint rule.** The cheapest endpoint listing both tools and structured outputs. `alibaba/us-east-1` and
  `alibaba` tie at 0.15 / 0.47; `alibaba/us-east-1` is pinned because it lists no separate cache-write price.
  `featherless/fp8` (0.15 / 0.50) lists no structured outputs.
- **Qwen's settings,** written into each plan file before the probe: temperature 0, `reasoning: {"enabled": false}`,
  `max_tokens` 4096 (DeepSeek's). Pre-stated fallback, applied only if the probe with those settings is refused:
  `reasoning: {"effort": "low"}`, `max_tokens` 16384 (as for GLM, amendment 1). If it is applied, a further entry
  below says so.
- **Sub-budgets (the orchestrator sets them on the live ledger after raising its stored cap).** Named for the work,
  not for a milestone: `diagnosis` $0.80, `retrieval` $0.60, `agent` $1.50, `workers` $1.50, `code_mode` $1.50,
  `rerun_reserve` $0.40 -> $0.60; the unused `e3`, `e4`, `e5`, `e8` -> $0. With `spike` and `dev_runs` at what they
  spent, the sub-budgets sum to about $6.69, under the $6.75 cap. Order: raise the stored cap, then zero `e3`, `e4`,
  `e5`, `e8`, then set the six; each `set-budget` is checked against the sum at that moment, so setting the new ones
  first is refused. A ledger whose `spike`, `dev_runs` or `unallocated` caps sit above their spend (a new file is
  seeded at $1.00, $3.25, $0.50) needs each lowered to its spend first, or the six do not fit.
- **Why.** The owner raised the run's ceiling to $7.00 (of a $20.00 total) and added a third model family so that
  cross-model agreement can be computed with three families as the design defines it.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).
- **Live values** (appended by the orchestrator after running the `utc ledger` commands): set on 2026-12-02 with `utc ledger`: stored soft cap $6.75. Sub-budget caps: diagnosis $0.80, retrieval $0.60, agent $1.50, workers $1.50, code_mode $1.50, rerun_reserve $0.60; e3, e4, e5, e8 and unallocated $0; spike $0.042137 and dev_runs $0.146298 unchanged (both fully spent). Caps sum to $6.688435, under the soft cap. Committed spend at the time: $0.188413, held $0.000022.

## Amendment 20 (2026-12-04, owner): the critic signal becomes a secondary test in the analysis plan

- **What.** `prereg/analysis-plan.md`, choice 2: "descriptive only" -> a secondary one-sided test that the workers'
  critic signal C has AUROC above 0.65 on arm 7's runnable final outputs on GT-R test, with H4's utility-clustered
  bootstrap (B = 10,000, seed 0), alpha 0.05, outside the Holm family of H4 and H1. It is a test only if arm 7 runs
  and its outputs hold at least 30 wrong outputs in at least 15 utilities; otherwise descriptive. C never routes an
  output. Section 4 gains the row and the condition; the arm table's role for arm 7 names it.
- **Why.** On dev tune C separated wrong from right outputs far better than the pinned score (AUROC 0.768 against
  0.548, `docs/dev-workers.md`), a finding made after the fact on one arm's outputs. A pre-declared test on test
  checks it at no extra cost, since arm 7 already runs the critic. Routing on C was not chosen: it would need a new
  dev run to freeze a threshold.
- **When.** Before any call on the test split.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).

## Amendment 21 (2026-12-07, owner; written by the orchestrator): plan v14, harness engineering, re-pinned

- **What.** The git-ignored plan file is rewritten as v14 from the owner's harness-engineering roadmap; v13 (all its
  milestones done) is archived beside it. `prereg/hashes.json` `untracked[".agent/project/plan.md"]`
  `88fe0dfa…923e7427` -> `a351353e…487871f2`. No other entry changed.
- **What v14 sets.** Accuracy first, cost second, under hard budgets. Six milestones on dev: money and an evaluation
  scorecard ($0); oracle retrieval, a diagnostic that compiles from the answer key's pages to ask whether context
  limits accuracy ($0.40); two frontier models chosen by the owner on the unchanged harness ($3.00); scoped workers
  with typed parts and deterministic assembly ($1.50); per-stage model routing on label-free signals ($1.50); a
  rehearsal and README pass ($0). A new rule: at run time nothing derived from the answer key reaches a model input,
  a tool, a verifier or a control decision; the oracle condition is the one labelled exception, never a system arm,
  never read by a routing rule and never run on the test split. Each decision rule is written before the run it
  governs. The test split stays untouched; `prereg/analysis-plan.md` changes only by amendment.
- **Money.** The owner raised the total to $10.00. The cap change itself (code constants, stored soft cap,
  sub-budgets, and analysis-plan choice 11) is a separate amendment, made before any paid call.
- **Admitted counts: unchanged** (no code, pinned source, parameter or benchmark definition changed).

## Amendment 22 (2026-12-07, owner; written by the implementer; live values appended by the orchestrator): run ceiling $10.00, soft cap $9.75, sub-budgets for the remaining dev work, analysis-plan choice 11 rewritten

- **What (code and pinned values).** `llm/ledger.py`: `RUN_CEILING_USD` 7.00 -> 10.00, `DEFAULT_SOFT_CAP_USD`
  6.75 -> 9.75. `prereg/hashes.json` `versions.paid_run`: soft cap 6.75 -> 9.75, ceiling 7.0 -> 10.0; no other entry.
  The seeded sub-budgets of a new ledger file are unchanged. The refusal tests move with the constants.
- **Sub-budgets (the orchestrator sets them on the live ledger after raising its stored cap).** New: `oracle_retrieval`
  $0.40, `frontier_models` $3.00, `scoped_workers` $1.50, `routing` $1.50. Kept: `rerun_reserve` $0.60. Finished
  work lowered to what it spent (committed plus held, rounded up to the micro-dollar): `diagnosis`, `retrieval`,
  `agent`, `workers`, `code_mode`. `spike`, `dev_runs` stay at their spend; `e3`, `e4`, `e5`, `e8`, `unallocated` stay
  $0. With spend so far that is about $9.02, under the $9.75 cap; the rest stays unallocated. Order: raise the stored
  cap, lower the five finished sub-budgets, then set the four new ones; each `set-budget` is checked against the sum
  at that moment, so setting the new ones before lowering is refused (about $6.69 + $6.40 > $9.75).
- **Analysis plan, choice 11 (before any test call).** Old choice cell: "**Test budget.** The owner holds the $13.00
  not spendable in the dev run ($20.00 total). Set the test sub-budget." Old resolved cell: "Not set here. The ledger
  ceiling ($7.00) stays until the owner raises it by an amendment, which states the test sub-budget, before any test
  call; arms that do not fit drop in the order of section 5." New choice cell: "**Test budget.** Set the test
  sub-budget. (When this plan was committed the dev ledger ceiling was $7.00; amendment 22 raised it to $10.00.)" New
  resolved cell: "Not set here. The dev ledger ceiling is $10.00 (soft cap $9.75, amendment 22). The test sub-budget
  is set by a later amendment, before any test call; whether the $10.00 must also cover the test run is an open owner
  question. Arms that do not fit drop in the order of section 5." Section 0 gains: "Choice 11 was rewritten by
  amendment 22 (2026-12-07), before any test call." Why: the old resolved text says the $7.00 ceiling stays until the
  owner raises it by the amendment that states the test sub-budget; the ceiling is now raised without one.
- **Why.** The owner raised the dev ceiling to $10.00 (2026-12-07; "subject to change"), counting the $2.015 already
  spent, and the OpenRouter key's credit limit to $10.00. The test run's money is set by a later amendment; whether
  the $10.00 must also cover it is an open owner question.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).
- **Live values** (appended by the orchestrator after running the `utc ledger` commands):
  set on 2026-12-07 with `utc ledger`: stored soft cap $9.75. Sub-budget caps: diagnosis $0.201167, retrieval
  $0.080654, agent $0.916091, workers $0.216183, code_mode $0.412829 (each lowered to its spend), oracle_retrieval
  $0.40, frontier_models $3.00, scoped_workers $1.50, routing $1.50, rerun_reserve $0.60; spike $0.042137 and
  dev_runs $0.146298 unchanged; e3, e4, e5, e8 and unallocated $0. Caps sum to $9.015359, under the soft cap.
  Committed spend at the time: $2.015336, held $0.000022.

## Amendment 23 (2026-12-07, owner; written by the orchestrator): frontier-model subset sized from measured cost

- **What.** Plan v14's model-capability step: the number of instances N is the largest for which 1.5 times the
  actual $ per instance measured on the representative tariffs fits the sub-budget, aiming at about 20 instances
  with both frontier models in both conditions, in place of sizing from every call's reserved worst case. The guard
  still reserves each call's worst case, so a run that reaches the sub-budget stops as a fair prefix, reported as
  partial. A model whose representative-tariff call stops at `max_tokens` runs the subset at 8192. The roster
  amendment is renumbered 24. `prereg/hashes.json` `untracked[".agent/project/plan.md"]` `a351353e…487871f2` ->
  `9d7a3266…710d91ba`. No other entry changed.
- **Why.** Reserved worst cases (both attempts at the full output cap) run about five times the expected spend
  (about $0.33 against $0.06 per instance for both models), which held the subset to about 8 instances.
- **When.** Before any frontier-model call.
- **Admitted counts: unchanged** (no code, pinned source, parameter or benchmark definition changed).

## Amendment 24 (2026-12-08, owner's choice of models 2026-12-07; written by the implementer): GPT 6.2 Sol and Gemini 4 Neon on the roster, with their `:batch` ids

- **What (code and pinned values).** `llm/models.py`: four ids join `ROSTER` (role `frontier`), each pinned to the
  endpoint the endpoint rule below picks, with `reasoning_mandatory` as listed (true for all four):

  | Id | Pinned endpoint | Reported provider | $/M in | $/M out |
  | --- | --- | --- | --- | --- |
  | `openai/gpt-6.2-sol` | `azure` | Azure | 2.0 | 10.0 |
  | `openai/gpt-6.2-sol:batch` | `openai` | OpenAI | 1.0 | 5.0 |
  | `google/gemini-4-neon` | `google-ai-studio/flex` | Google AI Studio | 1.5 | 7.5 |
  | `google/gemini-4-neon:batch` | `google-vertex/global` | Google | 1.5 | 7.5 |

  The guard refuses every other id. `PRICES_READ_AT` 2026-12-02T23:09Z -> 2026-12-08T10:13Z (the four new ids'
  listing, read from the public `/api/v1/models` and `/api/v1/models/<id>/endpoints` without a key; GLM, DeepSeek
  and Qwen are unchanged). `prereg/openrouter_prices.json` gains the four ids (model level: every price field,
  `context_length`, `reasoning`, `supported_parameters`; every listed endpoint with its price fields,
  `max_completion_tokens`, `context_length`, `tools` and `structured_outputs`) and their `read_at_by_model`; the
  existing entries are unchanged. `prereg/hashes.json`: `artifacts["prereg/openrouter_prices.json"]`
  `2b16df75…68692836` -> `9e10fd32…656d3bd9`; `versions.paid_run.models` gains the four ids; `prices_read_at` as
  above. `prereg/frontier-probe-plan.json` (sha256 `81fab01f…96c4bbb8`) is written from the roster and re-derived by
  the replay check.
- **Code already committed that this amendment records.** A request carries `temperature` only when it is not None
  (every existing cache key unchanged); `utc probe` takes the probe entry's `temperature`, reports `latency_s`, writes
  its record with `--out` (refusing an existing path, writing nothing for a probe that was not sent), and returns
  `paid_work_stopped` or `budget_refused` instead of a traceback when the ledger refuses it. A plan with a `sizing`
  block is checked at start on the smaller of its sized $ and its unfinished jobs' worst case, and its slice keeps
  what each call was charged rather than its worst case: this carries out amendment 23.
- **Endpoint rule** (also in ADR-011): among the model's endpoints that list both tools and structured outputs
  (`structured_outputs` and `response_format`), a maximum completion of at least 8192 tokens or none stated, and a
  context of at least 65,536 tokens or none stated, leave out only those with a price these requests can incur
  beyond the reserved worst case: a non-zero per-request price, or an internal-reasoning price above the completion
  price. A price field that is absent, zero or "0" is not a price. Of the rest, the one with the lowest list $ for
  12,000 prompt and 3,000 completion tokens; a tie goes first to an endpoint with no cache-write price, then to the
  tag first in alphabetical order. The completion and context filters are additions to plan §4's "cheapest endpoint
  supporting both": an endpoint that cannot return 8192 tokens cannot run the output-cap rule, and 65,536 covers the
  longest planned prompt (17,101 estimated tokens) with the retry's overhead, the first reply and 8192 output
  tokens. The rule reproduces Qwen's pin (amendment 19). Applied to the listing (`tests/test_prereg.py` applies it to
  the saved file): GPT 6.2 Sol: `azure`, `google-vertex/global` and `openai` tie at 2 / 10 and all list a
  cache-write price, so `azure` (alphabetical); `amazon-bedrock/global` lists no structured outputs; `openai/fast`
  (4 / 20) and `openai/ultrafast` (6 / 30) cost more. Gemini 4 Neon: `google-ai-studio/flex` at 1.5 / 7.5, its
  internal-reasoning price (7.5) equal to its completion price; `google-ai-studio` (max completion 65,536) and
  `google-vertex/global` at 3 / 15; the two priority endpoints at 5.4 / 27. Each `:batch` id lists one endpoint,
  which passes. Sol's endpoints list higher prices above 272,000 prompt tokens, which no planned prompt reaches.
- **Settings rule** (pinned verbatim in `prereg/frontier-probe-plan.json`): primary settings reasoning
  `{"enabled": false}`, `max_tokens` 4096; the forced settings, reasoning `{"effort": the lowest listed effort}` and
  `max_tokens` 8192, when the listing marks reasoning mandatory, when the primary probe reports reasoning tokens, or
  when it is refused with HTTP 400 or 422 or `reasoning_required` (the last two only after a forced probe passes).
  A model with any representative call still failed after the one resume with HTTP 4xx other than 401, 402, 403,
  404 and 429 is treated as the schema's hard fail: left out of the subset, the owner asked, the harness unchanged.
  **Applied:** both models' listings mark reasoning mandatory, and both name `low` as their lowest effort, so both
  run reasoning `{"effort": "low"}` with `max_tokens` 8192 from their first probe (which sends that setting at 1024
  tokens; no fallback probe).
- **Temperature rule:** temperature 0 for a model whose listing names temperature among its supported parameters;
  otherwise the request carries no temperature and the rows say "provider default temperature". **Applied:** GPT
  6.2 Sol (and its `:batch` id) names none, so it runs at the provider default; Gemini 4 Neon names it, so 0.
- **Batch rule:** a `:batch` id is used only if it is on the roster (listed, with an endpoint passing the endpoint
  rule: true for both) and its probe at the model's settings passes and answers within 60 s; a transport error on a
  `:batch` id in the representative runs switches the subset to the standard id, re-priced at its list price.
- **Output-cap rule:** a model with any representative call stopped at `max_tokens` runs the subset at 8192; a model
  already at 8192, as both are under the forced settings, keeps 8192.
- **Why.** The owner chose the two frontier models on 2026-12-07 (plan §4) to measure model capability on the
  unchanged harness.
- **When.** Before any frontier-model call.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).

## Amendment 25 (2026-12-08, owner; written by the implementer): Gemini 4 Neon re-pinned to its standard endpoint, no `:batch` ids

- **Owner decisions (2026-12-08).** "Don't use google-ai-studio/flex, just use neon": a service-tier variant of a
  provider's endpoint (a tag ending `/flex` or `/priority`) is left out of the endpoint rule (amendment 24), an
  owner exclusion added to it. "We don't need :batch, ignore it": no `:batch` id is used; both had answered HTTP 404
  (batch ids cannot be used with the chat completions endpoint) on their probes.
- **What (code and pinned values).** `llm/models.py`: `google/gemini-4-neon` `google-ai-studio/flex` (1.5 / 7.5)
  -> `google-ai-studio` (Google AI Studio, 3.0 / 15.0 per 1M tokens in / out, max completion 65,536). Applied to the
  saved listing without the service tiers, `google-ai-studio` and `google-vertex/global` tie at 3 / 15, both with a
  cache-write price, so `google-ai-studio` (first alphabetically). `openai/gpt-6.2-sol` stays on `azure` (2 / 10):
  none of its endpoints is a service tier. `openai/gpt-6.2-sol:batch` and `google/gemini-4-neon:batch` leave
  `ROSTER` and `prereg/openrouter_prices.json` (with their `read_at_by_model`); the guard refuses them.
  `PRICES_READ_AT` unchanged (2026-12-08T10:13Z, the same listing). `prereg/hashes.json`:
  `artifacts["prereg/openrouter_prices.json"]` `9e10fd32…656d3bd9` -> `785a5e15…09dd9355`;
  `versions.paid_run.models` loses the two `:batch` ids and Gemini's entry becomes `google-ai-studio` 3.0 / 15.0.
- **Rules.** The batch rule becomes "No :batch variant is used (owner, 2026-12-08): each frontier model runs its
  standard id"; the sizing rule loses its batch-switch sentence. The probe plan no longer has `:batch` entries or a
  `batch_id` setting; `prereg/frontier-probe-plan.json` `81fab01f…96c4bbb8` -> `9d2a9eae…0f449e50`, re-derived by
  the replay check. The settings, temperature and output-cap rules are unchanged.
- **Probe records.** A probe speaks only for the route it was sent on: the settings rule now reads a probe record only
  when its `pinned_endpoint` and prices equal the model's pin today, and otherwise refuses `probe_stale:<model>`.
  Gemini's probe record (served by `google-ai-studio/flex`) moves to `runs/frontier-probes/superseded/`, where its
  charge ($0.000241) still counts in the probe spend; Gemini is probed again on `google-ai-studio` before any
  representative run. Sol's probe record (on `azure`) stands. The two `:batch` probe records stay as made.
- **Representative plans.** The four plans committed earlier (Gemini priced at the flex tier) are withdrawn
  unrun and leave the replay check; they are written again, by the same rules, after Gemini's new probe. Gemini's
  worst cases double at the new price (about $0.70 BM25 and $0.72 value pages, from $0.35 and $0.36).
- **When.** Before any frontier compile call: no representative or subset run has been made; the only frontier calls
  so far are the four probes.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).

## Amendment 26 (2026-12-08, owner; written by the orchestrator): reasoning effort high on the cheap models

- **What.** Plan v14 gains a step beside the frontier comparison: GLM, DeepSeek and Qwen run the retry baseline with
  reasoning effort high, everything else unchanged, on the same dev tune instances and pages as their committed rows,
  sized from the measured cost of one short and one long representative tariff per model, long documents first. A new
  sub-budget `reasoning_high` of $0.70 comes from the unallocated room under the soft cap. Reports also give the
  provider-billed spend beside the ledger's list-price spend. `prereg/hashes.json`
  `untracked[".agent/project/plan.md"]` `9d7a3266…710d91ba` -> `07910f31…86c3a1e4`.
- **Why.** Every DeepSeek and Qwen arm ran with reasoning off and GLM at effort low, while both frontier models
  reason by requirement; this separates the effect of reasoning from the effect of the model.
- **When.** Before any call at effort high.
- **Admitted counts: unchanged** (no code, pinned source, parameter or benchmark definition changed).

## Amendment 27 (2026-12-08, owner default; written by the implementer): frontier input priced at the cache-write price

- **Cause.** `utc plan-frontier-subset` refused `charged_over_list_price` for `openai/gpt-6.2-sol` on the committed
  representative runs. Sol's pinned endpoint (`azure`) billed the prompt tokens of some calls at its listed
  `input_cache_write` price, $2.5 per 1M, instead of its $2 prompt price: the long BM25 call, 6352 prompt + 857
  completion tokens, was billed $0.024449 = 6352 x 2.5e-6 + 857 x 1e-5 exactly, against $0.021274 at the $2 list
  price; other calls were billed below list (cache reads). The guard's worst case (prompt tokens at the prompt price)
  could therefore under-reserve the input part of a call by up to 25%.
- **Rule.** For the frontier pins only, the input price used for every reservation, every list-$ computation and the
  `charged_over_list_price` check is the higher of the pinned endpoint's listed prompt and `input_cache_write` prices
  (saved listing of 2026-12-08T10:13Z): GPT 6.2 Sol on `azure` max(2.0, 2.5) = 2.5 per 1M; Gemini 4 Neon on
  `google-ai-studio` max(3.0, 0.0833) = 3.0 (unchanged). The endpoint rule and both endpoints are unchanged. GLM,
  DeepSeek and Qwen keep their prompt prices, so every committed score, report and cache key of theirs is unchanged.
- **What (code and pinned values).** `llm/models.py`: the frontier entries carry their listed prompt price beside the
  input price (Sol 2.5 in, 2.0 listed prompt, 10 out). `prereg/openrouter_prices.json` gains `frontier_input_per_m`
  (each frontier pin's prompt, cache-write and input price, and the rule); `prereg/hashes.json`
  `artifacts["prereg/openrouter_prices.json"]` `785a5e15…09dd9355` -> `f22f0f44…3dff9a93`; `versions.paid_run.models`
  Sol `usd_per_m_in` 2.0 -> 2.5.
- **Probe records.** A probe record states the endpoint's listed prompt and completion prices, and the stale check
  compares the endpoint and those listed prices, not the input price: the price rule changes what a call on the same
  route is reserved and priced at, not the route the probe spoke for. Sol's committed probe record (`azure`, 2.0 /
  10.0) stays valid.
- **Representative plans.** The four committed representative plans were written and run at the prompt price; their
  worst cases and per-instance caps keep that price when re-derived (by the validator and the replay check), so they,
  their runs and the run markers' plan hashes stay as committed. Their runs' list $ in the frontier report
  (`docs/dev-frontier.md`, `runs/dev-frontier/summary.json`) is now at the input price; the charges are unchanged.
  The subset plans are sized, capped and reserved at the input price.
- **Ledger.** Existing ledger rows are not rewritten.
- **When.** After the representative runs, before any subset call: no subset call has been made.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).

## Amendment 28 (2026-12-08, owner default; written by the implementer): the reasoning-effort plans' own route and prices

- **Cause.** The public listing read 2026-12-08T12:14Z, before any call at effort high, differs from two cheap pins:
  GLM's pinned endpoint `relace/fp4` now lists $0.0399 per 1M prompt tokens (pinned 0.0356; completion 0.0784, under
  the pinned 0.0815); Qwen's pinned `alibaba/us-east-1` is no longer listed, and its only endpoint is `alibaba`
  (0.113 prompt, 0.382 completion, 0.177 cache write per 1M; maximum completion 131,072; context 1,000,000; lists
  reasoning, tools, response_format and structured outputs). DeepSeek's `wafer/us` is unchanged (0.0503 and 0.48
  listed, under the pinned 0.051 and 0.567). The comparison's listing rule would leave GLM out (prompt price above
  the pin) and has no endpoint for Qwen.
- **Rule.** For the reasoning-effort plans only (experiment `reasoning_high`), each plan file records a route and
  price table that every reservation, list $ and per-instance cap of those plans uses: GLM keeps `relace/fp4` at the
  higher of the pinned and listed price per token type, 0.0399 in and 0.0815 out; Qwen runs on `alibaba` (route order
  `["alibaba"]`, no fallbacks) at 0.177 in and 0.47 out; DeepSeek keeps its pin. Qwen's input price is the higher of
  the pinned 0.15, the listed prompt 0.113 and the listed cache-write 0.177 (the rule amendment 27 applies to the
  frontier pins, since a provider may bill prompt tokens at the cache-write price); the owner's default named 0.15,
  which the comparison's cache-write check would have refused. A plan file's table is honoured only when it equals
  the code's (`devrun/reasoning_plans.OVERRIDES`); a plan without it is checked against the roster, so GLM is left
  out (`price_above_roster`) and Qwen's endpoint is not listed (`endpoint_not_listed`).
- **What (code).** `llm/client.py`: a client may carry its own prices for roster models (route, reservation, list $
  and charge); the request's route defaults to the roster's, so every existing request, cache key and committed
  figure is unchanged. `llm/probe.py` reads the client's price. `utc probe --plan` sends at a plan's table only when
  it is the rule's, else refuses `price_overrides_not_the_rule's`. The roster (`llm/models.py`) and
  `prereg/openrouter_prices.json` are unchanged.
- **When.** Before any call at effort high: no reasoning-effort probe or run has been made.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).

## Amendment 29 (2026-12-08, owner; written by the implementer): scoped workers on GLM at reasoning effort high

- **What.** Plan v14's scoped-workers step changes before any of its calls. The cheap model is GLM at reasoning
  effort high (D41, owner 2026-12-08), replacing DeepSeek: the effort-high setting, route `relace/fp4` with no
  fallbacks, `max_tokens` 32768, temperature 0. The primary comparator is GLM effort high B2 on the whole document,
  on the same tune instances (`runs/reasoning-high-glm-short`, `runs/reasoning-high-glm-long`); the existing workers
  (locator, compiler, critic on DeepSeek) and the committed retry baselines are labelled rows (model or setting
  differs).
- **Page source.** Every scoped arm is given the pages the existing workers' compiler was given (`runs/workers-tune`,
  `runs/workers-holdout`): the locator's pages, the whole document when locating was skipped, or the page index's
  top 5 when the locator failed. On long documents that is BM25 k = 5 for 34 of 39 instances (5 located), not the
  comparator's whole document.
- **Control row.** B2 (pinned IR prompt, unchanged) on GLM effort high with that page source, so the page source and
  the task boundaries are measured apart. Never a best-arm candidate.
- **Long-document priority.** The energy-charges and seasons-and-periods scopes come first on long documents: the
  long-document diagnosis found 19 of 39 long instances never solved by any arm, with energy 73% of their errors. The
  report breaks each arm's errors down by component.
- **Money.** Sub-budget `scoped_workers` $1.50. Subset plans are sized from the measured cost of one short and one
  long representative job per arm, scaled by the group's mean prompt estimate over the representative's (never
  below 1), with a 1.5 margin. Shrink order: model-defined scopes on long documents; then fixed scopes on long
  documents; then typed parts and the control on long documents; then fewer short instances (at least 10). A holdout
  reserve (1.5 x 15 x the most expensive new arm's short cell) is set aside before sizing and held out of every
  subset run's slice.
- **Prices.** The effort-high route and price table of amendment 28 (GLM 0.0399 in, 0.0815 out per 1M) is honoured
  for experiment `scoped_workers` as for `reasoning_high`, and only when a plan's table equals the code's.
- **Best arm, as applied.** A choice is made only from completed runs. The best new arm is the one with the most
  correct on the paired tune instances (those the comparator and every candidate scored and sent) of the groups in
  which every candidate's subset run completed; ties to the cheaper per instance, then typed, fixed, model. The best
  arm, among the best new arm, GLM effort high B2 and the existing workers, is chosen on the same instances; ties to
  the cheaper per instance, then to the existing arm (GLM effort high B2, then the existing workers). When a long
  cell is dropped, partial or not run, the choice rests on short instances alone, and the report says so.
- `prereg/hashes.json` `untracked[".agent/project/plan.md"]` `07910f31…86c3a1e4` -> `a2bfdc6b…d91cddb3`.
- **When.** Before any scoped-workers call: no scoped plan has been written or run.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).

## Amendment 30 (2026-12-09, owner; written by the implementer): an intermediate specification of the energy charges replaces task-level routing

- **What.** Plan v15 (owner direction 2026-12-08, D43–D45). Task-level routing is deferred (owner: no dynamic routing
  without evidence) and parked. In its place: one model call reads the whole document and writes an explicit
  specification of one schedule's energy charges (seasons, time-of-use periods, tiers, rates with evidence,
  exceptions, cross-references, ambiguities); code checks it against the document without the answer key, feeds the
  checks' problem lines into one retry, translates it into the program's energy component, and composes that
  component into the retry baseline's output. Failures are located (extraction, association, missing provision,
  translation, composition) at analysis time only.
- **Model.** GLM at reasoning effort high, with the effort-high comparison's settings and route (`relace/fp4`, no
  fallbacks, `max_tokens` 32768, temperature 0); no new probe.
- **Arms.** A: GLM effort high B2 on the whole document (existing, $0). B: model-defined scopes (existing, $0; the
  segmented reference). C: A's final output with its energy component replaced by the code translation of one
  energy-specification extraction on the whole document (one call plus one retry); when the specification is not
  translated, C has no energy component. C/fb: C, except that A's energy is kept when the specification has no
  translation; descriptive, decides nothing. The specification reads the whole document (A's input); no segmented +
  specification row, since the scoped page source is weaker and the row would confound the two.
- **The confound.** C differs from A in four ways at once: an extra call, an energy-only task, evidence and
  translation checks fed into the retry, and the specification format with code translation. C against A tests the
  arm, not the representation; first against final specification separates only the retry. No sentence credits the
  specification format with a gain.
- **Populations and stage 1.** Long dev tune only (39 instances). Never-solved and always-solved sets come from the
  long-document diagnosis' committed rows, including the oracle arms' rows, as the diagnosis does: this is instance
  selection, not a system decision. Stage 1 is 8 never-solved instances, drawn first from those where A's output is
  wrong in energy alone (C's ceiling), then from the other never-solved; and 4 always-solved; within each set one
  label per document per round, sha256 order. Stage 2 is the other 27, written only when the expansion rule says
  expand.
- **Disclosure.** No key of a committed plan file names a category, but the categories are readable from it in
  effect: stage-1 membership plus the document number gives each of its 12 labels' category exactly. So the
  committed stage-1 plan says, for 12 dev tune labels, whether every earlier arm was right on them. Accepted: dev tune
  only (never holdout), label ids and counts only (no document text, quote or answer-key value), and the same facts
  are already recomputable at $0 from the committed runs. The runner's validator never re-scores; the scorer and the
  report refuse a plan whose recorded category counts differ from the recomputed ones.
- **Expansion rule (verbatim, written before stage 1).** Evaluated on stage 1 only, and only when the stage-1 run's
  marker is `completed` (otherwise: no expansion, "stage 1 did not complete"). Expand to the remaining 27 long tune
  instances when either:
  - **(a)** C is correct on at least 2 of the 8 NS instances, **in at least 2 different documents**, **and** wrong on
    none of the 4 AS instances; or
  - **(b)** the final spec's pooled fact recall over the 12 instances is at least 80%.

  NS solves per document number are reported beside the rule. Why these numbers, with the noise of 12 instances in
  mind: every stage-1 NS instance is inside C's ceiling, so a solve is possible on each. They were solved by none of
  up to 19 arms, so a per-instance lucky solve rate of 5% is generous. Solves are **not independent within a
  document**: sibling schedules in one rate book share tables, so one lucky reading can solve several. Two lucky
  solves in one document: about 1.4% if independent, up to about 10% if fully correlated (either document
  all-or-nothing at 5%); so (a) does not count them. Treating each document as one trial (documents 1 and 5 are
  different utilities' rate books), P(a lucky solve in a given document) ≤ 1 − 0.95^4 ≈ 0.19 (4 instances each,
  independent being the upper bound), and P(both) ≤ 0.19² ≈ 0.035. The AS instances were solved by every arm that ran
  them, so one regression there is a real warning, not noise. (b) is the localisation clause: at ≥ 80% recall (stage
  1's key fact count is on the page) the spec is mostly right and the remaining failures sit in translation or
  composition, which $0 code changes can fix and the 27 further instances help locate. For scale, A's own fact recall
  on the planned stage 1 is 7/26 (3/22 on its never-solved instances, 4/4 on its always-solved), so 80% means 21 of
  those 26 key facts. A "no" closes the milestone on stage 1.
- **Queued control when (a) fires** (pre-stated; nothing built now). Clause (a) firing shows the arm helps, not the
  specification format. The report and the owner queue then name, as the next step before any sentence credits the
  representation, an energy-only typed-part call on the whole document: one call (plus one retry) of the scoped
  prompt restricted to the calendar and energy kinds, every page, on the stage-1 instances, its energy composed into
  A's program exactly as C's is; about $0.03 on stage 1. On attempt 0 only the format and the code translation then
  differ, and that comparison is the representation test. Stage 2 (if expanded) and this control are independent; the
  owner orders them.
- **Resolver trigger.** A resolver (one isolated call per ambiguity, its own row) is not built here. Its trigger: on
  stage 1, at least 3 of the 12 instances have a final specification holding an untranslatable item (a base rate
  named by an ambiguity, a tier basis the program cannot hold, a holiday-only period priced by a base rate).
  Translator refusals are not in the trigger; their count is reported beside it. A fired trigger goes to the owner
  queue.
- **Money.** Sub-budget `spec_refinement` $1.50, taken from `routing` (set to $0); run ceiling $10.00 and soft cap
  $9.75 unchanged. Each plan starts only if its worst case (the representative) or the lesser of its measured-cost
  projection (1.5 x measured $ scaled by prompt estimates) and its unfinished worst case (stage plans) fits the lesser
  of its slice and the sub-budget's headroom. Shrink order: stage 2 down to 10 instances; then no stage 2; stage 1 is
  never shrunk.
- **Prices.** The effort-high route and price table of amendment 28 (GLM 0.0399 in, 0.0815 out per 1M) is honoured
  for experiment `spec_refinement` as for `reasoning_high` and `scoped_workers`, and only when a plan's table equals
  the code's.
- **Holdout.** None: the arm is long documents only and the dev holdout is short documents only.
- `prereg/hashes.json` `untracked[".agent/project/plan.md"]` `a2bfdc6b…d91cddb3` -> `d4de8aa4…c5cb682c`.
- **When.** Before any energy-specification call: no such plan has been written or run.
- **Admitted counts: unchanged** (no benchmark definition, split, label, scoring code or filter changed).
- **Live values** (appended by the orchestrator after running the `utc ledger` commands, 2026-12-09): `routing` cap $1.50 → $0 (unspent), `spec_refinement` cap $0 → $1.50; ceiling $10.00 and stored soft cap $9.75 unchanged. Caps (or spend where higher) sum to $9.715359, under the soft cap. Committed spend at the time: $4.905871, held $0.012899.
