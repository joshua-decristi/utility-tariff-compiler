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
