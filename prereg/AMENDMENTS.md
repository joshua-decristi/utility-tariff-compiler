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
