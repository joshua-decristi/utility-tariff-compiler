# Oracle retrieval diagnostic (dev)

Every oracle row here uses the answer key and is not a system: oracle (uses the answer key; not a system). Dev tune instances only, with Wilson 95% intervals on the instance count. Exploratory: the same tune instances informed earlier choices, and there is no multiplicity correction. GLM runs at reasoning effort low with max_tokens 16384, DeepSeek with reasoning off and max_tokens 4096. Analysis-plan arm 5 stays BM25 k = 5 unless the owner amends it. Written by `uv run utc dev-oracle-report` from the committed runs and plan files at $0.

## Population

- Long: dev GT-R (status gtr) passing the dev check whose document is over doc_token_limit tokens, holdout utilities left out, at least one answer page; sha256(label) order.
- Short: dev GT-R (status gtr) passing the dev check whose document is at most doc_token_limit tokens, holdout utilities left out, at least one answer page; sha256(label) order.

|  | Long (over 20k tokens) | Short (up to 20k tokens) |
| --- | --- | --- |
| Dev instances checked | 113 | 113 |
| In the length group | 39 | 74 |
| Holdout utilities left out | 0 | 15 |
| No answer page, left out | 0 | 0 |
| Instances (n) | 39 | 59 |
| Documents | 7 | 30 |
| Utilities | 5 | 9 |
| Value pages | 118 | 74 |
| Region pages | 250 | 133 |
| Ambiguous region (union fallback) | 22 | 3 |

## Long documents

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Input tokens / instance | Pages sent / instance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Value pages, B2 GLM — oracle (uses the answer key; not a system) | 39 | 41.0% (16/39; 27.1–56.6%) | 41.0% (16/39; 27.1–56.6%) | 17.4% (4/23; 7.0–37.1%) | 0.0% (0/16; 0.0–19.4%) | 0.0% (0/23; 0.0–14.3%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.000247 | $0.000603 | 5083.3 | 3.03 |
| Value pages, B2 DeepSeek — oracle (uses the answer key; not a system) | 39 | 35.9% (14/39; 22.7–51.6%) | 41.0% (16/39; 27.1–56.6%) | 20.0% (5/25; 8.9–39.1%) | 0.0% (0/14; 0.0–21.5%) | 8.0% (2/25; 2.2–25.0%) · r→w 0 | — | 97.4% (38/39; 86.8–99.5%) | — | $0.000722 | $0.001759 | 5555.4 | 3.03 |
| Region, B2 GLM — oracle (uses the answer key; not a system) | 39 | 38.5% (15/39; 24.9–54.1%) | 38.5% (15/39; 24.9–54.1%) | 25.0% (6/24; 12.0–44.9%) | 0.0% (0/15; 0.0–20.4%) | 0.0% (0/24; 0.0–13.8%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.000385 | $0.001002 | 8767.0 | 6.41 |
| Region, B2 DeepSeek — oracle (uses the answer key; not a system) | 39 | 35.9% (14/39; 22.7–51.6%) | 41.0% (16/39; 27.1–56.6%) | 24.0% (6/25; 11.5–43.4%) | 0.0% (0/14; 0.0–21.5%) | 8.0% (2/25; 2.2–25.0%) · r→w 0 | — | 97.4% (38/39; 86.8–99.5%) | — | $0.000853 | $0.002078 | 9534.6 | 6.41 |
| BM25 k = 5, B2 GLM | 39 | 35.9% (14/39; 22.7–51.6%) | 35.9% (14/39; 22.7–51.6%) | 44.0% (11/25; 26.7–62.9%) | 0.0% (0/14; 0.0–21.5%) | 0.0% (0/25; 0.0–13.3%) · r→w 0 | — | 89.7% (35/39; 76.4–95.9%) | — | $0.000312 | $0.000868 | 6616.8 | 5.00 |
| BM25 k = 5, B2 DeepSeek | 39 | 35.9% (14/39; 22.7–51.6%) | 35.9% (14/39; 22.7–51.6%) | 40.0% (10/25; 23.4–59.3%) | 0.0% (0/14; 0.0–21.5%) | 0.0% (0/25; 0.0–13.3%) · r→w 0 | — | 92.3% (36/39; 79.7–97.3%) | — | $0.000782 | $0.002178 | 6490.7 | 5.00 |
| Whole document, B2 GLM | 39 | 43.6% (17/39; 29.3–59.0%) | 43.6% (17/39; 29.3–59.0%) | 22.7% (5/22; 10.1–43.4%) | 0.0% (0/17; 0.0–18.4%) | 0.0% (0/22; 0.0–14.9%) · r→w 0 | — | 100.0% (39/39; 91.0–100.0%) | — | $0.001969 | $0.004516 | 53269.7 | 68.38 |
| Whole document, B2 DeepSeek | — | — | — | — | — | — | — | — | — | — | — | — | — |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: Value pages, B2 GLM — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Value pages, B2 DeepSeek — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Region, B2 GLM — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Region, B2 DeepSeek — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); BM25 k = 5, B2 GLM (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); BM25 k = 5, B2 DeepSeek (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Whole document, B2 GLM (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

Rows with no run, and jobs left out:

- Whole document, B2 DeepSeek: dropped by the long-document plan's shrink rule; never run

## Retrieval recall (BM25, long documents)

Source: `runs/dev-retrieval/recall.json` (BM25 at k = 3, 5, 10). Answer-key pages: pages of the pinned GT-R filter's region (gtr.match) that print one of the record's distinctive values (gtr.distinctive_values); the answer key grades the pages picked and never chooses them.

| k | Instances | All pages | Any page | Page recall |
| --- | --- | --- | --- | --- |
| 3 | 39 | 20.5% (8/39; 10.8–35.5%) | 69.2% (27/39; 53.6–81.4%) | 28.0% (33/118; 20.7–36.7%) |
| 5 | 39 | 30.8% (12/39; 18.6–46.4%) | 79.5% (31/39; 64.5–89.2%) | 47.5% (56/118; 38.7–56.4%) |
| 10 | 39 | 46.2% (18/39; 31.6–61.4%) | 94.9% (37/39; 83.1–98.6%) | 73.7% (87/118; 65.1–80.8%) |

These are the same 39 instances as the long population.

## Short documents (DeepSeek; reported, not in the decision rule)

| Row | n | First-attempt accuracy | Final accuracy | Error detection | False flags | Correction (right→wrong) | Incorrect accepted (of all) | Runnable | Accepted | $ / compilation | $ / correct | Input tokens / instance | Pages sent / instance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Value pages, B2 DeepSeek — oracle (uses the answer key; not a system) | 59 | 54.2% (32/59; 41.7–66.3%) | 66.1% (39/59; 53.4–76.9%) | 59.3% (16/27; 40.7–75.5%) | 0.0% (0/32; 0.0–10.7%) | 25.9% (7/27; 13.2–44.7%) · r→w 0 | — | 100.0% (59/59; 93.9–100.0%) | — | $0.000587 | $0.000888 | 3766.3 | 1.25 |
| BM25 k = 5, B2 DeepSeek | 59 | 55.9% (33/59; 43.3–67.8%) | 69.5% (41/59; 56.9–79.7%) | 61.5% (16/26; 42.5–77.6%) | 0.0% (0/33; 0.0–10.4%) | 30.8% (8/26; 16.5–50.0%) · r→w 0 | — | 100.0% (59/59; 93.9–100.0%) | — | $0.000723 | $0.001040 | 4973.7 | 3.12 |
| Whole document, B2 DeepSeek | 59 | 55.9% (33/59; 43.3–67.8%) | 69.5% (41/59; 56.9–79.7%) | 61.5% (16/26; 42.5–77.6%) | 0.0% (0/33; 0.0–10.4%) | 30.8% (8/26; 16.5–50.0%) · r→w 0 | — | 100.0% (59/59; 93.9–100.0%) | — | $0.000725 | $0.001043 | 5027.8 | 3.25 |

Dashes and left-out instances:

- B2 does not abstain: every output is returned: Value pages, B2 DeepSeek — oracle (uses the answer key; not a system) (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); BM25 k = 5, B2 DeepSeek (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted); Whole document, B2 DeepSeek (Incorrect accepted as valid, Incorrect accepted, of all, Coverage: accepted)

## Decision rule

**Rule.** Population: every long tune instance (document over 20k tokens, holdout utilities left out) with at least one answer page. Context limits accuracy if, on that long population, the better oracle condition beats BM25 k = 5 by at least 10 points averaged over the two models, with both differences positive. One-sided exact McNemar is reported, not gating. A "no" is written "the answer key's pages do not lift accuracy over BM25", and "context is not the limit" only if the region oracle also fails to beat GLM's whole-document row. On "no", the oracle study closes with its report.

**Definitions.** Accuracy: the retry baseline's final output (B2) correct at full coverage (the scorecard's final accuracy). The two models: GLM and DeepSeek. BM25 k = 5: the committed retrieval-default run (k = 5). Paired instances of a condition: the population's instances scored (correct, incorrect or compile_failed) in all four of its rows (the condition on each model and BM25 k = 5 on each model) whose B2 job had its first attempt sent in all four. A job whose first attempt was not sent or was refused (a stopped run, a budget refusal) is left out of the pairs and counted; a job whose calls failed (an outage) stays in, scored compile_failed (failure_rule). Difference (points) for a model: 100 x (oracle correct - BM25 correct) / paired instances. A condition is eligible only if both of its models' oracle runs were scored; the better condition is the eligible one with the larger mean difference, a tie going to value pages. Yes: the better condition's mean difference is at least 10 points and both of its differences are greater than 0, in exact arithmetic. No eligible condition: the rule is not evaluated. Beat (region against GLM's whole document, on the instances scored and sent in both): strictly more correct; "fails to beat": equal or fewer. Partial: an oracle run whose rows enter the rule has a run marker that is not completed; the rule is then evaluated on the paired instances and the verdict says partial.

| Condition | Model | Paired n | Oracle correct | BM25 k = 5 correct | Difference (points) | Oracle only | BM25 only | McNemar one-sided p (reported, not gating) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| value pages | GLM | 39 | 16 | 14 | 5.1 | 3 | 1 | 0.3125 |
| value pages | DeepSeek | 39 | 16 | 14 | 5.1 | 2 | 0 | 0.2500 |
| region | GLM | 39 | 15 | 14 | 2.6 | 2 | 1 | 0.5000 |
| region | DeepSeek | 39 | 16 | 14 | 5.1 | 2 | 0 | 0.2500 |

- Value pages: mean difference 5.1 points; both differences positive: yes; 0 instances left out (a job not sent).
- Region: mean difference 3.8 points; both differences positive: yes; 0 instances left out (a job not sent).
- Better condition: value pages.

**Verdict.** The answer key's pages do not lift accuracy over BM25. Context is not the limit.

## Region oracle against GLM's whole document

On 39 instances scored and sent in both: region GLM 15 correct, whole document GLM 17 correct; the region oracle fails to beat GLM's whole document.

## Runs

| Step | Plan | Model | Condition | Group | Status | Scored | Cached jobs | Worst case $ | Per-instance cap $ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `prereg/oracle-value-pages-long-glm-plan.json` | GLM | value pages | long | completed | yes | 0 | 0.172861 | 0.0051 |
| 2 | `prereg/oracle-value-pages-long-deepseek-plan.json` | DeepSeek | value pages | long | completed | yes | 0 | 0.230698 | 0.0069 |
| 3 | `prereg/oracle-region-long-glm-plan.json` | GLM | region | long | completed | yes | 0 | 0.188387 | 0.0058 |
| 4 | `prereg/oracle-region-long-deepseek-plan.json` | DeepSeek | region | long | completed | yes | 0 | 0.252941 | 0.0078 |
| 5 | `prereg/oracle-value-pages-short-deepseek-plan.json` | DeepSeek | value pages | short | completed | yes | 14 | 0.331944 | 0.0067 |
