# DEV REHEARSAL, not a result

**DEV REHEARSAL, not a result.** A rehearsal of the analysis on dev, written by `utc dev-rehearsal` ($0) from the committed runs' scored rows; every number below is in `runs/dev-rehearsal/summary.json`. Rates are dev, on the tune instances only, with Wilson 95% intervals on the instance count; the holdout appears as counts only. Code Mode was not built: it waits on the owner's choice of sandbox.

![DEV REHEARSAL, not a result: cost against correct at full coverage](dev-rehearsal-cost-quality.svg)

## Arms

Each arm on the dev tune instances it ran on. $ is list price from the reported usage, cached calls counted. Coverage ranks outputs by the verifier score without V4 (hard fail, V2 failures, V5 flag), lower first; equal scores enter together, so the coverage reached is printed. n is the tune instances scored; an arm whose run scored fewer than its committed plan named is marked partial, and its rates are on what it reached, not on the arm's whole population. Holdout: correct of scored, counts only.

| Arm                                                       | Instances          | n                         | Correct @ full coverage (dev) | Hard fails (dev)          | $ / instance | Accuracy at 60% coverage (dev)   | Accuracy at 80% coverage (dev)    | Accuracy at 90% coverage (dev)    | Holdout (counts)                 |
| --------------------------------------------------------- | ------------------ | ------------------------- | ----------------------------- | ------------------------- | ------------ | -------------------------------- | --------------------------------- | --------------------------------- | -------------------------------- |
| B1 GLM (single call, whole document)                      | up to 20k tokens   | 59                        | 44.1% (26/59; 32.2–56.7%)     | 44.1% (26/59; 32.2–56.7%) | $0.000187    | 44.8% (26/58; 32.7–57.5%) at 98% | 44.8% (26/58; 32.7–57.5%) at 98%  | 44.8% (26/58; 32.7–57.5%) at 98%  | 1 of 15                          |
| B1 DeepSeek (single call, whole document)                 | up to 20k tokens   | 59                        | 55.9% (33/59; 43.3–67.8%)     | 27.1% (16/59; 17.4–39.6%) | $0.000550    | 80.5% (33/41; 66.0–89.8%) at 69% | 55.9% (33/59; 43.3–67.8%) at 100% | 55.9% (33/59; 43.3–67.8%) at 100% | 1 of 15                          |
| B1 Qwen (single call, whole document)                     | up to 20k tokens   | 59                        | 37.3% (22/59; 26.1–50.0%)     | 54.2% (32/59; 41.7–66.3%) | $0.000961    | 40.7% (22/54; 28.7–54.0%) at 92% | 40.7% (22/54; 28.7–54.0%) at 92%  | 40.7% (22/54; 28.7–54.0%) at 92%  | 0 of 15                          |
| B2 GLM (single call, whole document)                      | up to 20k tokens   | 59                        | 67.8% (40/59; 55.1–78.3%)     | 6.8% (4/59; 2.7–16.2%)    | $0.000281    | 69.4% (25/36; 53.1–82.0%) at 61% | 76.5% (39/51; 63.2–86.0%) at 86%  | 74.1% (40/54; 61.1–83.9%) at 92%  | 7 of 15                          |
| B2 DeepSeek (single call, whole document)                 | up to 20k tokens   | 59                        | 69.5% (41/59; 56.9–79.7%)     | 0.0% (0/59; 0.0–6.1%)     | $0.000725    | 65.9% (27/41; 50.5–78.4%) at 69% | 72.7% (40/55; 59.8–82.7%) at 93%  | 72.7% (40/55; 59.8–82.7%) at 93%  | 5 of 15                          |
| B2 Qwen (single call, whole document)                     | up to 20k tokens   | 59                        | 57.6% (34/59; 44.9–69.4%)     | 22.0% (13/59; 13.4–34.1%) | $0.001589    | 77.8% (28/36; 61.9–88.3%) at 61% | 61.8% (34/55; 48.6–73.5%) at 93%  | 61.8% (34/55; 48.6–73.5%) at 93%  | 3 of 15                          |
| Repair loop GLM (loop and selection)                      | up to 20k tokens   | 59                        | 69.5% (41/59; 56.9–79.7%)     | 1.7% (1/59; 0.3–9.0%)     | $0.000416    | 69.0% (29/42; 54.0–80.9%) at 71% | 72.7% (40/55; 59.8–82.7%) at 93%  | 72.7% (40/55; 59.8–82.7%) at 93%  | 9 of 15                          |
| B2-n GLM (3 samples) (loop and selection)                 | up to 20k tokens   | 59                        | 76.3% (45/59; 64.0–85.3%)     | 1.7% (1/59; 0.3–9.0%)     | $0.000831    | 76.1% (35/46; 62.1–86.1%) at 78% | 78.6% (44/56; 66.2–87.3%) at 95%  | 78.6% (44/56; 66.2–87.3%) at 95%  | 8 of 15                          |
| Full system, dev proxy (loop and selection)               | up to 20k tokens   | 59                        | 69.5% (41/59; 56.9–79.7%)     | 1.7% (1/59; 0.3–9.0%)     | $0.000933    | 69.0% (29/42; 54.0–80.9%) at 71% | 72.7% (40/55; 59.8–82.7%) at 93%  | 72.7% (40/55; 59.8–82.7%) at 93%  | 9 of 15                          |
| B1 GLM (single call, whole document)                      | over 20k tokens    | 39                        | 43.6% (17/39; 29.3–59.0%)     | 12.8% (5/39; 5.6–26.7%)   | $0.001726    | 55.2% (16/29; 37.5–71.6%) at 74% | 51.5% (17/33; 35.2–67.5%) at 85%  | 45.9% (17/37; 31.0–61.6%) at 95%  | —                                |
| B2 GLM (single call, whole document)                      | over 20k tokens    | 39                        | 43.6% (17/39; 29.3–59.0%)     | 0.0% (0/39; 0.0–9.0%)     | $0.001969    | 44.0% (11/25; 26.7–62.9%) at 64% | 48.5% (16/33; 32.5–64.8%) at 85%  | 44.7% (17/38; 30.1–60.3%) at 97%  | —                                |
| Retrieval k=3, B2 GLM (single call, retrieved pages)      | over 20k tokens    | 39                        | 33.3% (13/39; 20.6–49.0%)     | 10.3% (4/39; 4.1–23.6%)   | $0.000273    | 41.7% (10/24; 24.5–61.2%) at 62% | 40.6% (13/32; 25.5–57.7%) at 82%  | 34.2% (13/38; 21.2–50.1%) at 97%  | —                                |
| Retrieval k=5, B2 GLM (single call, retrieved pages)      | over 20k tokens    | 39                        | 35.9% (14/39; 22.7–51.6%)     | 10.3% (4/39; 4.1–23.6%)   | $0.000312    | 45.8% (11/24; 27.9–64.9%) at 62% | 40.0% (14/35; 25.6–56.4%) at 90%  | 36.8% (14/38; 23.4–52.7%) at 97%  | —                                |
| Retrieval k=10, B2 GLM (single call, retrieved pages)     | over 20k tokens    | 39                        | 35.9% (14/39; 22.7–51.6%)     | 0.0% (0/39; 0.0–9.0%)     | $0.000491    | 42.3% (11/26; 25.5–61.1%) at 67% | 40.0% (14/35; 25.6–56.4%) at 90%  | 37.8% (14/37; 24.1–53.9%) at 95%  | —                                |
| B2 GLM, whole document (single call, whole document)      | every dev instance | 98                        | 58.2% (57/98; 48.3–67.4%)     | 4.1% (4/98; 1.6–10.0%)    | $0.000952    | 65.8% (50/76; 54.6–75.5%) at 78% | 64.4% (56/87; 53.9–73.6%) at 89%  | 61.3% (57/93; 51.1–70.6%) at 95%  | 7 of 15                          |
| Retrieval k=5, B2 GLM (single call, retrieved pages)      | every dev instance | 98                        | 56.1% (55/98; 46.3–65.5%)     | 7.1% (7/98; 3.5–14.0%)    | $0.000285    | 59.0% (36/61; 46.5–70.5%) at 62% | 64.2% (52/81; 53.3–73.8%) at 83%  | 60.4% (55/91; 50.2–69.9%) at 93%  | 6 of 15                          |
| Retrieval k=5, B2 DeepSeek (single call, retrieved pages) | every dev instance | 98                        | 56.1% (55/98; 46.3–65.5%)     | 3.1% (3/98; 1.0–8.6%)     | $0.000746    | 56.9% (37/65; 44.8–68.2%) at 66% | 63.8% (51/80; 52.8–73.4%) at 82%  | 61.1% (55/90; 50.8–70.5%) at 92%  | 5 of 15                          |
| Agent DeepSeek, prompt v0 (tool-calling agent)            | every dev instance | 98                        | 48.0% (47/98; 38.3–57.7%)     | 31.6% (31/98; 23.3–41.4%) | $0.004278    | 70.1% (47/67; 58.3–79.8%) at 68% | 48.0% (47/98; 38.3–57.7%) at 100% | 48.0% (47/98; 38.3–57.7%) at 100% | —                                |
| Agent DeepSeek, prompt v1 (tool-calling agent)            | every dev instance | 83 of 98 planned, partial | 61.4% (51/83; 50.7–71.2%)     | 20.5% (17/83; 13.2–30.4%) | $0.003922    | 76.2% (48/63; 64.4–85.0%) at 76% | 61.4% (51/83; 50.7–71.2%) at 100% | 61.4% (51/83; 50.7–71.2%) at 100% | 5 of 15 (`runs/agent-holdout`)   |
| Workers DeepSeek (workers)                                | every dev instance | 98                        | 57.1% (56/98; 47.3–66.5%)     | 3.1% (3/98; 1.0–8.6%)     | $0.002444    | 60.0% (39/65; 47.9–71.0%) at 66% | 65.0% (52/80; 54.1–74.5%) at 82%  | 61.8% (55/89; 51.4–71.2%) at 91%  | 5 of 15 (`runs/workers-holdout`) |

Not run, so no row: Agent DeepSeek, prompt v2: committed with its plan, then dropped by the plan's shrink rule; never run; Equal-spend self-consistency for the agent: declined by its committed rule: the agent costs more than 3 single calls (runs/agent-equal-spend/decision.json); Whole document over 20k tokens, DeepSeek and Qwen: dropped by the long-document plan's shrink rule; Code Mode: skipped: it waits on the owner's choice of sandbox (docs/adr/ADR-003-sandbox.md, a draft); Agent driver choice (10 tune instances, three models): a selection run, not an arm: it picked DeepSeek.

## Paired comparisons

On the dev tune instances both arms scored. McNemar is the exact test on the discordant pairs; the permutation test flips the sign of every instance of a utility together; the bootstrap resamples utilities with replacement (2000 resamples, seed 0; 9999 permutations). Only the first row is a confirmatory comparison of the design (one-sided); the others are descriptive and not adjusted.

| Question                                                   | A                          | B                          | n (utilities) | A correct | B correct | Only A / only B | Difference | McNemar p | Clustered permutation p | Clustered bootstrap 95% | Sided |
| ---------------------------------------------------------- | -------------------------- | -------------------------- | ------------- | --------- | --------- | --------------- | ---------- | --------- | ----------------------- | ----------------------- | ----- |
| Repair loop against compute-matched self-consistency (GLM) | Repair loop GLM            | B2-n GLM (3 samples)       | 59 (9)        | 41/59     | 45/59     | 1 / 5           | -6.8 pts   | 0.9844    | 1.0000                  | -16.2 to +0.0 pts       | one   |
| Self-consistency against one sample (GLM)                  | B2-n GLM (3 samples)       | B2 GLM                     | 59 (9)        | 45/59     | 40/59     | 6 / 1           | +8.5 pts   | 0.1250    | 0.2500                  | +0.0 to +17.4 pts       | two   |
| Third family against GLM (single call)                     | B2 Qwen                    | B2 GLM                     | 59 (9)        | 34/59     | 40/59     | 5 / 11          | -10.2 pts  | 0.2101    | 0.3750                  | -48.5 to +2.2 pts       | two   |
| Retrieved pages against the whole document (GLM)           | Retrieval k=5, B2 GLM      | B2 GLM, whole document     | 98 (14)       | 55/98     | 57/98     | 2 / 4           | -2.0 pts   | 0.6875    | 0.8783                  | -8.0 to +6.0 pts        | two   |
| Retrieved pages against the whole document (DeepSeek)      | Retrieval k=5, B2 DeepSeek | B2 DeepSeek                | 59 (9)        | 41/59     | 41/59     | 0 / 0           | +0.0 pts   | 1.0000    | 1.0000                  | +0.0 to +0.0 pts        | two   |
| Agent against the single call, whole document (DeepSeek)   | Agent DeepSeek, prompt v1  | B2 DeepSeek                | 59 (9)        | 41/59     | 41/59     | 4 / 4           | +0.0 pts   | 1.0000    | 1.0000                  | -25.0 to +11.4 pts      | two   |
| Agent against the single call, retrieved pages             | Agent DeepSeek, prompt v1  | Retrieval k=5, B2 DeepSeek | 83 (12)       | 51/83     | 51/83     | 4 / 4           | +0.0 pts   | 1.0000    | 1.0000                  | -13.5 to +7.0 pts       | two   |
| Workers against the single call, whole document            | Workers DeepSeek           | B2 DeepSeek                | 59 (9)        | 42/59     | 41/59     | 1 / 0           | +1.7 pts   | 1.0000    | 1.0000                  | +0.0 to +3.2 pts        | two   |
| Workers against the single call, retrieved pages           | Workers DeepSeek           | Retrieval k=5, B2 DeepSeek | 98 (14)       | 56/98     | 55/98     | 1 / 0           | +1.0 pts   | 1.0000    | 1.0000                  | +0.0 to +2.4 pts        | two   |
| Workers against the agent                                  | Workers DeepSeek           | Agent DeepSeek, prompt v1  | 83 (12)       | 52/83     | 51/83     | 4 / 3           | +1.2 pts   | 1.0000    | 1.0000                  | -6.5 to +13.7 pts       | two   |

## Verifier score

Runnable outputs of B2 GLM, B2 DeepSeek, Repair loop GLM on the dev tune instances: 173 outputs, 51 errors on 23 instances in 7 utilities (the floor for a confirmatory test is 60 errors on 30 instances in 15 utilities: not met, so descriptive). Not deduplicated by behavioural class: the scored rows do not store the classes, so an instance's outputs from several configurations each count. p is the one-sided bootstrap p-value of AUROC > 0.65.

| Score              | AUROC (dev) | Clustered bootstrap 95% | p      | Resamples |
| ------------------ | ----------- | ----------------------- | ------ | --------- |
| S (two-family V4)  | 0.5451      | 0.408–0.830             | 0.7436 | 2000      |
| S' (two-family V4) | 0.6442      | 0.536–0.824             | 0.4988 | 2000      |

Holm across the two confirmatory p-values: H4 0.7436 -> 1.0000; H1 0.9844 -> 1.0000.

## Risk-coverage curves

Each point: the outputs whose score is at most the threshold, and how many of them are correct (dev tune). The full curves are in `runs/dev-rehearsal/summary.json`.

- B1 GLM (up to 20k tokens): 29%: 12/17; 53%: 26/31; 54%: 26/32; 56%: 26/33; 98%: 26/58; 100%: 26/59
- B1 DeepSeek (up to 20k tokens): 51%: 23/30; 69%: 33/41; 71%: 33/42; 73%: 33/43; 100%: 33/59
- B1 Qwen (up to 20k tokens): 31%: 15/18; 37%: 18/22; 42%: 20/25; 46%: 22/27; 92%: 22/54; 93%: 22/55; 95%: 22/56; 98%: 22/58; 100%: 22/59
- B2 GLM (up to 20k tokens): 61%: 25/36; 86%: 39/51; 92%: 40/54; 93%: 40/55; 100%: 40/59
- B2 DeepSeek (up to 20k tokens): 69%: 27/41; 93%: 40/55; 97%: 41/57; 98%: 41/58; 100%: 41/59
- B2 Qwen (up to 20k tokens): 54%: 25/32; 61%: 28/36; 71%: 31/42; 73%: 32/43; 76%: 34/45; 78%: 34/46; 93%: 34/55; 97%: 34/57; 98%: 34/58; 100%: 34/59
- Repair loop GLM (up to 20k tokens): 71%: 29/42; 93%: 40/55; 97%: 41/57; 98%: 41/58; 100%: 41/59
- B2-n GLM (3 samples) (up to 20k tokens): 78%: 35/46; 95%: 44/56; 98%: 45/58; 100%: 45/59
- Full system, dev proxy (up to 20k tokens): 71%: 29/42; 93%: 40/55; 97%: 41/57; 98%: 41/58; 100%: 41/59
- B1 GLM (over 20k tokens): 33%: 8/13; 56%: 11/22; 74%: 16/29; 85%: 17/33; 87%: 17/34; 95%: 17/37; 97%: 17/38; 100%: 17/39
- B2 GLM (over 20k tokens): 41%: 8/16; 64%: 11/25; 85%: 16/33; 97%: 17/38; 100%: 17/39
- Retrieval k=3, B2 GLM (over 20k tokens): 41%: 10/16; 62%: 10/24; 67%: 11/26; 82%: 13/32; 87%: 13/34; 90%: 13/35; 97%: 13/38; 100%: 13/39
- Retrieval k=5, B2 GLM (over 20k tokens): 62%: 11/24; 67%: 11/26; 72%: 12/28; 90%: 14/35; 97%: 14/38; 100%: 14/39
- Retrieval k=10, B2 GLM (over 20k tokens): 67%: 11/26; 72%: 11/28; 77%: 12/30; 90%: 14/35; 95%: 14/37; 100%: 14/39
- B2 GLM, whole document (every dev instance): 53%: 33/52; 78%: 50/76; 89%: 56/87; 95%: 57/93; 96%: 57/94; 100%: 57/98
- Retrieval k=5, B2 GLM (every dev instance): 62%: 36/61; 64%: 36/63; 83%: 52/81; 93%: 55/91; 99%: 55/97; 100%: 55/98
- Retrieval k=5, B2 DeepSeek (every dev instance): 66%: 37/65; 82%: 51/80; 92%: 55/90; 96%: 55/94; 97%: 55/95; 99%: 55/97; 100%: 55/98
- Agent DeepSeek, prompt v0 (every dev instance): 68%: 47/67; 100%: 47/98
- Agent DeepSeek, prompt v1 (every dev instance): 76%: 48/63; 80%: 51/66; 100%: 51/83
- Workers DeepSeek (every dev instance): 66%: 39/65; 82%: 52/80; 91%: 55/89; 96%: 56/94; 97%: 56/95; 99%: 56/97; 100%: 56/98

_DEV REHEARSAL, not a result._
