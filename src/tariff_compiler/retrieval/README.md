# retrieval

Picks the pages of a tariff document most likely to hold the schedule asked for, so a prompt can send those pages
instead of the whole document.

## What it does

- `index.py`: keyword ranking (BM25) over one document's extracted pages. Fixed tokenizer (lowercase letter and digit
  runs, a short stopword list), fixed `K1` and `B`, ties broken by page number. Pages are numbered from 1.
- `query.py`: the query, built only from the target descriptor the prompt already shows (utility, sector, schedule
  name) and a fixed list of generic tariff words; `select_pages` gives the k best pages in page order.
- `recall.py`: the free measure ($0): recall of the answer key's schedule pages in the top k = 3, 5, 10, as totals by
  document length (pinned GT-R region pages that print one of the record's values; the key grades, never steers).
- `plans.py`: the paid plans the existing runner runs (`utc dev-run --plan`, `utc dev-score --plan`): GLM's retry
  baseline on the top k pages for k = 3, 5, 10 on the long tune instances; then the default k (most correct, ties
  to the smaller k) on every dev instance with GLM and DeepSeek, DeepSeek shrunk first, then k = 10 to 5.
- `oracle.py`: the oracle diagnostic's plans (the retry baseline given the answer key's pages; not a system): steps,
  rules, validator; reported by `utc dev-oracle-report`. `oracle_plans.py`: their writer, the only module outside
  the recall measure reading the answer key; the page lists go to git-ignored files the plans pin by sha256.
- `report.py`: each arm's rows by document length (its score's `by_length`, written by `utc dev-score --plan`)
  beside the whole-document baseline.
- `commands.py`: real-data wiring, dev only, checked before any document loads: `utc retrieval-recall` ->
  `runs/dev-retrieval/recall.json`; `utc plan-retrieval`; `utc plan-retrieval-default`; `utc plan-oracle`;
  `utc dev-retrieval-report` -> `docs/dev-retrieval.md` (both take `--out PATH`); `region_ambiguity` (key's flag).

## Public interface

`index.PageIndex(pages)` with `.score`, `.rank`, `.top`; `index.tokens`; `index.VERSION`, `K1`, `B`;
`query.query_terms`, `query.select_pages`, `query.settings`, `query.GENERIC_TERMS`, `query.DESCRIPTOR_FIELDS`,
`query.K_GRID`; `recall.answer_pages`, `recall.measure`, `recall.summarize`; `plans.Sources`,
`plans.build_k_plans`, `plans.build_default_plans`, `plans.choose_k`, `plans.validate_retrieval_plan`,
`plans.read_k_scores`; `oracle.STEPS`, `oracle.validate_oracle_plan`; `oracle_plans.build_oracle_plans`;
`report.whole_document`, `report.render`; `commands.*`.

## What it does not do

- No embeddings and no model call: the ranking is a function of the page text and the query alone.
- The answer key (the URDB record) never shapes a query or a retrieved page; only the oracle diagnostic gets its pages.
- Nothing is written to disk: an index is built in memory from the extracted pages each time it is needed.
- It sends nothing and spends nothing itself; runs go through the existing runner, its guard and its cache.
