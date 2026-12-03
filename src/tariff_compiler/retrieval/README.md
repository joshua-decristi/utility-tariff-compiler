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
- `commands.py`: real-data wiring, dev only, checked before any document loads: `utc retrieval-recall` ->
  `runs/dev-retrieval/recall.json` (counts and rates; holdout as totals).

## Public interface

`index.PageIndex(pages)` with `.score`, `.rank`, `.top`; `index.tokens`; `index.VERSION`, `K1`, `B`;
`query.query_terms`, `query.select_pages`, `query.settings`, `query.GENERIC_TERMS`, `query.DESCRIPTOR_FIELDS`;
`recall.answer_pages`, `recall.measure`, `recall.summarize`, `recall.K_GRID`; `commands.retrieval_recall`.

## What it does not do

- No embeddings and no model call: the ranking is a function of the page text and the query alone.
- The answer key (the URDB record and anything derived from it) never shapes a query or a page choice.
- Nothing is written to disk: an index is built in memory from the extracted pages each time it is needed.
