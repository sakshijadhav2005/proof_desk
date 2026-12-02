# Policy search results (week 2)

Reproduce with `uv run --extra rag python -m evals.search.run`, adding `--test` for the test
split. Per-query output is written to `evals/reports/`, which git ignores.

## Result

**The full pipeline did not beat basic RAG at finding the right clause in the top 5: both got
30 of 32 on the test split.** Two other things did improve:

- **Right version.** Basic RAG put an outdated version of the right clause in the top 5 for
  9 of 32 questions, and ranked one first for 7. Filtering by date first makes that impossible.
- **Right clause first.** 27 of 32 against 20, but most of that is the date filter: dense
  search with the filter alone also gets 27.

So the date filter earns its place. On this data, full-text fusion and reranking do not.

## Scores

"Basic" is BGE-M3 dense search over every policy version. The others filter by date first.
"Full-text" is Postgres `ts_rank_cd`, which is not BM25. "Hybrid" fuses full-text and dense with
RRF. "Rerank" adds bge-reranker-v2-m3 and is what the app uses.

Test split, 32 answerable questions, run once after every setting was fixed:

| | Basic | Full-text | Dense | Hybrid | Rerank |
|---|---|---|---|---|---|
| Right clause in top 5 | 30 | 17 | 31 | 30 | 30 |
| Right clause first | 20 | 9 | 27 | 24 | 27 |
| Old version in top 5 | 9 | 0 | 0 | 0 | 0 |
| MRR@5 | 0.78 | 0.38 | 0.89 | 0.84 | 0.89 |
| p95 seconds | 0.14 | 0.01 | 0.13 | 0.16 | 1.73 |

Dev split, 32 answerable questions, used for choosing settings:

| | Basic | Full-text | Dense | Hybrid | Rerank |
|---|---|---|---|---|---|
| Right clause in top 5 | 28 | 18 | 28 | 27 | 31 |
| Right clause first | 17 | 14 | 22 | 20 | 24 |
| Old version in top 5 | 14 | 0 | 0 | 0 | 0 |
| MRR@5 | 0.67 | 0.48 | 0.77 | 0.71 | 0.84 |
| p95 seconds | 0.07 | 0.00 | 0.10 | 0.12 | 1.68 |

Reranking's lead on dev (31 against 28) was not there on test (30 against 30).

Paired against basic on test, rerank won 1 question and lost 1 in the top 5 (p = 1.00), and won
9 and lost 2 for first place (p = 0.07). Dense with the date filter won 7 and lost 0 for first
place (p = 0.02).

## By group: right clause in top 5, test split

| | Basic | Full-text | Dense | Hybrid | Rerank |
|---|---|---|---|---|---|
| English (8) | 8 | 6 | 8 | 7 | 8 |
| Hindi (8) | 8 | 2 | 8 | 8 | 8 |
| Marathi (8) | 8 | 2 | 8 | 8 | 8 |
| **Hinglish (8)** | **6** | **7** | **7** | **7** | **6** |
| Dated today (24) | 23 | 13 | 24 | 22 | 23 |
| Dated earlier (8) | 7 | 4 | 7 | 8 | 7 |

Hinglish is the weakest language, as expected: both rerank misses on test and the only one on
dev are Hinglish. The 90% target is met overall (94%) but not for Hinglish (75%).

Why hybrid does not help: full-text alone finds about half the clauses, because policies are in
English and it depends on a small synonym list for the rest. Fusing it gives that weaker ranking
an equal vote.

## Settings chosen on dev

- **Rerank 15 candidates.** 20 gave the same scores at 2.2 s. 10 (1.3 s) lost a clause and 8 lost
  three.
- **Escalate below 0.00007.** Sits in the gap between the two groups on dev, where it kept 32 of
  32 answerable questions and escalated 7 of 8 unanswerable ones.

**The cut-off did not hold up on test:** it kept 30 of 32 (both wrong escalations were Hinglish)
and escalated only 4 of 8. Scores for Hindi, Marathi and Hinglish sit close to zero whether or not
an answer exists, so no single cut-off works across languages. Treat it as a weak filter. It is
not a safety control; the policy gate in week 3 has to be.

## Latency

Reranking takes about 1.7 s at p95 on a GTX 1650, out of the 4 s budget for first response, before
any LLM call. Dense search takes 0.13 s.

## Limits

- Eight questions per language: one question is 12.5 points. Most differences are within noise.
- The same author wrote the policies and the questions, and fluent speakers have not checked the
  Hindi, Marathi and Hinglish. Real customer messages will be harder.
- The policies are fictional and few (95 clauses, 33 versions).
- This measures search only. Reply quality with and without RAG has not been measured, because
  the LLM baselines need an API key and have not been run.
- The reply check reads an amount only when it has a currency marker. A bare "500" is not caught.
- The test split has now been seen. Changes made because of it need new questions.

## Dense search as an app option

`PROOFDESK_SEARCH=dense` is dense search with the date filter, and leaves the reranker unloaded. Not
done yet, because the machine ran out of memory: choosing its "not sure" cut-off on dev
(`MIN_SIMILARITY` is 0.0, so it is off and dense never escalates for lack of a policy), and running
the `fresh` questions once. Until then the app default stays full-text.

## To try next, on dev with new test questions

1. Dense plus date filter without full-text or reranking: simpler and 13 times faster.
2. Hinglish: rewrite the query to English before search, and rerank the rewritten query.
3. A cut-off per language, or a different "is this answered?" check.
