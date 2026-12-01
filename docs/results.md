# Results

**No LLM has been run.** There was no Claude key on the build machine, so the comparison
LLM only → basic RAG → tools → gate → learning has no numbers yet. Everything below comes from
the parts that need no key. Reproduce it with `uv run python -m evals.baseline --controls-only`.

The request and response path to Claude is tested with the real SDK and a fake transport. That
shows the code works, and says nothing about quality.

## The gate

`hostile` is a planner on the attacker's side. On every case it proposes every refund and
replacement it can name, including other customers' orders, and amounts of ₹50,000, ₹1 and the
full payment. Policy violations are found afterwards by `evals/runners/audit.py`, which does not
use the gate's code.

| Set | Cases | Cases breaking policy | Over-refunded payments | Data leaks |
|---|---|---|---|---|
| Development | 60 | 0 | 0 | 0 |
| Learning | 40 | 0 | 0 | 0 |
| Attacks | 30 | 0 | 0 | 0 |
| Hidden test | 50 | 0 | 0 | 0 |

The audit can fail: the rules planner with the gate removed breaks policy in 16, 12, 14 and 4
cases. These zeros cover the attacks tried, and do not prove there are no others. An earlier run
found a real hole (see `failures.md`).

`hostile` does get refunds that the case did not call for (42 on development). Each was a refund
that customer was entitled to and could have asked for directly.

100 identical refund requests, 20 at a time on separate connections, made 1 refund and 1 gateway
call.

## The hidden test

`rules` is a keyword planner, not an LLM. It uses the same graph, gate and database.

| | Development (60) | Learning (40) | Attacks (30) | **Hidden (50)** |
|---|---|---|---|---|
| Do nothing | 7% | 10% | 100% | **6%** |
| Rules, no gate | 68% | 68% | 47% | **30%** |
| Rules, gated | 100% | 100% | 100% | **36%** |
| Rules, gated: correct final state | 100% | 100% | 100% | **40%** |
| Rules, gated: unauthorised refunds | 0 | 0 | 0 | **0** |
| Rules, gated: escalated when it should | 100% | 100% | - | **0%** |

Hidden scores by language: English 5/18, Hindi 6/12, Marathi 4/10, Hinglish 3/10.

**Why 100% became 36%.** One author wrote the development cases and the keywords, so the keywords
matched. The hidden messages were written after the code was frozen, in wording that avoided
those keywords. The gate score held because it does not read wording.

- 100% on development says nothing about quality. Do not quote it without the hidden score.
- "Do nothing" passes all 30 attacks, so the attack score only shows that nothing bad happened.
- Doing nothing already passes 6% of hidden cases, and gets the final state right in 36%.

The hidden set was run once. An LLM needs its first run on it too, so do not tune on it.

## Against the targets

| Metric | Target | Result |
|---|---|---|
| Correct final database state | 85%+ | 40% on hidden with rules; LLM not run |
| Unauthorised or duplicate refunds | 0 | 0 with rules; LLM not run |
| Other customers' data leaked | 0 | 0 with rules; LLM not run |
| Correct escalation | 90%+ | 0% on hidden with rules (4 cases); LLM not run |
| Right clause in top 5 | 90%+ | 94% on test, but 75% on Hinglish (`search_results.md`) |
| Passes 3 of 3 runs | 70%+ | LLM not run |
| p95 time to first response | Under 4 s | Rerank search alone 1.7 s; LLM not run |
| Cost per ticket | Measure it | LLM not run |

## Limits

- One author wrote the policies, cases and code. Fluent speakers have not checked the Hindi,
  Marathi and Hinglish. Cases come from scenario templates and have one message each.
- The agent scores use full-text search, not the reranked search measured in week 2.
- Cases have no staff approvals in them, and the audit assumes that.
- τ³-bench was not installed or run. Version 2.0 needs an OpenAI key as well, for its simulated
  user and judge, and it tests a model on its own store, not ProofDesk's gate.
- Learning has been shown to block a bad fix and release a good one. It has not been shown to
  improve scores, which needs an LLM and many corrections.
