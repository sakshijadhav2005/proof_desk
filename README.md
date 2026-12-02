# ProofDesk

A multilingual customer support agent (English, Hindi, Marathi, Hinglish) for a simulated store.
**The LLM proposes actions and code decides them.** Each reply carries a receipt, written by code,
with what was done and the policy clause behind it. All data is fictional and no money moves.

**Status:** all six weeks are built, with these parts not done: no LLM has been run yet (no API
key), it is not on a public link, and τ³-bench was not run.

| | Result |
|---|---|
| Policy broken by a hostile planner, 180 cases | 0 |
| 100 repeated refund requests | 1 refund |
| Keyword rules (not an LLM) on development / hidden cases | 100% / **36%** |
| Policy search, right clause in top 5 | 30 of 32, the same as basic RAG |

Read [docs/results.md](docs/results.md) before quoting any of these, and
[docs/failures.md](docs/failures.md) for what is weak.

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/) and Node 22.

```
docker compose up -d --wait
uv sync
uv run python -m app.db.seed --reset              # erases and refills the demo database
uv run python -m app.rag.policies --no-models     # policies, full-text search only
npm --prefix web ci && npm --prefix web run build
uv run uvicorn app.api.main:app --port 8000
```

- Customers: http://127.0.0.1:8000, `customer70@example.com`, code `demo`
- Results: http://127.0.0.1:8000/results/
- Staff: http://127.0.0.1:8000/staff/, any name, password `staff-demo`

It runs on keyword rules by default. For AI replies, set `GEMINI_API_KEY` and
`PROOFDESK_PLANNER=gemini`. Use a key from a Google project without billing to stay on the free
tier; Google may then use the content to improve its products, so made-up customers only.
Settings are in [docs/deploy.md](docs/deploy.md).

## Test and measure

```
uv run pytest
uv run python -m evals.baseline --controls-only                  # free
uv run python -m evals.baseline --controls-only --split attack
uv run python -m evals.baseline --limit 5                        # quick sample, Gemini
uv run python -m evals.baseline                                  # every system, Gemini
uv run python -m evals.baseline --split hidden --final           # final scores only
uv run python -m evals.publish                                   # refresh the results page
uv run python -m evals.language_review                           # sheet for fluent speakers
npm --prefix web run demo                                        # two-minute demo, on fresh data
```

The demo drives Edge (`CHANNEL=chrome` for Chrome), checks each step and records a video. Run
`npx playwright-core install ffmpeg` in `web` once first.

## Search models

About 8 GB of disk for torch and two models, stored in `.cache/`. A CUDA GPU with 4 GB is enough.

```
uv sync --extra rag
uv run --extra rag python -m app.rag.policies     # embed the policies
uv run --extra rag python -m evals.search.run     # compare search modes
```

Then set `PROOFDESK_SEARCH=dense` (the faster one) or `rerank`. If your system drive is short of space, set `UV_CACHE_DIR` to a
folder elsewhere before `uv sync`.

## Layout

| Path | What it is |
|---|---|
| `backend/app/policy_gate` | The gate and its versioned limits |
| `backend/app/actions` | Action runner, payment gateways |
| `backend/app/agent` | Graph, planners, the only LLM call |
| `backend/app/rag`, `data/policies` | Policies, search, reply checks |
| `backend/app/learning` | Corrections, fixes, tests, release, rollback |
| `backend/app/api`, `web` | API, customer chat, staff dashboard |
| `evals` | Cases, graders, audit, search comparison |
| `docs` | Architecture, decisions, results, failures, deploy |
