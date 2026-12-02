# Architecture

**The LLM proposes and code decides.**

```
customer chat ──► FastAPI (session cookie, WebSocket)
                     │
   Agent graph   understand ─► gather ─► propose ─► act ─► reply
                    code        code       LLM      code    LLM, then checked by code
                                 │                   │
                  own records + policy search    POLICY GATE ─► allow │ approve │ deny │ evidence
                                                     │
                                               action runner ─► gateway (fake or Razorpay test)
                                                     │
                         action log, traces, staff dashboard, receipts
```

| Part | Where | Note |
|---|---|---|
| Read tools | `app/tools/read.py` | Customer id comes from the session |
| Gate | `app/policy_gate/gate.py` | Pure functions over facts |
| Runner | `app/actions/runner.py` | The only writer of refunds, replacements, approvals |
| Agent | `app/agent/graph.py` | LangGraph, five nodes |
| Planners | `app/agent/planner.py`, `offline.py` | Gemini or Claude, or keyword rules with no key |
| Search | `app/rag` | Date filter, full-text, BGE-M3, RRF, reranker |
| Learning | `app/learning` | Fix types cannot express a rule or limit |
| API | `app/api` | Sessions, limits, staff, webhooks |
| Web | `web/customer`, `web/staff` | React |

## How a double refund is prevented

1. The order and payment rows are locked before facts are read.
2. The same request finds the earlier refund or request and returns it.
3. `action_log.idempotency_key` and the pending-approval indexes are unique.
4. A database trigger refuses any refund above what the payment has left.
5. The refund is stored before the gateway is called, with its reference as the gateway's
   idempotency key. A timeout leaves it pending and it is retried with the same key.

## What each security rule looks like here

| Rule | Where |
|---|---|
| Untrusted text stays data | `planner.py` escapes `<`, so a message cannot close its tag |
| Webhook signature, repeats | `main.py`: HMAC over the raw body, unique event id, pending only |
| Masking | Before every LLM call and before traces |
| Limits | 10 messages a minute, 40 a conversation, 3 proposals a turn, daily spend |
| LLM failure | Order status is shown and the chat is handed to staff |
| Cross-site requests | SameSite=Strict cookie and an Origin check, WebSocket included |

## At 100 times the traffic

- A database connection per request: add a pool.
- A turn holds a worker thread while the LLM answers: make it asynchronous.
- Search models in the web process: move them to their own service.
- Learning tests run inside a web request: move them to a job queue.
- Row locks are per order, so they would not be the limit.
