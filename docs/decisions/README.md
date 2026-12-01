# Decisions that differ from the plan

| Plan | Built | Why |
|---|---|---|
| Redis | Rate limits in Postgres | One less service, and limits still hold across processes |
| Langfuse | `traces` table shown in the staff dashboard | Self-hosting Langfuse needs several more services. Nothing is exported |
| LLM "understand" step | Code | Refs are found by pattern. Saves one LLM call of the 4 s budget |
| Razorpay | Fake gateway by default; a Razorpay test-mode adapter that refuses live keys | No test keys here. The plan allows a fake gateway |
| τ³-bench subset | Not run | Needs Claude and OpenAI keys, and the plan cuts it first |
| 150 cases | 60 + 40 + 50, plus 30 attacks | As planned. 51 English, 35 Hindi, 30 Marathi, 34 Hinglish |

Added:

- **Receipts.** The result under each reply is written by code, so it is right even if the LLM's
  wording is not.
- **A rules planner.** It needs no key, so the demo and tests run the real gate. The interface says
  it is not an AI model.
- **A hostile planner and an independent audit.** A well-behaved planner proves nothing about the
  gate.
- **Return pickups** are a list for staff. There is no courier API.
- **Reranking stays on** in the search code, as planned, though it showed no gain on the test
  questions. The app defaults to full-text search so that it runs without models.
