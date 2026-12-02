# Deploy

Not deployed yet: a public link needs a hosting account. The image has been built and run locally
against an empty database.

## On any Docker host

```
export PROOFDESK_CUSTOMER_CODE=...      # visitors need this to sign in
export PROOFDESK_STAFF_PASSWORD=...     # 12 or more characters
docker compose -f docker-compose.yml -f docker-compose.app.yml up -d --build --wait
```

This serves http://127.0.0.1:8080, and staff at `/staff/`. Put an HTTPS proxy in front, then set
`PROOFDESK_ENV=production` (secure cookies) and `TRUSTED_PROXY` to the proxy's address, or every
visitor shares one login rate limit. Change the Postgres password in `docker-compose.yml` first.

## Managed hosting (Render, Railway, Fly and similar)

- Web service from `Dockerfile`; it reads `PORT`.
- Postgres 16 with the `vector` and `btree_gist` extensions, in `PROOFDESK_DSN`. The database user
  must be able to create databases, because the learning tests use temporary copies.
- WebSockets must be allowed.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `PROOFDESK_PLANNER` | `rules` | `gemini` uses `GEMINI_API_KEY`; `claude` uses `ANTHROPIC_API_KEY`, paid |
| `PROOFDESK_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Any Gemini text model |
| `PROOFDESK_SEARCH` | `fulltext` | `dense` and `rerank` need the `rag` extra, which this image leaves out, and the policies loaded with embeddings |
| `PROOFDESK_DAILY_USD` | `2` | LLM spend per day at list prices, then chats go to staff. Unknown model prices are not counted |
| `PROOFDESK_ORIGINS` | empty | Other site origins allowed, comma separated |
| `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET` | empty | Test keys only. The seeded payments do not exist in Razorpay, so refunds on them are rejected |
| `RAZORPAY_WEBHOOK_SECRET` | empty | Webhooks are refused without it |

Webhook URL: `/api/webhooks/razorpay`, events `refund.processed` and `refund.failed`.

The demo data is frozen at 15 June 2026. To reset it, drop the database and restart.
