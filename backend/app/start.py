"""Container entry point: create and fill the demo database if it is empty, then serve."""

import os

import uvicorn

from app.db.connection import apply_schema, connect
from app.db.seed import seed
from app.rag.policies import ingest, load_policies


def prepare() -> None:
    embedder = None
    if os.environ.get("PROOFDESK_SEARCH") in ("dense", "rerank"):
        from app.rag.models import BgeEmbedder

        embedder = BgeEmbedder()
    with connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(7)")  # two containers must not both seed
        if conn.execute("SELECT to_regclass('public.orders') AS t").fetchone()["t"] is None:
            apply_schema(conn)
            seed(conn)
            ingest(conn, load_policies(), embedder)


if __name__ == "__main__":
    prepare()
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")),
                proxy_headers=True,
                forwarded_allow_ips=os.environ.get("TRUSTED_PROXY", "127.0.0.1"))
