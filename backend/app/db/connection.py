import os
from pathlib import Path

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row

DEFAULT_DSN = "postgresql://proofdesk:proofdesk@127.0.0.1:5440/proofdesk"
SCHEMA = Path(__file__).with_name("schema.sql")


def dsn(dbname: str | None = None) -> str:
    base = os.environ.get("PROOFDESK_DSN", DEFAULT_DSN)
    return make_conninfo(base, dbname=dbname) if dbname else base


def connect(dbname: str | None = None, *, autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(
        dsn(dbname), row_factory=dict_row, autocommit=autocommit, connect_timeout=5
    )


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
