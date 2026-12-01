"""Load policy files and put them in the database, split by clause.

    uv run --extra rag python -m app.rag.policies     # (re)load the demo database
"""

import argparse
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg
import yaml

from app.db.connection import connect
from app.rag.models import Embedder

POLICY_DIR = Path(__file__).resolve().parents[3] / "data" / "policies"
_CLAUSE = re.compile(r"^## ([A-Z]{3}-\d+) (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Clause:
    clause_id: str
    heading: str
    body: str


@dataclass(frozen=True)
class Policy:
    key: str
    version: int
    title: str
    valid_from: date
    valid_to: date | None  # exclusive
    clauses: tuple[Clause, ...]


def parse(text: str) -> Policy:
    _, front, body = text.split("---\n", 2)
    meta = yaml.safe_load(front)
    parts = _CLAUSE.split(body)
    if parts[0].strip() or len(parts) < 4:
        raise ValueError(f"{meta['key']}: every line must belong to a '## ABC-1 Heading' clause")
    clauses = tuple(Clause(parts[i], parts[i + 1].strip(), " ".join(parts[i + 2].split()))
                    for i in range(1, len(parts), 3))
    if any(not c.body for c in clauses):
        raise ValueError(f"{meta['key']}: empty clause")
    return Policy(clauses=clauses, **meta)


def load_policies(folder: Path = POLICY_DIR) -> list[Policy]:
    policies = [parse(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.md"))]
    owner: dict[str, str] = {}
    for p in policies:
        for c in p.clauses:
            # Versions of one policy share clause ids; two policies never do.
            if owner.setdefault(c.clause_id, p.key) != p.key:
                raise ValueError(f"clause {c.clause_id} is in two policies")
    return policies


def document(title: str, heading: str, body: str) -> str:
    return f"{title}. {heading}. {body}"


def ingest(conn: psycopg.Connection, policies: list[Policy], embedder: Embedder | None) -> int:
    """Replace all policies. Overlapping versions are rejected by the database.

    Without an embedder only full-text search works."""
    flat = [(p, c) for p in policies for c in p.clauses]
    vectors = ([None] * len(flat) if embedder is None else
               [str(v) for v in
                embedder.embed([document(p.title, c.heading, c.body) for p, c in flat])])
    with conn.transaction():
        conn.execute("DELETE FROM policy_chunks")
        conn.execute("DELETE FROM policy_versions")
        ids = {}
        for p in policies:
            ids[p.key, p.version] = conn.execute(
                """INSERT INTO policy_versions (policy_key, version, title, valid_from, valid_to)
                   VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                (p.key, p.version, p.title, p.valid_from, p.valid_to)).fetchone()["id"]
        for (p, c), vector in zip(flat, vectors, strict=True):
            conn.execute(
                """INSERT INTO policy_chunks
                     (policy_version_id, clause_id, heading, body, embedding)
                   VALUES (%s, %s, %s, %s, %s::vector)""",
                (ids[p.key, p.version], c.clause_id, c.heading, c.body, vector))
    return len(flat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-models", action="store_true", help="full-text search only")
    embedder = None
    if not ap.parse_args().no_models:
        from app.rag.models import BgeEmbedder

        embedder = BgeEmbedder()
    with connect() as conn:
        print(f"{ingest(conn, load_policies(), embedder)} clauses loaded")


if __name__ == "__main__":
    main()
