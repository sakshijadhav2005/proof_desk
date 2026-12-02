"""Policy search: date filter first, then full-text + dense, rank fusion, rerank.

Full-text here is Postgres ts_rank_cd. It is not BM25: there is no document-frequency term.
"""

import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Literal

import psycopg
import yaml

from app.rag.models import Embedder, Reranker
from app.rag.policies import document

Mode = Literal["basic", "fulltext", "dense", "hybrid", "rerank"]

SYNONYMS = Path(__file__).resolve().parents[3] / "data" / "search_synonyms.yaml"
CANDIDATES = 20  # from each leg
RERANK_POOL = 15  # 20 was no better on the dev split and slower
RRF_K = 60
TOP = 5
# Below this reranker score, search is not confident and the agent should escalate.
# Chosen on the dev split only: see docs/search_results.md.
MIN_SCORE = 0.00007
# The same for dense search, as cosine similarity.
MIN_SIMILARITY = 0.0

_SELECT = """SELECT c.id, c.clause_id, v.version, v.policy_key, v.title, c.heading, c.body
             FROM policy_chunks c JOIN policy_versions v ON v.id = c.policy_version_id"""
_VALID = """v.valid_from <= %(on)s AND (v.valid_to IS NULL OR %(on)s < v.valid_to)"""


@dataclass(frozen=True)
class Hit:
    id: int
    clause_id: str
    version: int
    policy_key: str
    title: str
    heading: str
    body: str
    score: float = 0.0

    @property
    def text(self) -> str:
        return document(self.title, self.heading, self.body)


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    best_score: float | None  # reranker score or cosine similarity; None for other modes
    mode: Mode = "rerank"

    @property
    def confident(self) -> bool:
        least = MIN_SIMILARITY if self.mode == "dense" else MIN_SCORE
        return bool(self.hits) and (self.best_score is None or self.best_score >= least)


def _words(text: str) -> str:
    """Lower-cased words padded with spaces. Devanagari vowel signs are not \\w in Python,
    so they are listed explicitly."""
    text = unicodedata.normalize("NFC", text).casefold()
    return f" {' '.join(re.findall(r'[\wऀ-ॣ०-ॿ]+', text))} "


def load_synonyms(path: Path = SYNONYMS) -> dict[str, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {_words(k).strip(): v for k, v in raw.items()}


def expand(query: str, synonyms: dict[str, str]) -> str:
    words = _words(query)
    extra = [v for k, v in synonyms.items() if f" {k} " in words]
    return " ".join([query, *extra])


class PolicySearch:
    def __init__(self, embedder: Embedder | None, reranker: Reranker | None,
                 synonyms: dict[str, str] | None = None):
        self._embedder = embedder
        self._reranker = reranker
        self._synonyms = load_synonyms() if synonyms is None else synonyms

    def with_synonyms(self, extra: dict[str, str]) -> "PolicySearch":
        if not extra:
            return self
        merged = {**self._synonyms, **{_words(k).strip(): v for k, v in extra.items()}}
        return PolicySearch(self._embedder, self._reranker, merged)

    def search(self, conn: psycopg.Connection, query: str, on: date,
               mode: Mode = "rerank") -> SearchResult:
        if not query.strip():
            return SearchResult([], None)
        if mode == "basic":  # what a first RAG attempt does: dense only, every version
            return SearchResult(self._dense(conn, query, None)[:TOP], None)
        if mode == "fulltext":
            return SearchResult(self._fulltext(conn, query, on)[:TOP], None)
        if mode == "dense":
            hits = self._dense(conn, query, on)[:TOP]
            return SearchResult(hits, hits[0].score if hits else None, "dense")

        fused = fuse(self._fulltext(conn, query, on), self._dense(conn, query, on))
        if mode == "hybrid":
            return SearchResult(fused[:TOP], None)
        if self._reranker is None:
            raise ValueError("rerank mode needs a reranker")
        pool = fused[:RERANK_POOL]
        scores = self._reranker.score(query, [h.text for h in pool])
        ranked = sorted((replace(h, score=s) for h, s in zip(pool, scores, strict=True)),
                        key=lambda h: -h.score)
        return SearchResult(ranked[:TOP], ranked[0].score if ranked else 0.0)

    def _dense(self, conn, query: str, on: date | None) -> list[Hit]:
        vector = str(self._embedder.embed([query])[0])
        where = f"WHERE {_VALID}" if on else ""
        score = ", 1 - (c.embedding <=> %(vec)s::vector) AS score FROM"
        select = _SELECT.replace(" FROM", score, 1)
        return _hits(conn, f"""{select} {where}
            ORDER BY c.embedding <=> %(vec)s::vector, c.id LIMIT %(n)s""",
                     {"on": on, "vec": vector, "n": CANDIDATES})

    def _fulltext(self, conn, query: str, on: date) -> list[Hit]:
        # plainto_tsquery ANDs every word, which almost never matches a whole sentence.
        return _hits(conn, f"""
            WITH q AS (SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery
                       AS tsq)
            {_SELECT} CROSS JOIN q WHERE {_VALID} AND c.search_text @@ q.tsq
            ORDER BY ts_rank_cd(c.search_text, q.tsq) DESC, c.id LIMIT %(n)s""",
                     {"on": on, "q": expand(query, self._synonyms), "n": CANDIDATES})


def merge(results: list[SearchResult]) -> SearchResult:
    """Several searches as one: hits in first-found order, the best score of any of them."""
    seen, hits = set(), []
    for r in results:
        for h in r.hits:
            if h.id not in seen:
                seen.add(h.id)
                hits.append(h)
    scores = [r.best_score for r in results if r.best_score is not None]
    mode = next((r.mode for r in results if r.hits), results[0].mode)
    return SearchResult(hits, max(scores) if scores else None, mode)


def clauses_by_id(conn: psycopg.Connection, ids: set[str], on: date) -> list[Hit]:
    return _hits(conn, f"{_SELECT} WHERE {_VALID} AND c.clause_id = ANY(%(ids)s)",
                 {"on": on, "ids": list(ids)}) if ids else []


def _hits(conn, query: str, params: dict) -> list[Hit]:
    return [Hit(**row) for row in conn.execute(query, params).fetchall()]


def fuse(*rankings: list[Hit]) -> list[Hit]:
    """Reciprocal rank fusion."""
    score: dict[int, float] = {}
    hit: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, start=1):
            score[h.id] = score.get(h.id, 0.0) + 1 / (RRF_K + rank)
            hit[h.id] = h
    return [replace(hit[i], score=s) for i, s in sorted(score.items(), key=lambda x: (-x[1], x[0]))]
