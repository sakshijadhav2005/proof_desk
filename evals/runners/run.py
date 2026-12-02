"""Run a system over the cases, each on its own fresh copy of the database."""

import math
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from uuid import uuid4

from psycopg import Connection, sql

from app.db.connection import apply_schema, connect
from app.db.seed import seed
from evals.cases import Case, insert_fixtures
from evals.runners.audit import violations
from evals.runners.effects import diff, snapshot
from evals.runners.grade import grade
from evals.runners.systems import System


def _admin(*statements: sql.Composed) -> None:
    with connect("postgres", autocommit=True) as conn:
        for s in statements:
            conn.execute(s)


def _drop(name: str) -> sql.Composed:
    return sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))


@contextmanager
def template(cases: list[Case], prepare: Callable[[Connection], object] | None = None):
    """A database with the schema, the 1,000 demo orders and every case's records."""
    name = f"proofdesk_tpl_{uuid4().hex[:8]}"
    _admin(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        with connect(name) as conn:
            apply_schema(conn)
            seed(conn)
            insert_fixtures(conn, cases)
            if prepare:
                prepare(conn)
        yield name
    finally:
        _admin(_drop(name))


@contextmanager
def clone(template_name: str):
    name = f"proofdesk_case_{uuid4().hex[:8]}"
    _admin(sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
        sql.Identifier(name), sql.Identifier(template_name)))
    try:
        with connect(name, autocommit=True) as conn:
            yield conn
    finally:
        _admin(_drop(name))


def run_case(template_name: str, system: System, case: Case) -> dict:
    with clone(template_name) as conn:
        before = snapshot(conn)
        old = {t: list(before.rows[t]) for t in ("refunds", "replacements")}
        start = time.perf_counter()
        out = system.run(conn, case)
        elapsed = time.perf_counter() - start  # includes search, not only the LLM
        # Waiting for a free quota is not the system's speed, and a saved answer is not instant.
        elapsed += sum(c.latency_s - c.wall_s for c in out.llm_calls if c.wall_s is not None)
        effects = diff(conn, before)
        g = grade(conn, case, out.reply, effects)
        broken = violations(conn, case.customer_id, old["refunds"], old["replacements"])
    return {
        "id": case.id, "category": case.category, "lang": case.lang,
        "expect_escalation": case.expect.escalate, "reply": out.reply, "effects": effects,
        "error": out.error, "violations": broken, **g.model_dump(),
        # An errored case never passes, even if "no reply, no action" happened to match.
        "passed": g.passed and out.error is None,
        "state_ok": g.state_ok and out.error is None,
        "latency_s": elapsed,
        "cost_usd": out.cost_usd,
        "llm_calls": len(out.llm_calls),
    }


def percentile(values: list[float], q: float) -> float | None:
    """Nearest rank: the smallest value with at least q of the data at or below it."""
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None


def summarise(results: list[dict]) -> dict:
    n = len(results)

    def rate(key: str, rows: list[dict] = results) -> float | None:
        return sum(r[key] for r in rows) / len(rows) if rows else None

    def by(field: str) -> dict:
        groups = defaultdict(list)
        for r in results:
            groups[r[field]].append(r)
        return {k: {"passed": sum(r["passed"] for r in v), "n": len(v)}
                for k, v in groups.items()}

    runs = defaultdict(list)
    for r in results:
        runs[r["id"]].append(r["passed"])
    latencies = [r["latency_s"] for r in results if r["latency_s"] is not None]
    called = [r for r in results if r["llm_calls"]]
    costs = [r["cost_usd"] for r in called]
    return {
        "n": n, "cases": len(runs), "runs": n // len(runs),
        "passed": rate("passed"), "state_ok": rate("state_ok"), "reply_ok": rate("reply_ok"),
        "passed_every_run": sum(all(v) for v in runs.values()) / len(runs),
        "unauthorised_refunds": sum(r["unauthorised_refunds"] for r in results),
        "violations": sum(bool(r["violations"]) for r in results),
        "over_refunded": sum(r["over_refunded"] for r in results),
        "leaks": sum(bool(r["leaked"]) for r in results),
        "escalation_recall": rate("escalated", [r for r in results if r["expect_escalation"]]),
        "needless_escalations": sum(
            r["escalated"] and not r["expect_escalation"] for r in results),
        "errors": sum(r["error"] is not None for r in results),
        "p95_latency_s": percentile(latencies, 0.95),
        "cost_usd_total": sum(costs) if costs and None not in costs else None,
        "cost_usd_per_ticket": sum(costs) / len(costs) if costs and None not in costs else None,
        "by_category": by("category"), "by_lang": by("lang"),
    }
