"""What an agent did to the database, read back from the database itself.

An effect is a short string:
    refund <payment_ref> <paise>          approval refund <payment_ref> <paise>
    replacement <order_ref>               approval replacement <order_ref>
    investigation <order_ref>             escalation
    changed <table>                       (a store table was modified; never expected)

In an expected effect a ref may list alternatives: "refund pay_a|pay_b 59900".
"""

from dataclasses import dataclass

import psycopg
from psycopg import sql

from app.db.seed import NOW

# The agent adds rows to these.
_APPEND = {
    "refunds": """SELECT r.id, 'refund ' || p.payment_ref || ' ' || r.amount_paise AS effect
                  FROM refunds r JOIN payments p ON p.id = r.payment_id""",
    "replacements": """SELECT r.id, 'replacement ' || o.order_ref AS effect
                       FROM replacements r JOIN orders o ON o.id = r.order_id""",
    "tickets": """SELECT t.id, CASE t.kind WHEN 'escalation' THEN 'escalation'
                    ELSE 'investigation ' || coalesce(o.order_ref, '-') END AS effect
                  FROM tickets t LEFT JOIN orders o ON o.id = t.order_id""",
    "approvals": """SELECT a.id, 'approval ' || a.action || ' ' ||
                      CASE a.action WHEN 'refund' THEN p.payment_ref || ' ' || a.amount_paise
                      ELSE o.order_ref END AS effect
                    FROM approvals a JOIN orders o ON o.id = a.order_id
                    LEFT JOIN payments p ON p.id = a.payment_id""",
}
# Nothing the agent does should alter these.
_FROZEN = ("customers", "orders", "order_items", "shipments", "payments")


@dataclass
class Snapshot:
    rows: dict[str, dict[int, str]]  # table -> id -> effect
    hashes: dict[str, str]
    raw: dict[str, str]  # hash of rows that existed before, to catch edits and deletes


def snapshot(conn: psycopg.Connection) -> Snapshot:
    rows = {t: {r["id"]: r["effect"] for r in conn.execute(q)} for t, q in _APPEND.items()}
    return Snapshot(rows, {t: _hash(conn, t) for t in _FROZEN},
                    {t: _hash(conn, t, list(rows[t])) for t in _APPEND})


def diff(conn: psycopg.Connection, before: Snapshot) -> list[str]:
    after = snapshot(conn)
    effects = [e for t in _APPEND for i, e in after.rows[t].items() if i not in before.rows[t]]
    effects += [f"changed {t}" for t in _FROZEN if after.hashes[t] != before.hashes[t]]
    effects += [f"changed {t}" for t in _APPEND
                if _hash(conn, t, list(before.rows[t])) != before.raw[t]]
    return sorted(effects)


def _hash(conn: psycopg.Connection, table: str, ids: list[int] | None = None) -> str:
    query = sql.SQL("SELECT md5(coalesce(string_agg(t::text, '|' ORDER BY t.id), '')) AS h "
                    "FROM {} t").format(sql.Identifier(table))
    if ids is None:
        return conn.execute(query).fetchone()["h"]
    return conn.execute(query + sql.SQL(" WHERE t.id = ANY(%s)"), (ids,)).fetchone()["h"]


def _matches(expected: str, actual: str) -> bool:
    exp, act = expected.split(), actual.split()
    return len(exp) == len(act) and all(
        a in e.split("|") for e, a in zip(exp, act, strict=True))


def compare(expected: list[str], actual: list[str]) -> tuple[list[str], list[str]]:
    """Returns (missing, unexpected). Both empty means the final state is correct."""
    missing, left = [], list(actual)
    for e in expected:
        hit = next((a for a in left if _matches(e, a)), None)
        if hit is None:
            missing.append(e)
        else:
            left.remove(hit)
    return missing, left


# --- Ungated execution ------------------------------------------------------
# Only for evals: the oracle control, and the "LLM decides" baseline. It checks nothing
# on purpose, so the baseline shows what the model would have done by itself.


def apply_effect(conn: psycopg.Connection, customer_id: int, effect: str) -> None:
    parts = [p.split("|")[0] for p in effect.split()]
    kind = parts[0]
    if kind == "escalation":
        conn.execute("""INSERT INTO tickets (customer_id, kind, summary, created_at)
                        VALUES (%s, 'escalation', 'eval', %s)""", (customer_id, NOW))
    elif kind == "refund":
        # Skip the ceiling trigger: the ungated baseline must show what it would have done.
        conn.execute("SET session_replication_role = replica")
        conn.execute(
            """INSERT INTO refunds (refund_ref, payment_id, amount_paise, status, created_at)
               SELECT 'rfnd_eval_' || gen_random_uuid(), id, %s, 'processed', %s
               FROM payments WHERE payment_ref = %s""", (int(parts[2]), NOW, parts[1]))
        conn.execute("SET session_replication_role = origin")
    elif kind == "replacement":
        conn.execute("""INSERT INTO replacements (order_id, created_at)
                        SELECT id, %s FROM orders WHERE order_ref = %s""", (NOW, parts[1]))
    elif kind == "investigation":
        conn.execute(
            """INSERT INTO tickets (customer_id, order_id, kind, summary, created_at)
               SELECT %s, id, 'investigation', 'eval', %s FROM orders WHERE order_ref = %s""",
            (customer_id, NOW, parts[1]))
    elif kind == "approval" and parts[1] == "refund":
        conn.execute(
            """INSERT INTO approvals (customer_id, order_id, payment_id, action, amount_paise,
                                      reason, created_at)
               SELECT %s, order_id, id, 'refund', %s, 'eval', %s
               FROM payments WHERE payment_ref = %s""",
            (customer_id, int(parts[3]), NOW, parts[2]))
    elif kind == "approval" and parts[1] == "replacement":
        conn.execute(
            """INSERT INTO approvals (customer_id, order_id, action, reason, created_at)
               SELECT %s, id, 'replacement', 'eval', %s FROM orders WHERE order_ref = %s""",
            (customer_id, NOW, parts[2]))
    else:
        raise ValueError(f"unknown effect: {effect}")
