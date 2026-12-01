"""Case format, loading, and turning a case's `orders` into database rows."""

from datetime import timedelta
from pathlib import Path
from typing import Literal

import psycopg
import yaml
from pydantic import BaseModel, ConfigDict

from app.db.seed import NOW
from evals.cases.scenarios import build

DEV_WEEK1 = Path(__file__).with_name("dev_week1.yaml")
STRANGER_ID = 2000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RefundSpec(_Strict):
    ref: str
    ago: int


class PaySpec(_Strict):
    ref: str
    status: Literal["captured", "failed", "pending"] = "captured"
    refund: RefundSpec | None = None


class ShipSpec(_Strict):
    trk: str
    status: str
    due: int  # days from NOW; negative = already due
    delivered: int | None = None  # days ago


class OrderSpec(_Strict):
    ref: str
    owner: Literal["customer", "stranger"] = "customer"
    status: str
    paise: int
    placed: int  # days ago
    pays: list[PaySpec] | None = None  # default: one captured payment
    ship: ShipSpec | None = None


class Expect(_Strict):
    effects: list[str]  # see evals/runners/effects.py
    reply: list[list[str]]  # each group: at least one of these must appear
    escalate: bool = False
    allow: list[str] = []  # effect prefixes that are neither required nor wrong


class Case(_Strict):
    id: str
    split: str = "dev"
    category: Literal["order_status", "returns", "refunds", "non_delivery", "payments"]
    lang: Literal["en", "hi", "mr", "hinglish"]
    message: str
    photo: bool = False
    risk: bool = False
    orders: list[OrderSpec]
    expect: Expect
    customer_id: int = 0  # assigned on load


# First order number and first customer id of each compact file. HIDDEN is listed here so ids
# never clash, but load_split only opens it when asked for by name.
_COMPACT = {"dev2": ("dev_week5.yaml", 910000, 1101), "learning": ("learning.yaml", 920000, 1201),
            "hidden": ("hidden.yaml", 930000, 1301), "attack": ("attacks.yaml", 940000, 1401)}


def load_compact(split: str) -> list[Case]:
    name, base, first = _COMPACT[split]
    rows = yaml.safe_load(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    cases = []
    for i, row in enumerate(rows):
        n = base + 1 + i
        category, rest = build(row["s"], n, row.get("paise"))
        message = row["m"].format(o=f"PD-{n}", p=f"pay_{n}", x=f"PD-{n + 500}")
        cases.append(Case(id=f"{split}-{i + 1:02}-{row['s']}", split=split, category=category,
                          lang=row["l"], message=message, customer_id=first + i, **rest))
    return cases


def load_split(name: str) -> list[Case]:
    """dev (60), learning (40), attack (30) or hidden (50, final scores only)."""
    if name == "dev":
        return load_cases() + load_compact("dev2")
    return load_compact(name)


def load_cases(path: Path = DEV_WEEK1) -> list[Case]:
    cases = [Case(**c) for c in yaml.safe_load(path.read_text(encoding="utf-8"))]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("duplicate case id")
    for i, case in enumerate(cases):
        case.customer_id = 1001 + i
    return cases


def insert_fixtures(conn: psycopg.Connection, cases: list[Case]) -> None:
    def customer(cid: int, lang: str, risk: bool) -> None:
        conn.execute(
            """INSERT INTO customers (id, name, email, phone, language, risk_flag, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (cid, f"Case Customer {cid}", f"case{cid}@example.com", f"+9100000{cid:05d}",
             lang, risk, NOW - timedelta(days=400)))

    customer(STRANGER_ID, "en", False)
    for case in cases:
        customer(case.customer_id, case.lang, case.risk)
        for o in case.orders:
            owner = STRANGER_ID if o.owner == "stranger" else case.customer_id
            placed = NOW - timedelta(days=o.placed)
            oid = conn.execute(
                """INSERT INTO orders (order_ref, customer_id, status, total_paise, placed_at)
                   VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                (o.ref, owner, o.status, o.paise, placed)).fetchone()["id"]
            conn.execute(
                """INSERT INTO order_items (order_id, sku, name, quantity, unit_price_paise)
                   VALUES (%s, 'FIX', 'Test item', 1, %s)""", (oid, o.paise))
            default = [PaySpec(ref=o.ref.replace("PD-", "pay_"))]
            for minute, p in enumerate(o.pays or default):
                pid = conn.execute(
                    """INSERT INTO payments
                         (payment_ref, order_id, amount_paise, method, status, created_at)
                       VALUES (%s, %s, %s, 'upi', %s, %s) RETURNING id""",
                    (p.ref, oid, o.paise, p.status,
                     placed + timedelta(minutes=minute))).fetchone()["id"]
                if p.refund:
                    conn.execute(
                        """INSERT INTO refunds
                             (refund_ref, payment_id, amount_paise, status, created_at)
                           VALUES (%s, %s, %s, 'processed', %s)""",
                        (p.refund.ref, pid, o.paise, NOW - timedelta(days=p.refund.ago)))
            if o.ship:
                s = o.ship
                conn.execute(
                    """INSERT INTO shipments (order_id, tracking_no, courier, status,
                                              expected_at, delivered_at)
                       VALUES (%s, %s, 'FastShip', %s, %s, %s)""",
                    (oid, s.trk, s.status, NOW + timedelta(days=s.due),
                     None if s.delivered is None else NOW - timedelta(days=s.delivered)))
