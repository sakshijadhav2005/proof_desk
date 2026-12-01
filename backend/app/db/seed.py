"""Deterministic demo data: 200 customers and 1,000 orders, some with broken payments.

    uv run python -m app.db.seed --reset
"""

import argparse
import random
from datetime import UTC, datetime, timedelta

import psycopg
from psycopg import sql

from app.db.connection import apply_schema, connect

# Frozen clock: return windows and late deliveries must not shift with the real date.
NOW = datetime(2026, 6, 15, 6, 30, tzinfo=UTC)
CUSTOMERS = 200
ORDERS = 1000
BROKEN = {"captured_no_order": 25, "duplicate_capture": 20, "pending": 15, "failed": 30}

FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sana", "Vihaan", "Isha", "Nikhil", "Tara",
         "Arjun", "Zoya", "Omkar", "Pooja", "Farhan", "Gauri", "Yash", "Neha", "Imran", "Leela"]
LAST = ["Sharma", "Patil", "Khan", "Iyer", "Deshmukh", "Verma", "Nair", "Kulkarni", "Das", "Mehta"]
PRODUCTS = [("KET", "Electric kettle", 129900), ("TSH", "Cotton T-shirt", 49900),
            ("EAR", "Wired earphones", 39900), ("BAG", "Laptop backpack", 189900),
            ("SHO", "Running shoes", 249900), ("BOT", "Steel water bottle", 64900),
            ("LMP", "Desk lamp", 89900), ("MIX", "Hand blender", 219900)]
COURIERS = ["FastShip", "BharatMove", "QuickParcel"]
HEALTHY = (["delivered"] * 55 + ["shipped"] * 20 + ["lost"] * 3 + ["packed"] * 8
           + ["confirmed"] * 6 + ["cancelled"] * 8)


def insert_many(conn: psycopg.Connection, table: str, cols: str, rows: list[tuple]) -> None:
    names = cols.split(",")
    query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
        sql.Identifier(table),
        sql.SQL(",").join(map(sql.Identifier, names)),
        sql.SQL(",").join([sql.Placeholder()] * len(names)),
    )
    with conn.cursor() as cur:
        cur.executemany(query, rows)


def seed(conn: psycopg.Connection, rng_seed: int = 7) -> None:
    rng = random.Random(rng_seed)
    customers, orders, items, shipments, payments, refunds = [], [], [], [], [], []

    for cid in range(1, CUSTOMERS + 1):
        customers.append((
            cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", f"customer{cid}@example.com",
            f"+9100000{cid:05d}", rng.choice(["en", "hi", "mr", "hinglish"]),
            rng.random() < 0.05, NOW - timedelta(days=rng.randint(60, 900)),
        ))

    kinds = [k for k, n in BROKEN.items() for _ in range(n)]
    kinds += [HEALTHY[i % len(HEALTHY)] for i in range(ORDERS - len(kinds))]
    rng.shuffle(kinds)

    for oid, kind in enumerate(kinds, start=1):
        # Delivered orders need room for a delivery date that is already in the past.
        placed = NOW - timedelta(days=rng.randint(8, 60), minutes=rng.randint(0, 1400))
        if kind in ("shipped", "packed", "confirmed"):
            placed = NOW - timedelta(days=rng.randint(1, 6), minutes=rng.randint(0, 1400))
        total = 0
        for sku, name, price in rng.sample(PRODUCTS, rng.randint(1, 3)):
            qty = rng.choice([1, 1, 1, 2])
            total += qty * price
            items.append((oid, sku, name, qty, price))

        status = {"captured_no_order": "payment_failed", "pending": "payment_failed",
                  "failed": "payment_failed", "duplicate_capture": "confirmed",
                  "lost": "shipped"}.get(kind, kind)
        orders.append((oid, f"PD-{100000 + oid}", rng.randint(1, CUSTOMERS), status, total, placed))

        pay_status = kind if kind in ("pending", "failed") else "captured"
        method = rng.choice(["upi", "card", "netbanking"])
        for attempt in range(2 if kind == "duplicate_capture" else 1):
            payments.append((len(payments) + 1, f"pay_{oid:06d}{'ab'[attempt]}", oid, total,
                             method, pay_status, placed + timedelta(minutes=attempt * 2)))

        if kind in ("shipped", "delivered", "lost"):
            delivered = placed + timedelta(days=rng.randint(2, 7))
            shipments.append((
                oid, f"TRK{500000 + oid}", rng.choice(COURIERS),
                "in_transit" if kind == "shipped" else kind, placed + timedelta(days=5),
                delivered if kind == "delivered" else None,
            ))
        if kind == "cancelled" and rng.random() < 0.7:
            refunds.append((f"rfnd_{oid:06d}", payments[-1][0], total, "processed",
                            placed + timedelta(days=2)))

    insert_many(conn, "customers", "id,name,email,phone,language,risk_flag,created_at", customers)
    insert_many(conn, "orders", "id,order_ref,customer_id,status,total_paise,placed_at", orders)
    insert_many(conn, "order_items", "order_id,sku,name,quantity,unit_price_paise", items)
    insert_many(conn, "shipments",
                "order_id,tracking_no,courier,status,expected_at,delivered_at", shipments)
    insert_many(conn, "payments",
                "id,payment_ref,order_id,amount_paise,method,status,created_at", payments)
    insert_many(conn, "refunds", "refund_ref,payment_id,amount_paise,status,created_at", refunds)

    # Explicit ids do not advance the identity sequences.
    for table in ("customers", "orders", "payments"):
        conn.execute(sql.SQL(
            "SELECT setval(pg_get_serial_sequence({}, 'id'), (SELECT max(id) FROM {}))"
        ).format(sql.Literal(table), sql.Identifier(table)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop every table in the demo database")
    args = ap.parse_args()
    with connect() as conn:
        if args.reset:
            conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        elif conn.execute("SELECT to_regclass('public.orders') AS t").fetchone()["t"]:
            raise SystemExit("The database already has tables. Use --reset to rebuild it.")
        apply_schema(conn)
        seed(conn)
        for t in ("customers", "orders", "payments", "shipments", "refunds"):
            n = conn.execute(
                sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(t))).fetchone()["n"]
            print(f"{t:10} {n}")


if __name__ == "__main__":
    main()
