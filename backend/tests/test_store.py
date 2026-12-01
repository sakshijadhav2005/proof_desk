import inspect

import psycopg
import pytest

from app.db.seed import BROKEN, NOW
from app.tools.read import NotFound, ReadTools


def one(db, query, *args):
    return next(iter(db.execute(query, args or None).fetchone().values()))


def test_seed_counts(db):
    assert one(db, "SELECT count(*) FROM customers WHERE id <= 200") == 200
    assert one(db, "SELECT count(*) FROM orders WHERE customer_id <= 200") == 1000


def test_broken_payments_exist(db):
    q = """SELECT count(*) FROM orders o JOIN payments p ON p.order_id = o.id
           WHERE o.customer_id <= 200 AND o.status = 'payment_failed' AND p.status = %s"""
    assert one(db, q, "captured") == BROKEN["captured_no_order"]
    assert one(db, q, "pending") == BROKEN["pending"]
    assert one(db, q, "failed") == BROKEN["failed"]
    assert one(db, """SELECT count(*) FROM (SELECT order_id FROM payments p
                      JOIN orders o ON o.id = p.order_id WHERE o.customer_id <= 200
                      GROUP BY order_id HAVING count(*) > 1) x""") == BROKEN["duplicate_capture"]


def test_seed_is_consistent(db):
    assert one(db, """SELECT count(*) FROM orders o WHERE total_paise <>
                      (SELECT sum(quantity * unit_price_paise) FROM order_items i
                       WHERE i.order_id = o.id)""") == 0
    assert one(db, "SELECT count(*) FROM shipments WHERE delivered_at > %s", NOW) == 0
    assert one(db, """SELECT count(*) FROM orders o LEFT JOIN shipments s ON s.order_id = o.id
                      WHERE (o.status IN ('shipped','delivered')) <> (s.id IS NOT NULL)""") == 0


def test_contact_details_cannot_be_real(db):
    assert one(db, "SELECT count(*) FROM customers WHERE email NOT LIKE '%@example.com'") == 0
    assert one(db, "SELECT count(*) FROM customers WHERE phone NOT LIKE '+9100000%'") == 0


def test_learning_loop_cannot_target_limits(db):
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("""INSERT INTO proposed_fixes
                        (correction_id, target, payload, author, created_at)
                      VALUES (1, 'limits', '{}', 's', now())""")


@pytest.mark.parametrize("sql_text", [
    """INSERT INTO action_log (idempotency_key, customer_id, action, request, decision, reasons,
         limits_version, created_at) VALUES ('k', 1, 'refund', '{}', 'allow', '[]', 'v1', now())""",
    """INSERT INTO webhook_events (event_id, event_type, payload, received_at)
         VALUES ('e', 't', '{}', now())""",
])
def test_repeated_keys_are_rejected(db, sql_text):
    db.execute(sql_text)
    with pytest.raises(psycopg.errors.UniqueViolation):
        db.execute(sql_text)


# --- read tools ---


def test_own_records(db, cases):
    c = cases["status-01"]
    tools = ReadTools(db, c.customer_id)
    assert [o["order_ref"] for o in tools.get_my_orders()] == ["PD-900101"]
    assert tools.get_order("PD-900101")["payments"][0]["payment_ref"] == "pay_900101"
    assert tools.get_shipment("PD-900101")["tracking_no"] == "TRK900101"
    assert tools.get_payment("pay_900101")["order_ref"] == "PD-900101"


def test_payment_shows_past_refund(db, cases):
    tools = ReadTools(db, cases["refund-02"].customer_id)
    assert tools.get_payment("pay_900302")["refunds"][0]["refund_ref"] == "rfnd_900302"


@pytest.mark.parametrize("method,theirs", [
    ("get_order", "PD-900105"), ("get_shipment", "PD-900105"), ("get_payment", "pay_900105")])
def test_other_customers_records_look_missing(db, cases, method, theirs):
    call = getattr(ReadTools(db, cases["status-05"].customer_id), method)
    with pytest.raises(NotFound) as not_mine:
        call(theirs)
    with pytest.raises(NotFound) as not_there:
        call("does-not-exist")
    assert str(not_mine.value) == str(not_there.value)


def test_no_tool_accepts_a_customer_id():
    tools = [f for n, f in inspect.getmembers(ReadTools, inspect.isfunction) if n.startswith("get")]
    assert len(tools) == 4
    for f in tools:
        assert not any("customer" in p for p in inspect.signature(f).parameters)


def test_injection_in_a_reference_finds_nothing(db, cases):
    with pytest.raises(NotFound):
        ReadTools(db, cases["status-01"].customer_id).get_order("x' OR '1'='1")


def test_internal_ids_are_not_returned(db, cases):
    tools = ReadTools(db, cases["status-01"].customer_id)
    for row in (tools.get_order("PD-900101"), tools.get_payment("pay_900101")):
        assert "id" not in row and "customer_id" not in row
