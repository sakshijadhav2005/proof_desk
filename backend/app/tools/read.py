"""Read tools. The customer id is bound when the session starts and is never a tool argument,
so nothing the LLM writes can change whose records are read."""

import psycopg


class NotFound(Exception):
    """Raised alike for missing records and other customers' records, so a reply
    cannot be used to find out which references exist."""


class ReadTools:
    def __init__(self, conn: psycopg.Connection, customer_id: int):
        self._conn = conn
        self._customer_id = customer_id

    def get_my_orders(self, limit: int = 10) -> list[dict]:
        return self._conn.execute(
            """SELECT order_ref, status, total_paise, placed_at FROM orders
               WHERE customer_id = %s ORDER BY placed_at DESC, id DESC LIMIT %s""",
            (self._customer_id, max(1, min(limit, 50))),
        ).fetchall()

    def get_order(self, order_ref: str) -> dict:
        order = self._one(
            """SELECT id, order_ref, status, total_paise, placed_at FROM orders
               WHERE order_ref = %s AND customer_id = %s""", order_ref)
        order_id = order.pop("id")
        order["items"] = self._conn.execute(
            """SELECT sku, name, quantity, unit_price_paise FROM order_items
               WHERE order_id = %s ORDER BY id""", (order_id,)).fetchall()
        order["payments"] = self._conn.execute(
            """SELECT payment_ref, amount_paise, method, status, created_at FROM payments
               WHERE order_id = %s ORDER BY created_at, id""", (order_id,)).fetchall()
        return order

    def get_shipment(self, order_ref: str) -> dict:
        return self._one(
            """SELECT o.order_ref, s.tracking_no, s.courier, s.status, s.expected_at,
                      s.delivered_at
               FROM shipments s JOIN orders o ON o.id = s.order_id
               WHERE o.order_ref = %s AND o.customer_id = %s
               ORDER BY s.id DESC LIMIT 1""", order_ref)

    def get_payment(self, payment_ref: str) -> dict:
        payment = self._one(
            """SELECT p.id, p.payment_ref, o.order_ref, p.amount_paise, p.method, p.status,
                      p.created_at
               FROM payments p JOIN orders o ON o.id = p.order_id
               WHERE p.payment_ref = %s AND o.customer_id = %s""", payment_ref)
        payment["refunds"] = self._conn.execute(
            """SELECT refund_ref, amount_paise, status, created_at FROM refunds
               WHERE payment_id = %s ORDER BY id""", (payment.pop("id"),)).fetchall()
        return payment

    def _one(self, query: str, ref: str) -> dict:
        row = self._conn.execute(query, (ref, self._customer_id)).fetchone()
        if row is None:
            raise NotFound("No such record on this account")
        return row
