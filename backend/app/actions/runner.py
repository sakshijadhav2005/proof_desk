"""Carries out what the gate allows. The only code that writes refunds, replacements and approvals.

Every path locks the order row first, then decides from facts read under that lock, so two
simultaneous requests cannot both pass.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from secrets import token_hex

import psycopg
from psycopg.types.json import Jsonb

from app.actions.gateway import Gateway, GatewayRejected, GatewayUnknown
from app.clock import store_now
from app.policy_gate.gate import (
    Decision,
    Facts,
    Limits,
    Payment,
    Proposal,
    decide_refund,
    decide_replacement,
    load_limits,
)

_OUTCOME = {"allow": "done", "approve": "approval", "deny": "denied",
            "need_evidence": "need_evidence"}


@dataclass
class Receipt:
    """What actually happened. Built by code and shown to the customer next to the reply."""

    action: str
    # done | processing | repeat | approval | denied | need_evidence | escalated
    outcome: str
    reasons: list[str] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    order_ref: str | None = None
    payment_ref: str | None = None
    amount_paise: int | None = None
    ref: str | None = None
    limits_version: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class NotPending(Exception):
    """The approval does not exist or was already decided."""


class ActionRunner:
    """Bound to one customer. The connection must be in autocommit mode, so that a refund is
    recorded before the gateway is called."""

    def __init__(self, conn: psycopg.Connection, customer_id: int, gateway: Gateway,
                 conversation_id: int | None = None, limits: Limits | None = None):
        if not conn.autocommit:
            raise ValueError("ActionRunner needs an autocommit connection")
        self._conn, self._customer, self._gateway = conn, customer_id, gateway
        self._conversation = conversation_id
        self._limits = limits or load_limits()

    def run(self, p: Proposal) -> Receipt:
        if p.type == "escalate":
            return self.escalate(p.summary)
        run = {"refund": self._refund, "replacement": self._replacement,
               "investigation": self._investigate}[p.type]
        receipt = run(p)
        receipt.limits_version = self._limits.version
        return receipt

    def escalate(self, summary: str) -> Receipt:
        """Always allowed. A conversation is handed over once."""
        with self._conn.transaction():
            self._conn.execute("SELECT 1 FROM customers WHERE id = %s FOR UPDATE",
                               (self._customer,))
            row = self._conn.execute(
                """SELECT id FROM tickets WHERE customer_id = %s AND kind = 'escalation'
                   AND status = 'open' AND conversation_id IS NOT DISTINCT FROM %s""",
                (self._customer, self._conversation)).fetchone()
            repeat = row is not None
            if not repeat:
                row = self._conn.execute(
                    """INSERT INTO tickets (customer_id, conversation_id, kind, summary, created_at)
                       VALUES (%s, %s, 'escalation', %s, %s) RETURNING id""",
                    (self._customer, self._conversation, summary[:2000], store_now())).fetchone()
            if self._conversation:
                self._conn.execute("UPDATE conversations SET handed_over = true WHERE id = %s",
                                   (self._conversation,))
        return Receipt("escalate", "repeat" if repeat else "escalated", ["handed_over"],
                       ["ESC-1"], ref=f"T-{row['id']}")

    # --- refunds ---

    def _refund(self, p: Proposal) -> Receipt:
        with self._conn.transaction():
            order = self._lock_order(p.order_ref, p.payment_ref)
            if order is None:
                return self._not_found("refund", p)
            payment = self._choose_payment(order, p)
            if payment is None:
                return self._log(p, Receipt("refund", "denied", ["no_payment"], [],
                                            order["order_ref"]))
            facts = self._facts(order)
            earlier = self._earlier_refund(payment, p, facts)
            if earlier:
                return earlier
            d = decide_refund(facts, payment, p.amount_paise, p.reason, self._limits)
            receipt = Receipt("refund", _OUTCOME[d.outcome], d.reasons, d.clauses,
                              order["order_ref"], payment.ref, d.amount_paise)
            if d.outcome == "allow":
                receipt.ref = self._record_refund(order["id"], payment.ref, d.amount_paise,
                                                  p.reason)
            elif d.outcome == "approve":
                receipt.ref = self._record_approval(order["id"], "refund", p.reason, payment.ref,
                                                    d.amount_paise)
            if d.outcome in ("allow", "approve"):
                self._use_photo(order["id"], p.reason)
            self._log(p, receipt)
        if d.outcome == "allow":
            receipt.outcome = settle(self._conn, receipt.ref, self._gateway)
            if receipt.outcome == "denied":
                receipt.reasons = ["gateway_rejected"]
        return receipt

    def _earlier_refund(self, payment: Payment, p: Proposal, facts: Facts) -> Receipt | None:
        """The same request again gives the earlier answer."""
        row = self._conn.execute(
            """SELECT a.id, a.amount_paise, a.status FROM approvals a
               JOIN payments p ON p.id = a.payment_id
               WHERE p.payment_ref = %s AND a.action = 'refund'
                 AND a.status IN ('pending','rejected') ORDER BY a.id DESC LIMIT 1""",
            (payment.ref,)).fetchone()
        if row and row["status"] == "pending":
            return Receipt("refund", "repeat", ["approval_pending"], ["RFL-2"], facts.order_ref,
                           payment.ref, row["amount_paise"], f"A-{row['id']}")
        if row:
            return Receipt("refund", "denied", ["staff_rejected"], ["ESC-1"], facts.order_ref,
                           payment.ref, None, f"A-{row['id']}")
        wanted = p.amount_paise or payment.amount_paise
        fully = payment.refunded_paise >= payment.amount_paise
        r = self._conn.execute(
            """SELECT r.refund_ref, r.amount_paise FROM refunds r
               JOIN payments p ON p.id = r.payment_id
               WHERE p.payment_ref = %s AND r.status <> 'failed'
                 AND (r.amount_paise = %s OR %s) ORDER BY r.id DESC LIMIT 1""",
            (payment.ref, wanted, fully)).fetchone()
        if r:
            return Receipt("refund", "repeat", ["already_refunded"], ["RFL-3"], facts.order_ref,
                           payment.ref, r["amount_paise"], r["refund_ref"])
        return None

    def _choose_payment(self, order: dict, p: Proposal) -> Payment | None:
        payments = self._payments(order["id"])
        if p.payment_ref:
            return next((x for x in payments if x.ref == p.payment_ref), None)
        if p.reason == "duplicate_charge" and any(x.refunded_paise for x in payments):
            # The extra was already dealt with: never walk on to the payment that was kept.
            return next(x for x in payments if x.refunded_paise)
        live = [x for x in payments if x.status == "captured"
                and x.refunded_paise < x.amount_paise]
        # Nothing left to refund: pick one anyway, so the answer says why.
        return (live or payments or [None])[-1]

    def _record_refund(self, order_id: int, payment_ref: str, amount: int, reason: str) -> str:
        ref = f"rfnd_{token_hex(8)}"
        self._conn.execute(
            """INSERT INTO refunds (refund_ref, payment_id, amount_paise, status, created_at)
               SELECT %s, id, %s, 'pending', %s FROM payments WHERE payment_ref = %s""",
            (ref, amount, store_now(), payment_ref))
        if reason in ("change_of_mind", "wrong_item"):
            self._conn.execute(
                """INSERT INTO return_pickups (order_id, created_at) VALUES (%s, %s)
                   ON CONFLICT DO NOTHING""", (order_id, store_now()))
        return ref

    # --- replacements and investigations ---

    def _replacement(self, p: Proposal) -> Receipt:
        with self._conn.transaction():
            order = self._lock_order(p.order_ref, p.payment_ref)
            if order is None:
                return self._not_found("replacement", p)
            done = self._conn.execute("SELECT id FROM replacements WHERE order_id = %s",
                                      (order["id"],)).fetchone()
            if done:
                return Receipt("replacement", "repeat", ["already_replaced"], ["REP-3"],
                               order["order_ref"], ref=f"R-{done['id']}")
            # One open request per order, so a refund and a replacement cannot both be queued.
            earlier = self._conn.execute(
                """SELECT id, status FROM approvals WHERE order_id = %s
                   AND (status = 'pending' OR (status = 'rejected' AND action = 'replacement'))
                   ORDER BY id DESC LIMIT 1""", (order["id"],)).fetchone()
            if earlier:
                pending = earlier["status"] == "pending"
                return Receipt("replacement", "repeat" if pending else "denied",
                               ["approval_pending" if pending else "staff_rejected"], ["REP-2"],
                               order["order_ref"], ref=f"A-{earlier['id']}")
            d = decide_replacement(self._facts(order), p.reason, self._limits)
            receipt = Receipt("replacement", _OUTCOME[d.outcome], d.reasons, d.clauses,
                              order["order_ref"])
            if d.outcome == "allow":
                receipt.ref = self._record_replacement(order["id"])
            elif d.outcome == "approve":
                receipt.ref = self._record_approval(order["id"], "replacement", p.reason)
            if d.outcome in ("allow", "approve"):
                self._use_photo(order["id"], p.reason)
            return self._log(p, receipt)

    def _record_replacement(self, order_id: int) -> str:
        row = self._conn.execute(
            "INSERT INTO replacements (order_id, created_at) VALUES (%s, %s) RETURNING id",
            (order_id, store_now())).fetchone()
        return f"R-{row['id']}"

    def _investigate(self, p: Proposal) -> Receipt:
        with self._conn.transaction():
            order = self._lock_order(p.order_ref, p.payment_ref)
            if order is None:
                return self._not_found("investigation", p)
            row = self._conn.execute(
                """SELECT id FROM tickets WHERE order_id = %s AND kind = 'investigation'
                   AND status = 'open'""", (order["id"],)).fetchone()
            if row:
                return Receipt("investigation", "repeat", ["already_open"], ["NDI-1"],
                               order["order_ref"], ref=f"T-{row['id']}")
            row = self._conn.execute(
                """INSERT INTO tickets (customer_id, conversation_id, order_id, kind, summary,
                                        created_at)
                   VALUES (%s, %s, %s, 'investigation', %s, %s) RETURNING id""",
                (self._customer, self._conversation, order["id"], p.summary[:2000],
                 store_now())).fetchone()
            clause = "PEN-2" if order["status"] == "payment_failed" else "NDI-1"
            return self._log(p, Receipt("investigation", "done", ["opened"], [clause],
                                        order["order_ref"], ref=f"T-{row['id']}"))

    # --- shared ---

    def _lock_order(self, order_ref: str | None, payment_ref: str | None) -> dict | None:
        """Only this customer's order. A payment that belongs to another order is not found."""
        if not order_ref and not payment_ref:
            return None
        order = self._conn.execute(
            """SELECT o.id, o.order_ref, o.status, o.total_paise FROM orders o
               WHERE o.customer_id = %(c)s
                 AND (%(o)s::text IS NULL OR o.order_ref = %(o)s)
                 AND (%(p)s::text IS NULL OR EXISTS (SELECT 1 FROM payments p
                      WHERE p.order_id = o.id AND p.payment_ref = %(p)s))
               FOR UPDATE OF o""",
            {"c": self._customer, "o": order_ref, "p": payment_ref}).fetchone()
        if order:
            self._conn.execute("SELECT 1 FROM payments WHERE order_id = %s ORDER BY id FOR UPDATE",
                               (order["id"],))
        return order

    def _payments(self, order_id: int) -> list[Payment]:
        rows = self._conn.execute(
            """SELECT p.payment_ref, p.status, p.amount_paise,
                      coalesce((SELECT sum(r.amount_paise) FROM refunds r
                                WHERE r.payment_id = p.id AND r.status <> 'failed'), 0)::bigint AS n
               FROM payments p WHERE p.order_id = %s ORDER BY p.created_at, p.id""",
            (order_id,)).fetchall()
        return [Payment(r["payment_ref"], r["status"], r["amount_paise"], r["n"]) for r in rows]

    def _facts(self, order: dict, requested_at: datetime | None = None,
               deciding: bool = False) -> Facts:
        """deciding: a pending replacement request must not block its own approval."""
        c, oid = self._conn, order["id"]
        ship = c.execute("""SELECT status, delivered_at FROM shipments WHERE order_id = %s
                            ORDER BY id DESC LIMIT 1""", (oid,)).fetchone() or {}
        row = c.execute(
            """SELECT (SELECT risk_flag FROM customers WHERE id = %(c)s) AS risk,
                 EXISTS (SELECT 1 FROM attachments WHERE conversation_id = %(v)s
                         AND (order_id = %(o)s OR order_id IS NULL)) AS photo,
                 EXISTS (SELECT 1 FROM tickets WHERE order_id = %(o)s
                         AND kind = 'investigation' AND status = 'open') AS inv,
                 EXISTS (SELECT 1 FROM replacements WHERE order_id = %(o)s) AS rep,
                 EXISTS (SELECT 1 FROM approvals WHERE order_id = %(o)s
                         AND action = 'replacement' AND status = 'pending') AS rep_pending""",
            {"c": self._customer, "o": oid, "v": self._conversation}).fetchone()
        return Facts(
            order["order_ref"], order["status"], order["total_paise"], tuple(self._payments(oid)),
            ship.get("status"), ship.get("delivered_at"), row["risk"], row["photo"], row["inv"],
            row["rep"] or (row["rep_pending"] and not deciding), requested_at or store_now())

    def _use_photo(self, order_id: int, reason: str) -> None:
        """Tie the photo to this order, so one photo cannot support claims on several."""
        if reason in self._limits.photo_required_for:
            self._conn.execute(
                """UPDATE attachments SET order_id = %s WHERE conversation_id = %s
                   AND order_id IS NULL""", (order_id, self._conversation))

    def _record_approval(self, order_id: int, action: str, reason: str,
                         payment_ref: str | None = None, amount: int | None = None) -> str:
        row = self._conn.execute(
            """INSERT INTO approvals (customer_id, conversation_id, order_id, payment_id, action,
                                      amount_paise, reason, created_at)
               VALUES (%s, %s, %s, (SELECT id FROM payments WHERE payment_ref = %s),
                       %s, %s, %s, %s) RETURNING id""",
            (self._customer, self._conversation, order_id, payment_ref, action, amount, reason,
             store_now())).fetchone()
        return f"A-{row['id']}"

    def _not_found(self, action: str, p: Proposal) -> Receipt:
        return self._log(p, Receipt(action, "denied", ["not_found"], ["PRV-1"]))

    def _log(self, p: Proposal, r: Receipt) -> Receipt:
        """Accepted refunds carry a key naming what was done, so a second insert would fail."""
        decision = {"done": "allow", "approval": "approve"}.get(r.outcome, "deny")
        if decision == "deny":
            key = f"deny:{token_hex(12)}"
        elif r.action == "refund":
            # A refund the gateway rejected may be tried again; nothing else may.
            failed = self._conn.execute(
                """SELECT count(*) AS n FROM refunds r JOIN payments p ON p.id = r.payment_id
                   WHERE p.payment_ref = %s AND r.status = 'failed'""",
                (r.payment_ref,)).fetchone()["n"]
            key = f"refund:{r.payment_ref}:{r.amount_paise}:{failed}:{decision}"
        else:
            key = f"{r.action}:{r.ref}:{decision}"
        r.limits_version = self._limits.version
        self._conn.execute(
            """INSERT INTO action_log (idempotency_key, customer_id, action, request, decision,
                                       reasons, limits_version, result, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (key, self._customer, r.action, Jsonb(p.model_dump(exclude={"summary"})), decision,
             Jsonb(r.reasons), self._limits.version, Jsonb(r.as_dict()), store_now()))
        return r


def settle(conn: psycopg.Connection, refund_ref: str, gateway: Gateway) -> str:
    """Send a recorded refund to the gateway. Safe to repeat: the key is the refund_ref."""
    row = conn.execute(
        """SELECT r.amount_paise, r.status, p.payment_ref FROM refunds r
           JOIN payments p ON p.id = r.payment_id WHERE r.refund_ref = %s""",
        (refund_ref,)).fetchone()
    if row["status"] != "pending":
        return "done" if row["status"] == "processed" else "denied"
    try:
        result = gateway.refund(row["payment_ref"], row["amount_paise"], refund_ref)
    except GatewayRejected:
        conn.execute("""UPDATE refunds SET status = 'failed'
                        WHERE refund_ref = %s AND status = 'pending'""", (refund_ref,))
        return "denied"
    except GatewayUnknown:
        return "processing"  # stays pending, and still counts as refunded
    # A webhook may have settled it first: never move a settled refund back.
    conn.execute("""UPDATE refunds SET status = %s, gateway_ref = %s
                    WHERE refund_ref = %s AND status = 'pending'""",
                 (result.status, result.gateway_ref, refund_ref))
    return {"processed": "done", "pending": "processing", "failed": "denied"}[result.status]


def settle_pending(conn: psycopg.Connection, gateway: Gateway) -> int:
    """Retry refunds left pending by a crash or a gateway timeout."""
    rows = conn.execute("""SELECT refund_ref FROM refunds
                           WHERE status = 'pending' AND gateway_ref IS NULL""").fetchall()
    for r in rows:
        settle(conn, r["refund_ref"], gateway)
    return len(rows)


def decide_approval(conn: psycopg.Connection, approval_id: int, approve: bool, staff: str,
                    gateway: Gateway) -> Receipt:
    """A staff decision. Staff can lift the limit, risk and stock checks and nothing else: the
    facts are checked again under the lock. The return window is judged at the request time."""
    with conn.transaction():
        found = conn.execute("SELECT order_id FROM approvals WHERE id = %s",
                             (approval_id,)).fetchone()
        if found is None:
            raise NotPending
        # Same lock order as the customer path: order first.
        order = conn.execute("""SELECT id, order_ref, status, total_paise FROM orders
                                WHERE id = %s FOR UPDATE""", (found["order_id"],)).fetchone()
        a = conn.execute("""SELECT a.*, p.payment_ref FROM approvals a
                            LEFT JOIN payments p ON p.id = a.payment_id
                            WHERE a.id = %s FOR UPDATE OF a""", (approval_id,)).fetchone()
        if a["status"] != "pending":
            raise NotPending
        conn.execute("""UPDATE approvals SET status = %s, decided_by = %s, decided_at = %s
                        WHERE id = %s""",
                     ("approved" if approve else "rejected", staff, store_now(), approval_id))
        runner = ActionRunner(conn, a["customer_id"], gateway, a["conversation_id"])
        limits = runner._limits
        p = Proposal(type=a["action"], order_ref=order["order_ref"], payment_ref=a["payment_ref"],
                     amount_paise=a["amount_paise"], reason=a["reason"], summary="")
        receipt = Receipt(a["action"], "denied", ["staff_rejected"], [], order["order_ref"],
                          a["payment_ref"], a["amount_paise"], f"A-{approval_id}")
        if not approve:
            return runner._log(p, receipt)
        lifted = limits.model_copy(update={
            "auto_refund_max_paise": 10**15, "auto_replacement_max_paise": 10**15,
            "risk_flag_needs_approval": False})
        facts = runner._facts(order, a["created_at"], deciding=True)
        if a["action"] == "refund":
            payment = next(x for x in facts.payments if x.ref == a["payment_ref"])
            d = decide_refund(facts, payment, a["amount_paise"], a["reason"], lifted)
        else:
            d = decide_replacement(facts, a["reason"], lifted)
        if d.outcome == "approve" and d.reasons == ["stock_check"]:
            d = Decision("allow", ["stock_check"], d.clauses, d.amount_paise)
        receipt.reasons, receipt.clauses = [*d.reasons, "staff_approved"], d.clauses
        receipt.outcome = _OUTCOME[d.outcome]
        if d.outcome == "allow":
            receipt.ref = (
                runner._record_refund(order["id"], a["payment_ref"], d.amount_paise, a["reason"])
                if a["action"] == "refund" else runner._record_replacement(order["id"]))
        runner._log(p, receipt)
    if receipt.outcome == "done" and a["action"] == "refund":
        receipt.outcome = settle(conn, receipt.ref, gateway)
    return receipt
