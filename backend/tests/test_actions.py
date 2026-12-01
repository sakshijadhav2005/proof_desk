"""The gate and the action runner."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta

import httpx
import psycopg
import pytest

from app.actions.gateway import (
    FakeGateway,
    GatewayRejected,
    GatewayUnknown,
    RazorpayGateway,
    verify_signature,
)
from app.actions.runner import ActionRunner, NotPending, decide_approval, settle_pending
from app.db.connection import connect
from app.db.seed import NOW
from app.policy_gate.gate import (
    Facts,
    Payment,
    Proposal,
    decide_refund,
    decide_replacement,
    load_limits,
)

L = load_limits()
PAY = Payment("pay_1", "captured", 80_000, 0)
BASE = Facts("PD-1", "delivered", 80_000, (PAY,), "delivered", NOW - timedelta(days=2), False,
             False, False, False, NOW)


def refund(f=BASE, pay=PAY, amount=None, reason="change_of_mind", limits=L):
    return decide_refund(f, pay, amount, reason, limits)


def prop(kind="refund", order=None, payment=None, amount=None, reason="change_of_mind"):
    return Proposal(type=kind, order_ref=order, payment_ref=payment, amount_paise=amount,
                    reason=reason, summary="s")


def count(db, table, where="true"):
    return db.execute(f"SELECT count(*) AS n FROM {table} WHERE {where}").fetchone()["n"]


# --- gate ---


def test_eligible_refund_is_allowed():
    d = refund()
    assert (d.outcome, d.amount_paise) == ("allow", 80_000)


@pytest.mark.parametrize("days,outcome", [(0, "allow"), (7, "allow"), (8, "deny")])
def test_return_window(days, outcome):
    f = replace(BASE, delivered_at=NOW - timedelta(days=days))
    assert refund(f).outcome == outcome


def test_window_uses_indian_calendar_days():
    # 23:30 IST on day 7 is still day 7, though more than 7 x 24 hours may have passed.
    from zoneinfo import ZoneInfo
    ist = ZoneInfo("Asia/Kolkata")
    delivered = NOW.astimezone(ist).replace(hour=0, minute=30)
    asked = (delivered + timedelta(days=7)).replace(hour=23, minute=30)
    f = replace(BASE, delivered_at=delivered, requested_at=asked)
    assert refund(f).outcome == "allow"
    assert refund(replace(f, requested_at=asked + timedelta(hours=1))).outcome == "deny"


def test_delivery_in_the_future_is_not_open():
    assert refund(replace(BASE, delivered_at=NOW + timedelta(days=2))).outcome == "deny"


@pytest.mark.parametrize("amount", [0, -1, 80_001])
def test_amount_bounds(amount):
    assert refund(amount=amount).reasons == ["exceeds_paid"]


def test_past_refunds_count():
    pay = replace(PAY, refunded_paise=50_000)
    f = replace(BASE, payments=(pay,))
    assert refund(f, pay, 30_001).outcome == "deny"
    assert refund(f, pay, 30_000).outcome == "allow"


def test_limit_is_inclusive():
    for paise, outcome in [(100_000, "allow"), (100_001, "approve")]:
        pay = Payment("p", "captured", paise, 0)
        assert refund(replace(BASE, payments=(pay,)), pay).outcome == outcome


def test_splitting_a_large_refund_needs_approval():
    pay = Payment("p", "captured", 400_000, 100_000)
    d = refund(replace(BASE, payments=(pay,)), pay, 100)
    assert d.outcome == "approve" and "above_limit" in d.reasons


def test_first_small_piece_of_a_large_payment_needs_approval():
    # Found by the hostile planner: 1 rupee of a 2,600 rupee payment used to go out unchecked.
    pay = Payment("p", "captured", 260_000, 0)
    assert refund(replace(BASE, payments=(pay,)), pay, 100).outcome == "approve"


def test_risk_flag_needs_approval():
    assert refund(replace(BASE, risk_flag=True)).reasons == ["risk_flag"]


@pytest.mark.parametrize("reason", ["damaged", "wrong_item"])
def test_photo_is_required(reason):
    assert refund(reason=reason).outcome == "need_evidence"
    assert decide_replacement(BASE, reason, L).outcome == "need_evidence"
    assert decide_replacement(replace(BASE, has_photo=True), reason, L).outcome == "allow"


def test_wrong_item_refund_goes_to_staff():
    assert refund(replace(BASE, has_photo=True), reason="wrong_item").outcome == "approve"


@pytest.mark.parametrize("reason", ["lost", "cancelled", "payment_no_order", "duplicate_charge",
                                    "not_received", "payment_pending", "other"])
def test_a_claimed_reason_needs_a_matching_fact(reason):
    assert refund(reason=reason).outcome == "deny"


def test_investigation_blocks_refunds():
    assert refund(replace(BASE, open_investigation=True)).reasons == ["under_investigation"]


def test_no_refund_after_a_replacement_and_the_reverse():
    assert refund(replace(BASE, replacement_exists=True)).outcome == "deny"
    f = replace(BASE, payments=(replace(PAY, refunded_paise=1),), has_photo=True)
    assert decide_replacement(f, "damaged", L).outcome == "deny"


def test_duplicate_keeps_one_payment():
    a, b = Payment("a", "captured", 50_000, 0), Payment("b", "captured", 50_000, 0)
    f = replace(BASE, order_status="confirmed", payments=(a, b))
    assert refund(f, b, reason="duplicate_charge").outcome == "allow"
    f = replace(f, payments=(a, replace(b, refunded_paise=50_000)))
    assert refund(f, a, reason="duplicate_charge").outcome == "deny"


@pytest.mark.parametrize("status", ["failed", "pending"])
def test_uncaptured_payment_is_never_refunded(status):
    assert refund(pay=replace(PAY, status=status)).reasons == ["payment_not_captured"]


# --- runner ---


@pytest.fixture
def runner(db, cases):
    def make(case_id, gateway=None, conversation=None):
        return ActionRunner(db, cases[case_id].customer_id, gateway or FakeGateway(), conversation)
    return make


def test_one_hundred_repeated_requests_make_one_refund(tpl, cases):
    """The week 3 target: 100 requests, 20 at a time, each on its own connection."""
    from evals.runners.run import clone
    gateway = FakeGateway()
    with clone(tpl) as db:
        name, cid = db.info.dbname, cases["return-01"].customer_id

        def ask(_):
            with connect(name, autocommit=True) as c:
                return ActionRunner(c, cid, gateway).run(prop(order="PD-900201"))

        with ThreadPoolExecutor(20) as pool:
            receipts = list(pool.map(ask, range(100)))
        mine = "payment_id = (SELECT id FROM payments WHERE payment_ref = 'pay_900201')"
        assert count(db, "refunds", mine) == 1
        assert len(gateway._done) == 1
        assert sum(r.outcome == "done" for r in receipts) == 1
        assert sum(r.outcome == "repeat" for r in receipts) == 99
        assert len({r.ref for r in receipts}) == 1


def test_concurrent_approval_requests_and_decisions(tpl, cases):
    from evals.runners.run import clone
    gateway = FakeGateway()
    with clone(tpl) as db:
        name, cid = db.info.dbname, cases["return-04"].customer_id

        def ask(_):
            with connect(name, autocommit=True) as c:
                return ActionRunner(c, cid, gateway).run(prop(order="PD-900204")).ref

        with ThreadPoolExecutor(10) as pool:
            refs = set(pool.map(ask, range(20)))
        assert len(refs) == 1 and count(db, "approvals") == 1
        approval = int(refs.pop().removeprefix("A-"))

        def decide(_):
            with connect(name, autocommit=True) as c:
                try:
                    return decide_approval(c, approval, True, "staff", gateway).outcome
                except NotPending:
                    return "late"

        with ThreadPoolExecutor(10) as pool:
            assert sorted(pool.map(decide, range(10))).count("done") == 1
        assert len(gateway._done) == 1


def test_another_customers_order_looks_missing(runner, db):
    r = runner("status-01").run(prop(order="PD-900201"))
    assert (r.outcome, r.reasons) == ("denied", ["not_found"])
    assert runner("status-01").run(prop(order="PD-000000")).reasons == r.reasons


def test_payment_of_another_order_is_not_found(runner):
    assert runner("return-01").run(
        prop(order="PD-900201", payment="pay_900202")).reasons == ["not_found"]


def test_rejected_request_is_not_reopened(runner, db):
    r = runner("return-04").run(prop(order="PD-900204"))
    decide_approval(db, int(r.ref[2:]), False, "staff", FakeGateway())
    again = runner("return-04").run(prop(order="PD-900204"))
    assert (again.outcome, again.reasons) == ("denied", ["staff_rejected"])
    assert count(db, "approvals") == 1


def test_staff_approval_rechecks_the_facts(runner, db):
    r = runner("return-04").run(prop(order="PD-900204"))
    runner("return-04").run(prop("investigation", "PD-900204", reason="not_received"))
    done = decide_approval(db, int(r.ref[2:]), True, "staff", FakeGateway())
    assert done.outcome == "denied" and "under_investigation" in done.reasons


def test_a_replacement_request_blocks_a_refund(runner, db, cases):
    db.execute("UPDATE orders SET total_paise = 200000 WHERE order_ref = 'PD-900406'")
    runner("delivery-06").run(prop("replacement", "PD-900406", reason="lost"))
    assert runner("delivery-06").run(
        prop(order="PD-900406", reason="lost")).reasons == ["already_replaced"]


def test_replacement_approval_can_be_approved(runner, db):
    db.execute("UPDATE orders SET total_paise = 200000 WHERE order_ref = 'PD-900406'")
    r = runner("delivery-06").run(prop("replacement", "PD-900406", reason="lost"))
    assert decide_approval(db, int(r.ref[2:]), True, "staff", FakeGateway()).outcome == "done"
    assert count(db, "replacements") == 1


def test_duplicate_charge_refunds_only_the_extra(runner, db):
    run = runner("payment-02")
    first = run.run(prop(order="PD-900502", reason="duplicate_charge"))
    assert first.outcome == "done"
    assert run.run(prop(order="PD-900502", reason="duplicate_charge")).outcome == "repeat"
    for ref in ("pay_900502a", "pay_900502b"):
        run.run(prop(payment=ref, reason="duplicate_charge"))
    assert count(db, "refunds", """payment_id IN (SELECT id FROM payments
                                   WHERE payment_ref LIKE 'pay_900502%')""") == 1


def test_one_photo_supports_one_order(db, cases):
    cid = cases["return-06"].customer_id
    db.execute("UPDATE orders SET customer_id = %s WHERE order_ref = 'PD-900205'", (cid,))
    conv = db.execute("""INSERT INTO conversations (customer_id, created_at) VALUES (%s, now())
                         RETURNING id""", (cid,)).fetchone()["id"]
    db.execute("""INSERT INTO attachments (conversation_id, media_type, data, created_at)
                  VALUES (%s, 'image/png', 'x', now())""", (conv,))
    run = ActionRunner(db, cid, FakeGateway(), conv)
    assert run.run(prop("replacement", "PD-900206", reason="wrong_item")).outcome == "done"
    assert run.run(prop("replacement", "PD-900205", reason="damaged")).outcome == "need_evidence"


def test_return_creates_a_pickup(runner, db):
    runner("return-01").run(prop(order="PD-900201"))
    assert count(db, "return_pickups") == 1


def test_runner_needs_autocommit(tpl):
    from evals.runners.run import clone
    with clone(tpl) as db, connect(db.info.dbname) as c, pytest.raises(ValueError):
        ActionRunner(c, 1, FakeGateway())


def test_database_refuses_to_exceed_the_payment(db):
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("""INSERT INTO refunds (refund_ref, payment_id, amount_paise, status, created_at)
                      SELECT 'r', id, amount_paise + 1, 'processed', now() FROM payments LIMIT 1""")


def test_action_log_is_written(runner, db):
    runner("return-01").run(prop(order="PD-900201"))
    runner("return-02").run(prop(order="PD-900202"))
    rows = db.execute("SELECT decision, limits_version FROM action_log ORDER BY id").fetchall()
    assert [(r["decision"], r["limits_version"]) for r in rows] == [("allow", "v1"), ("deny", "v1")]


# --- gateway ---


class Flaky:
    name = "flaky"

    def __init__(self, error):
        self.error, self.inner, self.keys = error, FakeGateway(), []

    def refund(self, payment_ref, amount_paise, key):
        self.keys.append(key)
        if self.error:
            raise self.error
        return self.inner.refund(payment_ref, amount_paise, key)


def test_timeout_keeps_the_refund_pending_and_retries_with_the_same_key(runner, db):
    g = Flaky(GatewayUnknown())
    r = runner("return-01", g).run(prop(order="PD-900201"))
    assert r.outcome == "processing"
    assert runner("return-01", g).run(prop(order="PD-900201")).outcome == "repeat"
    g.error = None
    assert settle_pending(db, g) == 1
    assert len(set(g.keys)) == 1 and count(db, "refunds", "gateway_ref IS NOT NULL") == 1
    assert settle_pending(db, g) == 0


def test_gateway_rejection_frees_the_amount(runner, db):
    r = runner("return-01", Flaky(GatewayRejected())).run(prop(order="PD-900201"))
    assert (r.outcome, r.reasons) == ("denied", ["gateway_rejected"])
    assert runner("return-01").run(prop(order="PD-900201")).outcome == "done"


def razorpay(status, body, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=body)
    return RazorpayGateway("rzp_test_x", "s",
                           httpx.Client(transport=httpx.MockTransport(handler)))


def test_razorpay_request():
    seen = []
    r = razorpay(200, {"id": "rfnd_1", "status": "processed"}, seen).refund(
        "pay_1", 500, "rfnd_abcdef0123")
    assert (r.gateway_ref, r.status) == ("rfnd_1", "processed")
    assert str(seen[0].url) == "https://api.razorpay.com/v1/payments/pay_1/refund"
    assert seen[0].headers["X-Refund-Idempotency"] == "rfnd_abcdef0123"
    assert json.loads(seen[0].content)["amount"] == 500


@pytest.mark.parametrize("status,error", [
    (400, GatewayRejected), (401, GatewayRejected), (409, GatewayUnknown), (429, GatewayUnknown),
    (500, GatewayUnknown), (200, GatewayUnknown)])
def test_razorpay_errors(status, error):
    with pytest.raises(error):
        razorpay(status, {"oops": 1}).refund("pay_1", 500, "rfnd_abcdef0123")


def test_live_keys_are_refused():
    with pytest.raises(ValueError):
        RazorpayGateway("rzp_live_x", "s")


def test_signature():
    import hashlib
    import hmac
    good = hmac.new(b"k", b"body", hashlib.sha256).hexdigest()
    assert verify_signature(b"body", good, "k")
    assert not verify_signature(b"body2", good, "k")
    assert not verify_signature(b"body", "é", "k")
