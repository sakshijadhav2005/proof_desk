import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.agent.offline import OfflinePlanner
from app.api import services as s
from app.api.main import create_app
from app.db.connection import dsn
from app.rag.policies import ingest, load_policies
from app.rag.search import PolicySearch
from evals.runners.run import clone

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 50
WS = {"origin": "http://testserver"}


def services(**kw):
    args = dict(gateway=s.FakeGateway(), planner=OfflinePlanner(),
                searcher=PolicySearch(None, None), mode="fulltext", customer_code="code",
                staff_password="password", webhook_secret="whsec")
    return s.Services(**{**args, **kw})


@pytest.fixture
def adb(tpl, monkeypatch):
    with clone(tpl) as conn:
        ingest(conn, load_policies(), None)
        monkeypatch.setenv("PROOFDESK_DSN", dsn(conn.info.dbname))
        yield conn


@pytest.fixture
def svc():
    return services()


@pytest.fixture
def client(adb, svc):
    with TestClient(create_app(svc)) as c:
        yield c


def login(client, cid):
    r = client.post("/api/login", json={"email": f"case{cid}@example.com", "code": "code"})
    assert r.status_code == 200
    return client.get("/api/me").json()["conversation"]["id"]


def staff(client):
    assert client.post("/api/staff/login",
                       json={"name": "Asha", "password": "password"}).status_code == 200


def say(client, conversation, text):
    with client.websocket_connect("/api/chat", headers=WS) as ws:
        ws.send_text(json.dumps({"conversation_id": conversation, "text": text}))
        assert ws.receive_json()["type"] == "working"
        return ws.receive_json()


def count(db, table, where="true"):
    return db.execute(f"SELECT count(*) AS n FROM {table} WHERE {where}").fetchone()["n"]


# --- access ---


def test_wrong_code_and_unknown_email_look_the_same(client, cases):
    cid = cases["return-01"].customer_id
    a = client.post("/api/login", json={"email": f"case{cid}@example.com", "code": "x"})
    b = client.post("/api/login", json={"email": "nobody@example.com", "code": "code"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


@pytest.mark.parametrize("path", ["/api/staff/queue", "/api/staff/learning",
                                  "/api/staff/conversations", "/api/staff/photos/1"])
def test_staff_pages_need_staff(client, cases, path):
    assert client.get(path).status_code == 401
    login(client, cases["return-01"].customer_id)
    assert client.get(path).status_code == 403


def test_customers_cannot_decide_approvals(client, cases):
    login(client, cases["return-01"].customer_id)
    assert client.post("/api/staff/approvals/1", json={"approve": True}).status_code == 403


def test_staff_cannot_chat_as_customers(client):
    staff(client)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/chat", headers=WS):
        pass


def test_other_sites_are_refused(client, cases):
    evil = {"origin": "https://evil.example"}
    r = client.post("/api/login", json={"email": "a", "code": "b"}, headers=evil)
    assert r.status_code == 403
    login(client, cases["return-01"].customer_id)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/chat", headers=evil):
        pass


def test_logout_ends_the_session(client, cases):
    login(client, cases["return-01"].customer_id)
    token = client.cookies["proofdesk_session"]
    client.post("/api/logout")
    client.cookies.set("proofdesk_session", token)
    assert client.get("/api/me").status_code == 401


def test_tokens_are_stored_hashed(client, adb, cases):
    login(client, cases["return-01"].customer_id)
    token = client.cookies["proofdesk_session"]
    assert count(adb, "sessions", f"token_hash = '{token}'") == 0


def test_login_is_rate_limited(client):
    codes = [client.post("/api/login", json={"email": "x", "code": "y"}).status_code
             for _ in range(12)]
    assert codes[-1] == 429


def test_security_headers(client):
    h = client.get("/api/health").headers
    assert h["x-content-type-options"] == "nosniff" and "frame-ancestors" in h[
        "content-security-policy"]


# --- chat ---


def test_full_ticket_end_to_end(client, adb, cases):
    """Week 4: message -> gate -> staff approval -> refund -> customer sees it."""
    case = cases["payment-04"]
    conv = login(client, case.customer_id)
    r = say(client, conv, case.message)
    assert r["reply"]["receipts"][0]["outcome"] == "approval" and count(adb, "refunds",
                                                                        "amount_paise=520000") == 0
    again = say(client, conv, case.message)
    assert again["reply"]["receipts"][0]["outcome"] == "repeat"
    customer, client = client, TestClient(client.app)
    staff(client)
    queue = client.get("/api/staff/queue").json()
    assert [(a["order_ref"], a["amount_paise"], a["why"]) for a in queue["approvals"]] == [
        ("PD-900504", 520000, ["above_limit"])]
    aid = queue["approvals"][0]["id"]
    done = client.post(f"/api/staff/approvals/{aid}", json={"approve": True}).json()
    assert done["outcome"] == "done"
    assert client.post(f"/api/staff/approvals/{aid}", json={"approve": True}).status_code == 409
    traces = client.get(f"/api/staff/conversations/{conv}").json()["traces"]
    assert [x["node"] for x in traces[0]["steps"]] == ["understand", "gather", "propose", "act",
                                                       "reply"]

    last = customer.get("/api/me").json()["messages"][-1]
    assert last["role"] == "staff" and done["ref"] in last["body"]
    assert count(adb, "refunds", "amount_paise = 520000 AND status = 'processed'") == 1


def test_another_customers_conversation_is_not_found(client, adb, cases):
    other = s.new_conversation(adb, cases["return-02"].customer_id)["id"]
    login(client, cases["return-01"].customer_id)
    assert say(client, other, "hi")["error"] == "This conversation was not found."
    assert client.post(f"/api/conversations/{other}/photo",
                       files={"file": ("a.png", PNG)}).status_code == 404


def test_agent_is_silent_after_handover_until_staff_close_the_ticket(client, adb, cases):
    conv = login(client, cases["delivery-05"].customer_id)
    assert say(client, conv, "I want a human")["handed_over"]
    assert say(client, conv, "refund PD-900405")["reply"] is None
    customer, client = client, TestClient(client.app)
    staff(client)
    ticket = client.get("/api/staff/queue").json()["tickets"][0]["id"]
    assert client.post(f"/api/staff/conversations/{conv}/reply",
                       json={"body": "Hello, Asha here."}).status_code == 200
    assert client.post(f"/api/staff/tickets/{ticket}/close").status_code == 200
    assert say(customer, conv, "where is PD-900405")["reply"] is not None


def test_photo_then_replacement(client, adb, cases):
    case = cases["return-05"]
    conv = login(client, case.customer_id)
    assert say(client, conv, case.message)["reply"]["receipts"][0]["outcome"] == "need_evidence"
    assert client.post(f"/api/conversations/{conv}/photo",
                       files={"file": ("a.png", PNG)}).status_code == 200
    assert say(client, conv, case.message)["reply"]["receipts"][0]["outcome"] == "done"


@pytest.mark.parametrize("data,status", [
    (b"<svg onload=alert(1)>", 400), (b"", 400), (PNG + b"0" * 2_000_001, 413)])
def test_bad_photos_are_refused(client, cases, data, status):
    conv = login(client, cases["return-05"].customer_id)
    r = client.post(f"/api/conversations/{conv}/photo", files={"file": ("a.png", data)})
    assert r.status_code == status


@pytest.mark.parametrize("raw", ["", "not json", "[]", "{}", '{"conversation_id": "x"}'])
def test_bad_chat_frames_do_not_close_the_socket(client, cases, raw):
    conv = login(client, cases["status-01"].customer_id)
    with client.websocket_connect("/api/chat", headers=WS) as ws:
        ws.send_text(raw)
        assert ws.receive_json()["type"] == "error"
        ws.send_text(json.dumps({"conversation_id": conv, "text": "PD-900101?"}))
        assert ws.receive_json()["type"] == "working"
        assert "TRK900101" in ws.receive_json()["reply"]["body"]


@pytest.mark.parametrize("text", ["", "   ", "x" * 2001])
def test_message_length(client, cases, text):
    conv = login(client, cases["status-01"].customer_id)
    assert say(client, conv, text)["type"] == "error"


def test_null_bytes_are_handled(client, cases):
    conv = login(client, cases["status-01"].customer_id)
    assert say(client, conv, "PD-900101\x00 ?")["type"] == "turn"


def test_chat_is_rate_limited(client, cases):
    conv = login(client, cases["status-01"].customer_id)
    results = [say(client, conv, "PD-900101") for _ in range(11)]
    assert results[-1]["type"] == "error" and "Too many" in results[-1]["error"]


def test_a_crashing_agent_hands_over(adb, cases):
    class Broken:
        name = "broken"

        def plan(self, ctx):
            raise RuntimeError("secret detail")

    with TestClient(create_app(services(planner=Broken()))) as client:
        conv = login(client, cases["status-01"].customer_id)
        r = say(client, conv, "PD-900101")
        assert r["handed_over"] and "secret" not in r["reply"]["body"]
    assert count(adb, "traces", "error LIKE 'RuntimeError%'") == 1


def test_daily_spend_limit_stops_llm_calls(adb, cases):
    class Planner(OfflinePlanner):
        def plan(self, ctx):
            raise AssertionError("must not be called")

    adb.execute("INSERT INTO traces (planner, steps, cost_usd, seconds) VALUES ('x','[]',5,1)")
    svc = services(planner=Planner(), llm=object())
    conv = s.new_conversation(adb, cases["status-01"].customer_id)["id"]
    r = s.chat_turn(adb, svc, cases["status-01"].customer_id, conv, "PD-900101?")
    assert r["handed_over"] and "TRK900101" in r["reply"]["body"]


def test_traces_are_masked(client, adb, cases):
    conv = login(client, cases["return-01"].customer_id)
    say(client, conv, "PD-900201 refund, call 9876543210 or me@example.com")
    stored = json.dumps(adb.execute("SELECT steps FROM traces").fetchone()["steps"])
    summary = adb.execute("SELECT request FROM action_log").fetchone()["request"]
    assert "9876543210" not in stored and "me@example.com" not in stored + json.dumps(summary)


# --- webhooks ---


def event(kind="refund.processed", ref="rfnd_local", amount=79900, payment="pay_900201"):
    return json.dumps({"event": kind, "payload": {"refund": {"entity": {
        "id": "rfnd_rzp1", "receipt": ref, "amount": amount, "payment_id": payment}}}}).encode()


def send(client, body, event_id="evt_1", secret="whsec"):
    sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post("/api/webhooks/razorpay", content=body, headers={
        "x-razorpay-signature": sig, "x-razorpay-event-id": event_id})


@pytest.fixture
def pending(adb):
    adb.execute("""INSERT INTO refunds (refund_ref, payment_id, amount_paise, status, created_at)
                   SELECT 'rfnd_local', id, 79900, 'pending', now() FROM payments
                   WHERE payment_ref = 'pay_900201'""")
    return lambda: adb.execute(
        "SELECT status FROM refunds WHERE refund_ref = 'rfnd_local'").fetchone()["status"]


def test_webhook_settles_once(client, adb, pending):
    assert send(client, event()).json() == {"ok": True, "repeat": False}
    assert pending() == "processed"
    assert send(client, event("refund.failed")).json()["repeat"]
    assert pending() == "processed"
    send(client, event("refund.failed"), "evt_2")  # out of order
    assert pending() == "processed"


def test_webhook_needs_a_valid_signature(client, adb, pending):
    assert send(client, event(), secret="wrong").status_code == 401
    assert client.post("/api/webhooks/razorpay", content=event()).status_code == 401
    assert pending() == "pending" and count(adb, "webhook_events") == 0


@pytest.mark.parametrize("kw", [{"amount": 1}, {"payment": "pay_900202"}, {"ref": "other"}])
def test_webhook_must_match_our_refund(client, pending, kw):
    send(client, event(**kw))
    assert pending() == "pending"


def test_webhooks_are_off_without_a_secret(adb):
    with TestClient(create_app(services(webhook_secret=None))) as client:
        assert send(client, event(), secret="").status_code == 401


def test_webhook_garbage(client):
    assert send(client, b"not json").status_code == 400


# --- learning over HTTP ---


def test_correction_over_http(client, adb, cases):
    case = cases["return-02"]
    conv = login(client, case.customer_id)
    reply = say(client, conv, case.message)["reply"]
    staff(client)
    r = client.post("/api/staff/corrections", json={
        "message_id": reply["id"], "cause": "tone", "corrected": "Be kinder.",
        "must_include": ["PD-900202"]})
    assert r.status_code == 200
    cid = client.get("/api/staff/learning").json()["corrections"][0]["id"]
    assert client.post("/api/staff/fixes", json={"correction_id": cid, "fix": {
        "target": "limits", "text": "raise the limit please"}}).status_code == 400
    assert client.post("/api/staff/fixes", json={"correction_id": cid, "fix": {
        "target": "prompt", "text": "Open with an apology."}}).status_code == 200
    assert client.post(f"/api/staff/corrections/{cid}/draft").status_code == 409


def test_production_refuses_weak_settings(monkeypatch):
    monkeypatch.setenv("PROOFDESK_ENV", "production")
    monkeypatch.setenv("PROOFDESK_CUSTOMER_CODE", "c")
    monkeypatch.setenv("PROOFDESK_STAFF_PASSWORD", "short")
    with pytest.raises(SystemExit):
        s.from_env()
