"""HTTP and WebSocket endpoints.

    uv run uvicorn app.api.main:app --port 8000
"""

import asyncio
import contextlib
import json
import logging
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

import anyio.to_thread
import psycopg
from fastapi import Depends, FastAPI, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from app.actions.gateway import verify_signature
from app.actions.runner import NotPending, decide_approval, settle_pending
from app.api import services as s
from app.clock import store_now
from app.db.connection import connect
from app.learning import loop
from app.learning.fixes import FixRejected

COOKIE = "proofdesk_session"
WEB = Path(__file__).resolve().parents[3] / "web" / "dist"
log = logging.getLogger("proofdesk")


def db():
    with connect(autocommit=True) as conn:
        yield conn


Conn = Annotated[psycopg.Connection, Depends(db)]


class Login(BaseModel):
    email: str = Field(max_length=200)
    code: str = Field(max_length=200)


class StaffLogin(BaseModel):
    name: str = Field(min_length=2, max_length=60)
    password: str = Field(max_length=200)


class Decide(BaseModel):
    approve: bool


class StaffReply(BaseModel):
    body: str = Field(min_length=1, max_length=2000)


class Correction(BaseModel):
    message_id: int
    cause: Literal["retrieval", "policy", "tool", "reasoning", "language", "tone"]
    corrected: str = Field(min_length=1, max_length=2000)
    expected_effects: list[str] = Field(default=[], max_length=5)
    must_include: list[str] = Field(default=[], max_length=5)
    right_clause: str | None = None


class NewFix(BaseModel):
    correction_id: int
    fix: dict


def create_app(svc: s.Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.svc = svc or await anyio.to_thread.run_sync(s.from_env)
        task = asyncio.create_task(_settle_forever(app))
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    app = FastAPI(title="ProofDesk", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD") and not request.url.path.startswith(
                "/api/webhooks/") and not _origin_ok(request.headers, request.app.state.svc):
            return JSONResponse({"error": "Request from another site."}, 403)
        response = await call_next(request)
        response.headers.update({
            "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
                                       "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"})
        return response

    @app.exception_handler(s.ServiceError)
    async def service_error(_, e: s.ServiceError):
        return JSONResponse({"error": e.message}, e.status)

    @app.exception_handler(loop.LoopError)
    @app.exception_handler(FixRejected)
    async def loop_error(_, e: Exception):
        return JSONResponse({"error": str(e)}, 400)

    _customer_routes(app)
    _staff_routes(app)
    _webhooks(app)

    @app.get("/api/health")
    def health(conn: Conn):
        conn.execute("SELECT 1")
        return {"ok": True}

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


async def _settle_forever(app: FastAPI) -> None:
    def once():
        with connect(autocommit=True) as conn:
            settle_pending(conn, app.state.svc.gateway)

    while True:
        await asyncio.sleep(60)
        try:
            await anyio.to_thread.run_sync(once)
        except Exception:
            log.exception("settling pending refunds failed")


def _origin_ok(headers, svc: s.Services) -> bool:
    origin = headers.get("origin")
    if origin is None:
        return True  # not a browser; the SameSite=Strict cookie covers the rest
    return origin.split("://", 1)[-1] == headers.get("host") or origin in svc.origins


def _svc(request: Request) -> s.Services:
    return request.app.state.svc


Svc = Annotated[s.Services, Depends(_svc)]


def _session(request: Request, conn: Conn) -> s.Session:
    found = s.get_session(conn, request.cookies.get(COOKIE))
    if found is None:
        raise s.ServiceError(401, "Sign in first.")
    return found


def customer(session: Annotated[s.Session, Depends(_session)]) -> int:
    if session.role != "customer":
        raise s.ServiceError(403, "This is for customers.")
    return session.customer_id


def staff(session: Annotated[s.Session, Depends(_session)]) -> str:
    if session.role != "staff":
        raise s.ServiceError(403, "This is for staff.")
    return session.staff_name


Customer = Annotated[int, Depends(customer)]
Staff = Annotated[str, Depends(staff)]


def _set_cookie(response: Response, svc: s.Services, token: str) -> None:
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict",
                        secure=svc.secure_cookies, max_age=s.SESSION_HOURS * 3600)


# --- customer ---------------------------------------------------------------


def _customer_routes(app: FastAPI) -> None:
    @app.post("/api/login")
    def login(body: Login, request: Request, response: Response, conn: Conn, svc: Svc):
        s.rate_limit(conn, f"login:{request.client.host}", s.LOGINS_PER_MINUTE)
        row = conn.execute("SELECT id FROM customers WHERE email = %s",
                           (body.email.strip().lower(),)).fetchone()
        # The same answer for a wrong code and an unknown email.
        if not s.same(body.code, svc.customer_code) or row is None:
            raise s.ServiceError(401, "That email and code do not match.")
        _set_cookie(response, svc, s.new_session(conn, "customer", row["id"], None))
        return {"ok": True}

    @app.post("/api/logout")
    def logout(request: Request, response: Response, conn: Conn):
        s.end_session(conn, request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    def me(cid: Customer, conn: Conn, svc: Svc):
        who = conn.execute("SELECT name, language FROM customers WHERE id = %s",
                           (cid,)).fetchone()
        conv = s.open_conversation(conn, cid)
        orders = conn.execute(
            """SELECT order_ref, status, total_paise, placed_at FROM orders
               WHERE customer_id = %s ORDER BY placed_at DESC LIMIT 6""", (cid,)).fetchall()
        return {**who, "conversation": conv, "messages": s.messages(conn, conv["id"]),
                "orders": orders, "planner": svc.planner.name}

    @app.post("/api/conversations")
    def new(cid: Customer, conn: Conn):
        s.rate_limit(conn, f"new:{cid}", 5)
        return s.new_conversation(conn, cid)

    @app.post("/api/conversations/{conversation_id}/photo")
    def photo(conversation_id: int, file: UploadFile, cid: Customer, conn: Conn):
        s.rate_limit(conn, f"photo:{cid}", 10)
        s.save_photo(conn, cid, conversation_id, file.file.read(s.PHOTO_MAX_BYTES + 1))
        return {"ok": True}

    @app.websocket("/api/chat")
    async def chat(ws: WebSocket):
        svc: s.Services = ws.app.state.svc
        origin = ws.headers.get("origin")
        if origin is None or not _origin_ok(ws.headers, svc):
            await ws.close(4403)
            return
        token = ws.cookies.get(COOKIE)

        def turn(conversation_id: int, text: str) -> dict:
            with connect(autocommit=True) as conn:
                session = s.get_session(conn, token)  # again each turn: it may have expired
                if session is None or session.role != "customer":
                    raise s.ServiceError(401, "Sign in first.")
                return s.chat_turn(conn, svc, session.customer_id, conversation_id, text)

        def allowed() -> bool:
            with connect(autocommit=True) as conn:
                session = s.get_session(conn, token)
                return session is not None and session.role == "customer"

        if not await anyio.to_thread.run_sync(allowed):
            await ws.close(4401)
            return
        await ws.accept()
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    data = json.loads(raw) if len(raw) < 10_000 else None
                    conversation_id, text = int(data["conversation_id"]), str(data["text"])
                except (ValueError, TypeError, KeyError):
                    await ws.send_json({"type": "error", "error": "Message not understood."})
                    continue
                await ws.send_json({"type": "working"})
                try:
                    result = await anyio.to_thread.run_sync(partial(turn, conversation_id, text))
                    await ws.send_text(json.dumps({"type": "turn", **result}, default=str))
                except s.ServiceError as e:
                    await ws.send_json({"type": "error", "error": e.message})
                except Exception:
                    log.exception("chat turn failed")
                    await ws.send_json({"type": "error",
                                        "error": "The message could not be handled. Try again."})
        except WebSocketDisconnect:
            pass


# --- staff ------------------------------------------------------------------


def _staff_routes(app: FastAPI) -> None:
    @app.post("/api/staff/login")
    def login(body: StaffLogin, request: Request, response: Response, conn: Conn, svc: Svc):
        s.rate_limit(conn, f"staff:{request.client.host}", s.LOGINS_PER_MINUTE)
        if not s.same(body.password, svc.staff_password):
            raise s.ServiceError(401, "That password is not right.")
        _set_cookie(response, svc, s.new_session(conn, "staff", None, body.name.strip()))
        return {"ok": True}

    @app.get("/api/staff/queue")
    def queue(name: Staff, conn: Conn, svc: Svc):
        approvals = conn.execute(
            """SELECT a.id, a.action, a.amount_paise, a.reason, a.created_at, a.conversation_id,
                      o.order_ref, o.status AS order_status, o.total_paise, p.payment_ref,
                      c.name AS customer, c.risk_flag,
                      (SELECT l.result->'reasons' FROM action_log l
                       WHERE l.result->>'ref' = 'A-' || a.id AND l.decision = 'approve'
                       ORDER BY l.id LIMIT 1) AS why
               FROM approvals a JOIN orders o ON o.id = a.order_id
               JOIN customers c ON c.id = a.customer_id
               LEFT JOIN payments p ON p.id = a.payment_id
               WHERE a.status = 'pending' ORDER BY a.id""").fetchall()
        tickets = conn.execute(
            """SELECT t.id, t.kind, t.summary, t.conversation_id, t.created_at, o.order_ref,
                      c.name AS customer
               FROM tickets t JOIN customers c ON c.id = t.customer_id
               LEFT JOIN orders o ON o.id = t.order_id
               WHERE t.status = 'open' ORDER BY t.id""").fetchall()
        pickups = conn.execute(
            """SELECT k.id, o.order_ref, k.created_at FROM return_pickups k
               JOIN orders o ON o.id = k.order_id WHERE k.status = 'to_arrange'
               ORDER BY k.id""").fetchall()
        stuck = conn.execute("SELECT count(*) AS n FROM refunds WHERE status = 'pending'")
        return {"staff": name, "approvals": approvals, "tickets": tickets, "pickups": pickups,
                "pending_refunds": stuck.fetchone()["n"], "gateway": svc.gateway.name,
                "planner": svc.planner.name, "search": svc.mode,
                "spent_today_usd": s.spent_today(conn)}

    @app.post("/api/staff/approvals/{approval_id}")
    def decide(approval_id: int, body: Decide, name: Staff, conn: Conn, svc: Svc):
        try:
            receipt = decide_approval(conn, approval_id, body.approve, name, svc.gateway)
        except NotPending:
            raise s.ServiceError(409, "This request was already decided.") from None
        row = conn.execute("""SELECT a.conversation_id, c.language FROM approvals a
                              JOIN customers c ON c.id = a.customer_id WHERE a.id = %s""",
                           (approval_id,)).fetchone()
        if row["conversation_id"]:
            from app.agent.planner import describe
            s.add_message(conn, row["conversation_id"], "staff",
                          describe([receipt], row["language"]), [receipt.as_dict()])
        return receipt.as_dict()

    @app.post("/api/staff/tickets/{ticket_id}/close")
    def close_ticket(ticket_id: int, name: Staff, conn: Conn):
        with conn.transaction():
            row = conn.execute("""UPDATE tickets SET status = 'closed'
                                  WHERE id = %s AND status = 'open'
                                  RETURNING kind, conversation_id""", (ticket_id,)).fetchone()
            if row is None:
                raise s.ServiceError(409, "This ticket is already closed.")
            if row["kind"] == "escalation" and row["conversation_id"]:
                conn.execute("UPDATE conversations SET handed_over = false WHERE id = %s",
                             (row["conversation_id"],))
        return {"ok": True}

    @app.post("/api/staff/pickups/{pickup_id}/arranged")
    def arranged(pickup_id: int, name: Staff, conn: Conn):
        conn.execute("UPDATE return_pickups SET status = 'arranged' WHERE id = %s", (pickup_id,))
        return {"ok": True}

    @app.get("/api/staff/conversations")
    def conversations(name: Staff, conn: Conn):
        return conn.execute(
            """SELECT c.id, c.handed_over, k.name AS customer, k.language,
                      (SELECT body FROM messages m WHERE m.conversation_id = c.id
                       ORDER BY m.id DESC LIMIT 1) AS last,
                      (SELECT count(*) FROM messages m WHERE m.conversation_id = c.id) AS n
               FROM conversations c JOIN customers k ON k.id = c.customer_id
               WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)
               ORDER BY c.id DESC LIMIT 50""").fetchall()

    @app.get("/api/staff/conversations/{conversation_id}")
    def conversation(conversation_id: int, name: Staff, conn: Conn):
        head = conn.execute(
            """SELECT c.id, c.handed_over, k.name AS customer, k.language, k.risk_flag
               FROM conversations c JOIN customers k ON k.id = c.customer_id
               WHERE c.id = %s""", (conversation_id,)).fetchone()
        if head is None:
            raise s.ServiceError(404, "This conversation was not found.")
        traces = conn.execute(
            """SELECT id, planner, steps, cost_usd, seconds, error, created_at FROM traces
               WHERE conversation_id = %s ORDER BY id""", (conversation_id,)).fetchall()
        photos = conn.execute("SELECT id FROM attachments WHERE conversation_id = %s ORDER BY id",
                              (conversation_id,)).fetchall()
        return {**head, "messages": s.messages(conn, conversation_id), "traces": traces,
                "photos": [p["id"] for p in photos]}

    @app.get("/api/staff/photos/{photo_id}")
    def photo(photo_id: int, name: Staff, conn: Conn):
        row = conn.execute("SELECT media_type, data FROM attachments WHERE id = %s",
                           (photo_id,)).fetchone()
        if row is None:
            raise s.ServiceError(404, "This photo was not found.")
        return Response(bytes(row["data"]), media_type=row["media_type"])

    @app.post("/api/staff/conversations/{conversation_id}/reply")
    def reply(conversation_id: int, body: StaffReply, name: Staff, conn: Conn):
        if not conn.execute("SELECT 1 FROM conversations WHERE id = %s",
                            (conversation_id,)).fetchone():
            raise s.ServiceError(404, "This conversation was not found.")
        return s.add_message(conn, conversation_id, "staff", body.body)

    @app.get("/api/staff/learning")
    def learning(name: Staff, conn: Conn):
        corrections = conn.execute(
            """SELECT c.id, c.cause, c.corrected, c.staff, c.case_id, m.body AS reply, e.spec
               FROM corrections c JOIN messages m ON m.id = c.message_id
               LEFT JOIN eval_cases e ON e.id = c.case_id ORDER BY c.id DESC""").fetchall()
        fixes = conn.execute(
            """SELECT f.id, f.correction_id, f.target, f.payload, f.status, f.verdict, f.author,
                      r.id AS release_id, r.approved_by
               FROM proposed_fixes f
               LEFT JOIN releases r ON r.fix_id = f.id AND r.rolled_back_at IS NULL
               ORDER BY f.id DESC""").fetchall()
        return {"corrections": corrections, "fixes": fixes}

    @app.post("/api/staff/corrections")
    def correct(body: Correction, name: Staff, conn: Conn):
        return {"case_id": loop.add_correction(
            conn, body.message_id, body.cause, body.corrected, name, body.expected_effects,
            body.must_include, body.right_clause)}

    @app.post("/api/staff/corrections/{correction_id}/draft")
    def draft(correction_id: int, name: Staff, conn: Conn, svc: Svc):
        if svc.llm is None:
            raise s.ServiceError(409, "Drafting needs a Claude key. Write the fix yourself.")
        if s.spent_today(conn) >= svc.daily_spend_usd:
            raise s.ServiceError(429, "Today's spending limit is reached.")
        return loop.draft_fix(conn, svc.llm, correction_id)

    @app.post("/api/staff/fixes")
    def propose(body: NewFix, name: Staff, conn: Conn):
        return {"id": loop.propose_fix(conn, body.correction_id, body.fix, name)}

    @app.post("/api/staff/fixes/{fix_id}/test")
    def test(fix_id: int, name: Staff, conn: Conn, svc: Svc):
        return loop.test_fix(conn, fix_id, svc.planner, svc.searcher, svc.mode, svc.embedder)

    @app.post("/api/staff/fixes/{fix_id}/approve")
    def approve(fix_id: int, name: Staff, conn: Conn):
        return {"release_id": loop.approve_fix(conn, fix_id, name)}

    @app.post("/api/staff/releases/{release_id}/rollback")
    def rollback(release_id: int, name: Staff, conn: Conn):
        loop.rollback(conn, release_id)
        return {"ok": True}


# --- webhooks ---------------------------------------------------------------


def _webhooks(app: FastAPI) -> None:
    @app.post("/api/webhooks/razorpay")
    async def razorpay(request: Request):
        svc: s.Services = request.app.state.svc
        if int(request.headers.get("content-length") or 0) > 200_000:
            return JSONResponse({"error": "Too large."}, 413)
        body = await request.body()  # the signature covers the raw bytes
        signature = request.headers.get("x-razorpay-signature", "")
        if not svc.webhook_secret or not verify_signature(body, signature, svc.webhook_secret):
            return JSONResponse({"error": "Bad signature."}, 401)
        event_id = request.headers.get("x-razorpay-event-id")
        try:
            event = json.loads(body)
            kind = str(event["event"])
        except (ValueError, KeyError, TypeError):
            event_id = None
        if not event_id:
            return JSONResponse({"error": "Not a Razorpay event."}, 400)
        fresh = await anyio.to_thread.run_sync(partial(_record_event, event_id, kind, event))
        return {"ok": True, "repeat": not fresh}


def _record_event(event_id: str, kind: str, event: dict) -> bool:
    """One transaction: the event is stored and applied together, or not at all."""
    with connect() as conn:
        new = conn.execute(
            """INSERT INTO webhook_events (event_id, event_type, payload, received_at)
               VALUES (%s, %s, %s, %s) ON CONFLICT (event_id) DO NOTHING RETURNING id""",
            (event_id, kind, Jsonb(event), store_now())).fetchone()
        if new is None:
            return False
        status = {"refund.processed": "processed", "refund.failed": "failed"}.get(kind)
        refund = (event.get("payload") or {}).get("refund", {}).get("entity", {})
        if status and refund.get("id"):
            # Only a pending refund moves, and only if the amount and payment match ours.
            conn.execute(
                """UPDATE refunds r SET status = %s, gateway_ref = coalesce(r.gateway_ref, %s)
                   FROM payments p WHERE p.id = r.payment_id AND r.status = 'pending'
                     AND (r.gateway_ref = %s OR (r.gateway_ref IS NULL AND r.refund_ref = %s))
                     AND r.amount_paise = %s AND p.payment_ref = %s""",
                (status, refund["id"], refund["id"], refund.get("receipt"),
                 refund.get("amount"), refund.get("payment_id")))
        return True


app = create_app()
