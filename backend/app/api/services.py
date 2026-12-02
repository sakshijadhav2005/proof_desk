"""Settings, sessions, rate limits and one chat turn. No HTTP here."""

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import psycopg
from psycopg.types.json import Jsonb

from app.actions.gateway import FakeGateway, Gateway, RazorpayGateway
from app.actions.runner import ActionRunner
from app.agent.graph import MAX_MESSAGE, Agent, TurnInput
from app.agent.llm import LLM, AnthropicLLM, GeminiLLM, LLMError
from app.agent.masking import mask_pii
from app.agent.offline import OfflinePlanner
from app.agent.planner import LLMPlanner, Planner, say
from app.clock import store_now
from app.learning.fixes import live_config
from app.rag.models import load_for
from app.rag.search import Mode, PolicySearch

SESSION_HOURS = 8
MESSAGES_PER_MINUTE = 10
MESSAGES_PER_CONVERSATION = 40
PHOTO_MAX_BYTES = 2_000_000
PHOTOS_PER_CONVERSATION = 5
LOGINS_PER_MINUTE = 10


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


@dataclass
class Services:
    gateway: Gateway
    planner: Planner
    searcher: PolicySearch
    mode: Mode
    customer_code: str
    staff_password: str
    webhook_secret: str | None = None
    daily_spend_usd: float = 2.0
    secure_cookies: bool = False
    origins: set[str] = field(default_factory=set)
    embedder: object = None
    llm: LLM | None = None


def from_env() -> Services:
    """Planner: PROOFDESK_PLANNER=rules (default), gemini (free tier) or claude (paid).
    Search: PROOFDESK_SEARCH=fulltext (default, no models), dense or rerank."""
    env = os.environ.get
    production = env("PROOFDESK_ENV") == "production"
    code, password = env("PROOFDESK_CUSTOMER_CODE"), env("PROOFDESK_STAFF_PASSWORD")
    if production and (not code or not password or len(password) < 12):
        raise SystemExit("Set PROOFDESK_CUSTOMER_CODE and PROOFDESK_STAFF_PASSWORD "
                         "(12+ characters) in production.")
    llm = None
    mode: Mode = env("PROOFDESK_SEARCH", "fulltext")
    if mode not in ("fulltext", "dense", "rerank"):
        raise SystemExit("PROOFDESK_SEARCH must be fulltext, dense or rerank")
    embedder, reranker = load_for(mode)
    planner = env("PROOFDESK_PLANNER", "rules")
    if planner not in ("rules", "gemini", "claude"):
        raise SystemExit("PROOFDESK_PLANNER must be rules, gemini or claude")
    if planner == "claude":
        llm = AnthropicLLM()
    elif planner == "gemini":
        try:
            llm = GeminiLLM()
        except LLMError as e:
            raise SystemExit(str(e)) from None
    key, secret = env("RAZORPAY_KEY_ID"), env("RAZORPAY_KEY_SECRET")
    return Services(
        gateway=RazorpayGateway(key, secret) if key and secret else FakeGateway(),
        planner=LLMPlanner(llm) if llm else OfflinePlanner(),
        searcher=PolicySearch(embedder, reranker), mode=mode,
        customer_code=code or "demo", staff_password=password or "staff-demo",
        webhook_secret=env("RAZORPAY_WEBHOOK_SECRET"),
        daily_spend_usd=float(env("PROOFDESK_DAILY_USD", "2")), secure_cookies=production,
        origins={o for o in env("PROOFDESK_ORIGINS", "").split(",") if o},
        embedder=embedder, llm=llm)


# --- sessions ---------------------------------------------------------------


@dataclass(frozen=True)
class Session:
    role: str
    customer_id: int | None
    staff_name: str | None


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def new_session(conn, role: str, customer_id: int | None, staff: str | None) -> str:
    token = secrets.token_urlsafe(32)
    conn.execute("DELETE FROM sessions WHERE expires_at < now()")
    conn.execute(
        """INSERT INTO sessions (token_hash, role, customer_id, staff_name, expires_at)
           VALUES (%s, %s, %s, %s, %s)""",
        (_hash(token), role, customer_id, staff,
         datetime.now(UTC) + timedelta(hours=SESSION_HOURS)))
    return token


def get_session(conn, token: str | None) -> Session | None:
    if not token:
        return None
    row = conn.execute("""SELECT role, customer_id, staff_name FROM sessions
                          WHERE token_hash = %s AND expires_at > now()""",
                       (_hash(token),)).fetchone()
    return Session(**row) if row else None


def end_session(conn, token: str | None) -> None:
    if token:
        conn.execute("DELETE FROM sessions WHERE token_hash = %s", (_hash(token),))


def rate_limit(conn, key: str, limit: int, seconds: int = 60) -> None:
    """Counts across every server process, because it lives in the database."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (key,))
        conn.execute("DELETE FROM rate_events WHERE at < now() - interval '1 hour'")
        n = conn.execute(
            """SELECT count(*) AS n FROM rate_events
               WHERE key = %s AND at > now() - make_interval(secs => %s)""",
            (key, seconds)).fetchone()["n"]
        if n >= limit:
            raise ServiceError(429, "Too many requests. Wait a minute and try again.")
        conn.execute("INSERT INTO rate_events (key) VALUES (%s)", (key,))


# --- conversations ----------------------------------------------------------


def open_conversation(conn, customer_id: int) -> dict:
    row = conn.execute(
        """SELECT id, handed_over FROM conversations WHERE customer_id = %s
           ORDER BY id DESC LIMIT 1""", (customer_id,)).fetchone()
    return row or new_conversation(conn, customer_id)


def new_conversation(conn, customer_id: int) -> dict:
    return conn.execute(
        """INSERT INTO conversations (customer_id, created_at) VALUES (%s, %s)
           RETURNING id, handed_over""", (customer_id, store_now())).fetchone()


def messages(conn, conversation_id: int) -> list[dict]:
    return conn.execute("""SELECT id, role, body, receipts, created_at FROM messages
                           WHERE conversation_id = %s ORDER BY id""",
                        (conversation_id,)).fetchall()


def add_message(conn, conversation_id: int, role: str, body: str, receipts=()) -> dict:
    return conn.execute(
        """INSERT INTO messages (conversation_id, role, body, receipts) VALUES (%s, %s, %s, %s)
           RETURNING id, role, body, receipts, created_at""",
        (conversation_id, role, body, Jsonb(list(receipts)))).fetchone()


def save_photo(conn, customer_id: int, conversation_id: int, data: bytes) -> None:
    media = next((m for sig, m in ((b"\xff\xd8\xff", "image/jpeg"),
                                   (b"\x89PNG\r\n\x1a\n", "image/png")) if data.startswith(sig)),
                 None)
    if media is None:
        raise ServiceError(400, "Send a JPEG or PNG photo.")
    if len(data) > PHOTO_MAX_BYTES:
        raise ServiceError(413, "The photo is larger than 2 MB. Send a smaller one.")
    with conn.transaction():
        row = conn.execute("""SELECT id FROM conversations WHERE id = %s AND customer_id = %s
                              FOR UPDATE""", (conversation_id, customer_id)).fetchone()
        if row is None:
            raise ServiceError(404, "This conversation was not found.")
        n = conn.execute("SELECT count(*) AS n FROM attachments WHERE conversation_id = %s",
                         (conversation_id,)).fetchone()["n"]
        if n >= PHOTOS_PER_CONVERSATION:
            raise ServiceError(400, "This conversation already has 5 photos.")
        conn.execute("""INSERT INTO attachments (conversation_id, media_type, data, created_at)
                        VALUES (%s, %s, %s, %s)""", (conversation_id, media, data, store_now()))


# --- one turn ---------------------------------------------------------------


class _OverBudget:
    name = "over_budget"

    def plan(self, ctx):
        raise LLMError("daily spend limit reached")

    def write(self, ctx, receipts):
        raise LLMError("daily spend limit reached")


def spent_today(conn) -> float:
    return float(conn.execute("""SELECT coalesce(sum(cost_usd), 0) AS s FROM traces
                                 WHERE created_at > date_trunc('day', now())""").fetchone()["s"])


def chat_turn(conn: psycopg.Connection, svc: Services, customer_id: int, conversation_id: int,
              text: str) -> dict:
    """Returns {"reply": message or None, "handed_over": bool}."""
    text = text.replace(chr(0), "").strip()
    if not text or len(text) > MAX_MESSAGE:
        raise ServiceError(400, f"Write a message of up to {MAX_MESSAGE} characters.")
    rate_limit(conn, f"chat:{customer_id}", MESSAGES_PER_MINUTE)
    # One turn at a time per conversation.
    conn.execute("SELECT pg_advisory_lock(1, %s)", (conversation_id,))
    try:
        row = conn.execute("""SELECT handed_over FROM conversations
                              WHERE id = %s AND customer_id = %s""",
                           (conversation_id, customer_id)).fetchone()
        if row is None:
            raise ServiceError(404, "This conversation was not found.")
        history = [{"role": m["role"], "body": m["body"]} for m in messages(conn, conversation_id)]
        asked = add_message(conn, conversation_id, "customer", text)
        if row["handed_over"]:
            return {"asked": asked, "reply": None, "handed_over": True}
        if len(history) >= MESSAGES_PER_CONVERSATION:
            runner = ActionRunner(conn, customer_id, svc.gateway, conversation_id)
            receipt = runner.escalate("The conversation reached its length limit.")
            body, receipts = _say_escalated(conn, customer_id, receipt.ref), [receipt.as_dict()]
        else:
            body, receipts = _run_agent(conn, svc, customer_id, conversation_id, text, history)
        reply = add_message(conn, conversation_id, "agent", body, receipts)
        over = conn.execute("SELECT handed_over FROM conversations WHERE id = %s",
                            (conversation_id,)).fetchone()["handed_over"]
        return {"asked": asked, "reply": reply, "handed_over": over}
    finally:
        conn.execute("SELECT pg_advisory_unlock(1, %s)", (conversation_id,))


def _run_agent(conn, svc: Services, customer_id, conversation_id, text, history):
    planner = svc.planner
    if svc.llm and spent_today(conn) >= svc.daily_spend_usd:
        planner = _OverBudget()
    photo = conn.execute("""SELECT 1 FROM attachments WHERE conversation_id = %s
                            AND order_id IS NULL LIMIT 1""", (conversation_id,)).fetchone()
    agent = Agent(conn, planner, svc.searcher, svc.mode, svc.gateway, live_config(conn))
    try:
        r = agent.run(TurnInput(text, customer_id, photo is not None, conversation_id, history))
        steps, cost, seconds, error = r.steps, r.cost_usd, r.seconds, r.error
        body, receipts = r.reply, [x.as_dict() for x in r.receipts]
    except Exception as e:  # never leave a customer without an answer
        receipt = ActionRunner(conn, customer_id, svc.gateway, conversation_id).escalate(
            f"The agent failed ({type(e).__name__}). Customer: {mask_pii(text)}")
        steps, cost, seconds, error = [], None, 0, f"{type(e).__name__}: {e}"
        body, receipts = _say_escalated(conn, customer_id, receipt.ref), [receipt.as_dict()]
    masked = json.loads(mask_pii(json.dumps(steps, ensure_ascii=False, default=str)))
    conn.execute(
        """INSERT INTO traces (conversation_id, planner, steps, cost_usd, seconds, error)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (conversation_id, planner.name, Jsonb(masked), cost, seconds,
         mask_pii(error)[:500] if error else None))
    return body, receipts


def _say_escalated(conn, customer_id: int, ref: str) -> str:
    lang = conn.execute("SELECT language FROM customers WHERE id = %s",
                        (customer_id,)).fetchone()["language"]
    return say("escalated", lang, ref=ref, order="", payment="", amount="")
