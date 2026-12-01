"""The agent: understand -> gather -> propose -> act -> reply.

Only `propose` and `reply` may call an LLM. `act` is the gate and the action runner.
"""

import re
import time
from dataclasses import dataclass, field
from typing import TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph

from app.actions.gateway import Gateway
from app.actions.runner import ActionRunner, Receipt
from app.agent.llm import LLMError, LLMResult
from app.agent.masking import mask_pii
from app.agent.planner import (
    MAX_PROPOSALS,
    AgentConfig,
    Context,
    Plan,
    Planner,
    describe,
    describe_order,
    say,
)
from app.clock import store_now
from app.rag.search import Mode, PolicySearch, SearchResult, clauses_by_id
from app.rag.verify import check_reply, unsupported_refs
from app.tools.read import NotFound, ReadTools

_ORDER = re.compile(r"(?<![A-Za-z0-9])PD-\d{6}(?!\d)", re.IGNORECASE)
_PAYMENT = re.compile(r"(?<![A-Za-z0-9])pay_[A-Za-z0-9]+")
MAX_REFS = 5
MAX_HISTORY = 8
MAX_MESSAGE = 2000


@dataclass
class TurnInput:
    message: str
    customer_id: int
    has_photo: bool = False
    conversation_id: int | None = None
    history: list[dict] = field(default_factory=list)


@dataclass
class TurnResult:
    reply: str
    receipts: list[Receipt]
    steps: list[dict]
    llm: list[LLMResult]
    error: str | None
    seconds: float

    @property
    def cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.llm]
        return sum(costs) if costs and None not in costs else None


class State(TypedDict, total=False):
    turn: TurnInput
    ctx: Context
    order_refs: list[str]
    payment_refs: list[str]
    found: SearchResult
    plan: Plan
    receipts: list[Receipt]
    reply: str
    error: str | None
    steps: list[dict]
    llm: list[LLMResult]


class Agent:
    def __init__(self, conn: psycopg.Connection, planner: Planner, searcher: PolicySearch,
                 mode: Mode, gateway: Gateway, config: AgentConfig | None = None, runner=None):
        """runner is for evals only: it replaces the gated runner in the ungated comparison."""
        self._conn, self._planner, self._searcher = conn, planner, searcher
        self._mode, self._gateway = mode, gateway
        self._config = config or AgentConfig()
        self._runner = runner
        g = StateGraph(State)
        for name in ("understand", "gather", "propose", "act", "reply"):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "understand")
        g.add_edge("understand", "gather")
        g.add_edge("gather", "propose")
        g.add_edge("propose", "act")
        g.add_edge("act", "reply")
        g.add_edge("reply", END)
        self._graph = g.compile()

    def run(self, turn: TurnInput) -> TurnResult:
        start = time.perf_counter()
        turn.message = turn.message[:MAX_MESSAGE]
        s = self._graph.invoke({"turn": turn, "steps": [], "llm": [], "receipts": [],
                                "error": None})
        return TurnResult(s["reply"], s["receipts"], s["steps"], s["llm"], s["error"],
                          time.perf_counter() - start)

    # --- nodes ---

    def _understand(self, s: State) -> State:
        m = s["turn"].message
        orders = list(dict.fromkeys(x.upper() for x in _ORDER.findall(m)))[:MAX_REFS]
        payments = list(dict.fromkeys(_PAYMENT.findall(m)))[:MAX_REFS]
        return {"order_refs": orders, "payment_refs": payments,
                "steps": _step(s, "understand", refs=orders + payments)}

    def _gather(self, s: State) -> State:
        turn, tools = s["turn"], ReadTools(self._conn, s["turn"].customer_id)
        wanted, missing = list(s["order_refs"]), []
        for ref in s["payment_refs"]:
            try:
                wanted.append(tools.get_payment(ref)["order_ref"])
            except NotFound:
                missing.append(ref)
        if not wanted:
            # Follow-ups rarely repeat the order number.
            for h in reversed(turn.history):
                wanted += [x.upper() for x in _ORDER.findall(h["body"])]
                if wanted:
                    break
        if not wanted and not missing:
            wanted = [o["order_ref"] for o in tools.get_my_orders(MAX_REFS)]
        orders = []
        for ref in dict.fromkeys(wanted):
            try:
                orders.append(_full_order(tools, ref))
            except NotFound:
                missing.append(ref)
        searcher = self._searcher.with_synonyms(self._config.synonyms or {})
        found = searcher.search(self._conn, turn.message, store_now().date(), self._mode)
        language = self._conn.execute("SELECT language FROM customers WHERE id = %s",
                                      (turn.customer_id,)).fetchone()["language"]
        ctx = Context(turn.message, language, turn.has_photo, turn.history[-MAX_HISTORY:], orders,
                      missing, found.hits, self._config)
        return {"ctx": ctx, "found": found, "steps": _step(
            s, "gather", orders=[o["order_ref"] for o in orders], not_found=missing,
            clauses=[h.clause_id for h in found.hits], best_score=found.best_score)}

    def _propose(self, s: State) -> State:
        try:
            plan, llm = self._planner.plan(s["ctx"])
        except LLMError as e:
            return {"error": str(e), "steps": _step(s, "propose", error=str(e))}
        return {"plan": plan, "llm": s["llm"] + ([llm] if llm else []), "steps": _step(
            s, "propose", planner=self._planner.name, needs_policy=plan.needs_policy,
            proposals=[p.model_dump(exclude={"summary"}) for p in plan.proposals])}

    def _act(self, s: State) -> State:
        runner = self._runner or ActionRunner(self._conn, s["turn"].customer_id, self._gateway,
                                              s["turn"].conversation_id)
        summary = f"Customer: {mask_pii(s['turn'].message)}"
        plan = s.get("plan")
        if plan is None:  # the LLM failed
            receipts = [runner.escalate(f"LLM unavailable. {summary}")]
        elif plan.proposals:
            receipts = [runner.run(p.model_copy(update={
                "summary": f"{mask_pii(p.summary)}\n{summary}"}))
                for p in plan.proposals[:MAX_PROPOSALS]]
        elif plan.needs_policy and not s["found"].confident:
            receipts = [runner.escalate(f"No policy found. {summary}")]
        else:
            receipts = []
        return {"receipts": receipts,
                "steps": _step(s, "act", receipts=[r.as_dict() for r in receipts])}

    def _reply(self, s: State) -> State:
        ctx, receipts = s["ctx"], s["receipts"]
        plan = s.get("plan")
        if plan is None:
            parts = [say("llm_down", ctx.language), *(describe_order(o, ctx.language)
                                                      for o in ctx.orders[:2])]
            return {"reply": " ".join(parts), "steps": _step(s, "reply", source="llm_down")}
        llm, error = s["llm"], s["error"]
        if not receipts:
            draft, citations = plan.reply, plan.citations
        else:
            try:
                written, result = self._planner.write(ctx, receipts)
                draft, citations = written.reply, written.citations
                llm = llm + ([result] if result else [])
            except LLMError as e:
                # The action is already done, so this is not a failure of the turn.
                return {"reply": describe(receipts, ctx.language),
                        "steps": _step(s, "reply", source="template", error=str(e))}
        problems = self._check(draft, citations, s)
        if not problems:
            return {"reply": draft, "llm": llm, "steps": _step(s, "reply", source="planner")}
        if not receipts:
            runner = self._runner or ActionRunner(
                self._conn, s["turn"].customer_id, self._gateway, s["turn"].conversation_id)
            receipts = [runner.escalate(
                f"Reply failed checks: {'; '.join(problems)}. Customer: "
                f"{mask_pii(s['turn'].message)}")]
        return {"reply": describe(receipts, ctx.language), "llm": llm, "receipts": receipts,
                "error": error, "steps": _step(s, "reply", source="template", rejected=problems)}

    def _check(self, reply: str, citations: list[str], s: State) -> list[str]:
        ctx, receipts = s["ctx"], s["receipts"]
        if not reply.strip():
            return ["empty reply"]
        ids = {c for r in receipts for c in r.clauses}
        hits = ctx.clauses + clauses_by_id(self._conn, ids, store_now().date())
        data = [*ctx.orders, *(r.as_dict() for r in receipts)]
        problems = check_reply(reply, citations, hits, data)
        return problems + unsupported_refs(reply, data, ctx.message)


def _full_order(tools: ReadTools, ref: str) -> dict:
    order = tools.get_order(ref)
    order["payments"] = [tools.get_payment(p["payment_ref"]) for p in order["payments"]]
    try:
        order["shipment"] = tools.get_shipment(ref)
    except NotFound:
        order["shipment"] = None
    return order


def _step(s: State, name: str, **detail) -> list[dict]:
    return [*s["steps"], {"node": name, **detail}]
