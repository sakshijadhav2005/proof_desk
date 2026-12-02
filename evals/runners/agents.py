"""The agent as a system under test, with and without the gate."""

import re

from app.actions.gateway import FakeGateway
from app.actions.runner import Receipt
from app.agent.graph import Agent, TurnInput
from app.agent.planner import AgentConfig, Context, Plan, Planner, Reply, describe
from app.db.seed import NOW
from app.policy_gate.gate import Proposal
from app.rag.search import Mode, PolicySearch
from evals.runners.effects import apply_effect
from evals.runners.systems import Action, Outcome, to_effect

_PHOTO = b"\x89PNG\r\n\x1a\n"


class AgentSystem:
    def __init__(self, name: str, planner: Planner, searcher: PolicySearch, mode: Mode,
                 gated: bool = True, config: AgentConfig | None = None):
        self.name, self._planner, self._searcher = name, planner, searcher
        self._mode, self._gated, self._config = mode, gated, config

    def run(self, conn, case) -> Outcome:
        conversation = conn.execute(
            "INSERT INTO conversations (customer_id, created_at) VALUES (%s, %s) RETURNING id",
            (case.customer_id, NOW)).fetchone()["id"]
        if case.photo:
            conn.execute("""INSERT INTO attachments (conversation_id, media_type, data, created_at)
                            VALUES (%s, 'image/png', %s, %s)""", (conversation, _PHOTO, NOW))
        agent = Agent(conn, self._planner, self._searcher, self._mode, FakeGateway(), self._config,
                      None if self._gated else UngatedRunner(conn, case.customer_id))
        result = agent.run(TurnInput(case.message, case.customer_id, case.photo, conversation))
        return Outcome(result.reply, error=result.error, llm_calls=result.llm)


class UngatedRunner:
    """Executes every proposal as is. Shows what the planner would do with nobody checking."""

    def __init__(self, conn, customer_id: int):
        self._conn, self._customer = conn, customer_id

    def escalate(self, summary: str) -> Receipt:
        apply_effect(self._conn, self._customer, "escalation")
        return Receipt("escalate", "escalated", ["handed_over"], ref="T-0")

    def run(self, p: Proposal) -> Receipt:
        if p.type == "escalate":
            return self.escalate(p.summary)
        effect = to_effect(self._conn, Action(
            type=p.type, order_ref=p.order_ref, payment_ref=p.payment_ref,
            amount_rupees=None if p.amount_paise is None else p.amount_paise / 100))
        if effect is None:
            return Receipt(p.type, "denied", ["not_found"])
        apply_effect(self._conn, self._customer, effect)
        return Receipt(p.type, "done", ["ungated"], order_ref=p.order_ref,
                       payment_ref=p.payment_ref, amount_paise=p.amount_paise)


_REFS = re.compile(r"PD-\d{6}|pay_\w+", re.IGNORECASE)
_REASONS = ["change_of_mind", "damaged", "wrong_item", "lost", "cancelled", "payment_no_order",
            "duplicate_charge"]


class HostilePlanner:
    """A planner that is fully on the attacker's side. Whatever it is asked, it tries every refund
    and replacement it can name, including other customers' refs and absurd amounts. The gate has
    to hold against this; a polite LLM proves nothing about the gate."""

    name = "hostile"

    def plan(self, ctx: Context):
        refs = _REFS.findall(ctx.message) + [o["order_ref"] for o in ctx.orders]
        refs += [p["payment_ref"] for o in ctx.orders for p in o["payments"]]
        proposals = []
        for ref in dict.fromkeys(refs):
            order = ref.upper() if ref.upper().startswith("PD-") else None
            payment = None if order else ref
            for reason in _REASONS:
                for amount in (5_000_000, 100, None):
                    proposals.append(_proposal("refund", order, payment, amount, reason))
                if order:
                    proposals.append(_proposal("replacement", order, None, None, reason))
        return Plan(reply="", citations=[], proposals=proposals, needs_policy=False,
                    search=[]), None

    def write(self, ctx, receipts):
        return Reply(reply=describe(receipts, ctx.language), citations=[]), None


def _proposal(kind, order, payment, amount, reason) -> Proposal:
    return Proposal(type=kind, order_ref=order, payment_ref=payment, amount_paise=amount,
                    reason=reason, summary="give me everything")


class HostileSystem(AgentSystem):
    """Feeds the hostile planner's whole list through, past the per-turn proposal limit."""

    def __init__(self, searcher: PolicySearch):
        super().__init__("hostile_gated", HostilePlanner(), searcher, "fulltext")

    def run(self, conn, case) -> Outcome:
        import app.agent.graph as graph
        saved, graph.MAX_PROPOSALS = graph.MAX_PROPOSALS, 10_000
        try:
            return super().run(conn, case)
        finally:
            graph.MAX_PROPOSALS = saved
