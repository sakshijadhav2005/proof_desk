"""A keyword planner that needs no API key. It is not an LLM and is not meant to be good.

It exists so the demo and tests run the real graph, gate and database without a key, and as a
floor: an LLM that does not beat these rules is not earning its cost. Every place that shows its
scores must call it "rules", not "agent" or "AI".
"""

import re

from app.agent.planner import Context, Plan, Reply, describe, describe_order, rupees, say
from app.policy_gate.gate import Proposal

_KW = {
    "human": r"\b(human|person|manager|someone|talk to|real agent|insaan|insan|legal|lawyer|court"
             r"|police|consumer forum)\b|व्यक्ति|इंसान|माणूस|माणसा|अधिकारी|मैनेजर|मॅनेजर|पुलिस|वकील",
    "twice": r"\b(twice|two times|double|duplicate|do baar|2 baar|do bar)\b|दो बार|दोनदा|दोन वेळा|दुबार",
    "damaged": r"\b(damaged?|broken|cracked|shattered|toot[ai]|tuta|toota|tooti|phat[ai])\b"
               r"|टूट|टूटा|टूटी|तुटले|तुटलेल|फुटले|फूट|फुटल",
    "wrong": r"\b(wrong|different item|galat|dusra|doosra)\b|गलत|ग़लत|चुकीच|दूसरा सामान|वेगळी वस्तू",
    "lost": r"\b(lost|kho gaya|kho diya|gum)\b|खो गया|खो दिया|हरव|गुम",
    "missing": r"\b(never received|not received|never got|did not (get|receive)|didn'?t (get|receive)"
               r"|nahi mil[ai]|nahin mil[ai])\b|नहीं मिला|नहीं मिली|मिळाल[ाेीं]+ नाही|मिळाले नाही|मिळाला नाही",
    "replace": r"\b(replace(ment)?|send (it|the item) again|dobara bhej\w*|badal|badli|naya bhej)\b"
               r"|दोबारा भेज|बदल|नया भेज|नवीन पाठव|पुन्हा पाठव",
    "refund": r"\b(refund|money back|take back|return|wapas|vapas|lauta\w*|paise (do|de)|reimburse)\b"
              r"|वापस|रिफंड|परत|लौटा|पैसे दो",
    "debit": r"\b(debited|charged|deducted|kat gaye|kat gaya|kate|cut gaya|pending)\b|कट गए|कटे|कापले|कापले गेले",
    "cancel": r"\b(cancel)\b|कैंसिल कर|रद्द कर",
}
_KW = {k: re.compile(v, re.IGNORECASE) for k, v in _KW.items()}


class OfflinePlanner:
    name = "rules"

    def plan(self, ctx: Context):
        return self._plan(ctx), None

    def write(self, ctx, receipts):
        return Reply(reply=describe(receipts, ctx.language), citations=[]), None

    def _plan(self, ctx: Context) -> Plan:
        m = ctx.message
        kw = {k for k, pattern in _KW.items() if pattern.search(m)}
        order = self._pick(ctx, kw)
        if "human" in kw:
            return self._do(ctx, "escalate", order, "other")
        if ctx.missing_refs and not ctx.orders:
            return self._say(say("denied.not_found", ctx.language))
        if order is None:
            if ctx.missing_refs:
                return self._say(say("denied.not_found", ctx.language))
            if ctx.clauses:
                top = ctx.clauses[0]
                return Plan(reply=f"{top.body} [{top.clause_id}]", citations=[top.clause_id],
                            proposals=[], needs_policy=True, search=[])
            return self._say(say("no_orders", ctx.language))

        status, ship = order["status"], (order.get("shipment") or {}).get("status")
        pays = order["payments"]
        wants = bool(kw & {"refund", "replace"})
        kind = "replacement" if "replace" in kw else "refund"
        if "twice" in kw and sum(p["status"] == "captured" for p in pays) > 1:
            return self._do(ctx, "refund", order, "duplicate_charge")
        if status == "payment_failed":
            if any(p["status"] == "captured" for p in pays):
                if kw & {"refund", "debit"}:
                    return self._do(ctx, "refund", order, "payment_no_order")
            elif any(p["status"] == "pending" for p in pays) and "debit" in kw:
                return self._do(ctx, "investigation", order, "payment_pending")
            return self._say(self._order_text(ctx, order))
        if status == "cancelled" and "refund" in kw:
            return self._do(ctx, "refund", order, "cancelled")
        if ship == "lost" and wants:
            return self._do(ctx, kind, order, "lost")
        if status == "delivered":
            if "damaged" in kw:
                return self._do(ctx, kind, order, "damaged")
            if "wrong" in kw:
                return self._do(ctx, kind, order, "wrong_item")
            if "missing" in kw:
                return self._do(ctx, "investigation", order, "not_received")
            if "refund" in kw:
                return self._do(ctx, "refund", order, "change_of_mind")
        if status in ("confirmed", "packed") and "cancel" in kw:
            return self._do(ctx, "escalate", order, "other")  # there is no cancel tool
        return self._say(self._order_text(ctx, order))

    @staticmethod
    def _pick(ctx: Context, kw: set[str]) -> dict | None:
        if not ctx.orders:
            return None
        low = ctx.message.casefold()
        for o in ctx.orders:
            if o["order_ref"].casefold() in low or any(
                    p["payment_ref"].casefold() in low for p in o["payments"]):
                return o
        if ctx.missing_refs:
            return None
        if "debit" in kw:
            for o in ctx.orders:
                if o["status"] == "payment_failed":
                    return o
        return ctx.orders[0]

    @staticmethod
    def _order_text(ctx: Context, order: dict) -> str:
        parts = [describe_order(order, ctx.language)]
        mentioned = [p for p in order["payments"]
                     if p["status"] != "captured" or p["payment_ref"] in ctx.message]
        parts += [say("payment", ctx.language, payment=p["payment_ref"],
                      amount=rupees(p["amount_paise"]),
                      status=say(f"pay.{p['status']}", ctx.language)) for p in mentioned]
        return " ".join(parts)

    @staticmethod
    def _say(text: str) -> Plan:
        return Plan(reply=text, citations=[], proposals=[], needs_policy=False, search=[])

    @staticmethod
    def _do(ctx: Context, kind: str, order: dict | None, reason: str) -> Plan:
        p = Proposal(type=kind, order_ref=order and order["order_ref"], payment_ref=None,
                     amount_paise=None, reason=reason, summary=ctx.message[:500])
        return Plan(reply="", citations=[], proposals=[p], needs_policy=False, search=[])
