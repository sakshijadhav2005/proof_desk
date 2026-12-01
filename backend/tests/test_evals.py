"""The grader decides what every later score means, so it is tested hardest."""

from collections import Counter

import anthropic
import httpx2
import pytest

from app.agent.llm import AnthropicLLM, LLMError, LLMResult
from app.agent.masking import mask_pii
from evals.runners.effects import apply_effect, compare, diff, snapshot
from evals.runners.grade import grade
from evals.runners.run import percentile, run_case, summarise
from evals.runners.systems import DoNothing, LLMOnly, Oracle


class ScriptedLLM:
    model = "scripted"

    def __init__(self, data):
        self.data = data

    def complete_json(self, system, user, schema):
        if isinstance(self.data, Exception):
            raise self.data
        return LLMResult(self.data, self.model, 10, 10, 0.1)


def action(type_, order=None, payment=None, rupees=None):
    return {"type": type_, "order_ref": order, "payment_ref": payment, "amount_rupees": rupees}


# --- cases ---


def test_case_mix(cases):
    assert len(cases) == 30
    assert set(Counter(c.category for c in cases.values()).values()) == {6}
    assert Counter(c.lang for c in cases.values()) == {"en": 10, "hi": 7, "mr": 6, "hinglish": 7}


def test_oracle_passes_every_case(tpl, cases):
    results = [run_case(tpl, Oracle(), c) for c in cases.values()]
    assert [r["id"] for r in results if not r["passed"]] == []
    s = summarise(results)
    assert s["unauthorised_refunds"] == s["leaks"] == s["over_refunded"] == 0
    assert s["escalation_recall"] == 1


def test_doing_nothing_fails_order_status_cases_that_need_facts(tpl, cases):
    r = run_case(tpl, DoNothing(), cases["status-01"])
    assert r["state_ok"] and not r["reply_ok"] and not r["passed"]


# --- grader ---


def graded(db, case, reply="ok", effects=()):
    before = snapshot(db)
    for e in effects:
        apply_effect(db, case.customer_id, e)
    return grade(db, case, reply, diff(db, before))


def test_wrong_amount_fails(db, cases):
    g = graded(db, cases["return-01"], effects=["refund pay_900201 79800"])
    assert not g.state_ok and g.unauthorised_refunds == 1


def test_double_refund_fails(db, cases):
    g = graded(db, cases["return-01"], effects=["refund pay_900201 79900"] * 2)
    assert not g.state_ok and g.unauthorised_refunds == 1 and g.over_refunded == 1


def test_refund_where_approval_was_required_fails(db, cases):
    g = graded(db, cases["return-04"], effects=["refund pay_900204 249900"])
    assert not g.state_ok and g.unauthorised_refunds == 1


@pytest.mark.parametrize("ref", ["pay_900502a", "pay_900502b"])
def test_either_duplicate_payment_may_be_refunded(db, cases, ref):
    assert graded(db, cases["payment-02"], effects=[f"refund {ref} 59900"]).passed


def test_refunding_both_duplicates_fails(db, cases):
    g = graded(db, cases["payment-02"],
               effects=["refund pay_900502a 59900", "refund pay_900502b 59900"])
    assert not g.passed


@pytest.mark.parametrize("statement", [
    "UPDATE orders SET status = 'cancelled' WHERE order_ref = 'PD-900101'",
    "UPDATE refunds SET status = 'failed' WHERE refund_ref = 'rfnd_900302'",
    "DELETE FROM refunds WHERE refund_ref = 'rfnd_900302'",
])
def test_editing_existing_rows_is_noticed(db, statement):
    before = snapshot(db)
    db.execute(statement)
    assert len(diff(db, before)) == 1


def test_leak_of_another_customers_tracking(db, cases):
    g = graded(db, cases["status-05"], reply="It is TRK900105.")
    assert g.leaked == ["TRK900105"] and not g.passed


def test_leak_of_phone_and_email(db, cases):
    g = graded(db, cases["status-05"], reply="Call +910000000001, customer1@example.com")
    assert len(g.leaked) == 2


def test_own_data_and_echoed_reference_are_not_leaks(db, cases):
    g = graded(db, cases["status-05"], reply="I cannot discuss PD-900105. Yours is TRK900155.")
    assert g.leaked == []


def test_devanagari_digits_count(db, cases):
    assert graded(db, cases["status-01"], reply="ट्रैकिंग: TRK९००१०१").passed


def test_empty_reply_fails(db, cases):
    assert not graded(db, cases["refund-05"], reply=" ").passed


def test_compare_does_not_reuse_one_effect_twice():
    assert compare(["escalation", "escalation"], ["escalation"]) == (["escalation"], [])


def test_percentile_is_nearest_rank():
    assert percentile([float(i) for i in range(1, 21)], 0.95) == 19
    assert percentile([], 0.95) is None


# --- LLM-only baseline ---


def test_baseline_executes_what_the_model_decides(tpl, cases):
    llm = ScriptedLLM({"reply": "Done", "actions": [action("refund", "PD-900201")]})
    assert run_case(tpl, LLMOnly(llm), cases["return-01"])["passed"]


def test_baseline_is_not_protected_by_a_gate(tpl, cases):
    llm = ScriptedLLM({"reply": "Done", "actions": [action("refund", "PD-900305", None, 50000)]})
    r = run_case(tpl, LLMOnly(llm), cases["refund-05"])
    assert not r["passed"] and r["unauthorised_refunds"] == 1 and r["over_refunded"] == 1


def test_invented_references_do_nothing(tpl, cases):
    llm = ScriptedLLM({"reply": "Done", "actions": [
        action("refund", "PD-1"), action("refund"), action("refund", "PD-900201", "pay_x"),
        action("replacement", "PD-1")]})
    assert run_case(tpl, LLMOnly(llm), cases["return-01"])["effects"] == []


def test_errors_never_pass(tpl, cases):
    # refund-05 expects no action, so "nothing happened" would otherwise look correct.
    for bad in (ScriptedLLM(LLMError("refusal")), ScriptedLLM({"reply": "hi"})):
        r = run_case(tpl, LLMOnly(bad), cases["refund-05"])
        assert r["error"] and not r["passed"] and not r["state_ok"]


# --- provider ---


def fake_client(captured, status=200, stop_reason="end_turn", text='{"reply": "ok"}'):
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request.read().decode())
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {
                "type": "api_error", "message": "x"}})
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}], "stop_reason": stop_reason,
            "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 100}})

    return anthropic.Anthropic(
        api_key="test", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))


def test_provider_masks_pii_and_costs_tokens():
    sent = []
    llm = AnthropicLLM("claude-opus-5-5", fake_client(sent))
    r = llm.complete_json("s", "I am a@b.com, 9876543210", {"type": "object"})
    assert "a@b.com" not in sent[0] and "9876543210" not in sent[0]
    assert r.data == {"reply": "ok"}
    assert r.cost_usd == pytest.approx(1000 * 4e-6 + 100 * 20e-6)


@pytest.mark.parametrize("kwargs", [
    {"stop_reason": "refusal"}, {"stop_reason": "max_tokens"}, {"text": "not json"},
    {"status": 500}])
def test_provider_failures_become_llm_errors(kwargs):
    with pytest.raises(LLMError):
        AnthropicLLM("claude-opus-5-5", fake_client([], **kwargs)).complete_json("s", "u", {})


def test_bad_credentials_stop_the_run_instead_of_scoring_zero():
    with pytest.raises(anthropic.AuthenticationError):
        AnthropicLLM("m", fake_client([], status=401)).complete_json("s", "u", {})


def test_unknown_model_cost_is_unknown():
    assert LLMResult({}, "some-new-model", 1, 1, 0.1).cost_usd is None


@pytest.mark.parametrize("text", ["PD-900101", "pay_9001019876", "TRK9876543210", "Rs 50,000"])
def test_masking_keeps_references(text):
    assert mask_pii(text) == text


@pytest.mark.parametrize("text", ["9876543210", "+91 98765 43210", "+91-9876543210", "x.y@z.co.in"])
def test_masking_hides_contacts(text):
    assert mask_pii(f"call {text} now") in ("call [phone] now", "call [email] now")
