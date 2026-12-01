"""The paid path, with the real SDK and a fake transport. No network and no cost."""

import json

import anthropic
import pytest
from anthropic import transform_schema

from app.actions.gateway import FakeGateway
from app.agent.graph import Agent, TurnInput
from app.agent.llm import AnthropicLLM, LLMError, LocalLLM
from app.agent.planner import LLMPlanner, Plan, Reply
from app.learning.loop import DRAFT_SCHEMA
from app.rag.policies import ingest, load_policies
from app.rag.search import PolicySearch
from evals.baseline import Budget, BudgetSpent
from evals.runners.systems import CitedDecision, Decision

httpx = pytest.importorskip("httpx2", reason="the HTTP library the SDK uses")


def llm(reply, status=200, stop="end_turn", seen=None):
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        body = reply if status != 200 else {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "stop_reason": stop, "stop_sequence": None,
            "content": [{"type": "thinking", "thinking": "", "signature": "x"},
                        {"type": "text", "text": reply}],
            "usage": {"input_tokens": 1000, "output_tokens": 100}}
        return httpx.Response(status, json=body)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return AnthropicLLM("claude-opus-5-5", anthropic.Anthropic(
        api_key="test", max_retries=0, http_client=http))


PLAN = {"reply": "", "citations": [], "needs_policy": False, "proposals": [{
    "type": "refund", "order_ref": "PD-900201", "payment_ref": None, "amount_paise": None,
    "reason": "change_of_mind", "summary": "wants a refund"}]}


def objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for v in schema.values():
            yield from objects(v)


def keywords(x):
    if isinstance(x, dict):
        return set(x) | set().union(*map(keywords, x.values()))
    return set().union(*map(keywords, x)) if isinstance(x, list) else set()


@pytest.mark.parametrize("model", [Plan, Reply, Decision, CitedDecision])
def test_schemas_are_strict_and_need_no_rewriting(model):
    """The SDK's converter drops keywords the API does not accept. Ours must lose nothing."""
    ours = model.model_json_schema()
    for s in objects(ours):
        assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
    assert keywords(ours) <= keywords(transform_schema(model))


def test_draft_schema_is_strict():
    assert DRAFT_SCHEMA["additionalProperties"] is False
    assert set(DRAFT_SCHEMA["required"]) == set(DRAFT_SCHEMA["properties"])


def test_request_and_response_round_trip(db, cases):
    ingest(db, load_policies(), None)
    seen = []

    class Two:
        """First the plan, then the reply, as the real agent calls it."""

        model = "claude-opus-5-5"
        answers = [json.dumps(PLAN), json.dumps({"reply": "Refunded.", "citations": ["RET-1"]})]

        def complete_json(self, *a):
            return llm(self.answers.pop(0), seen=seen).complete_json(*a)

    case = cases["return-01"]
    agent = Agent(db, LLMPlanner(Two()), PolicySearch(None, None), "fulltext", FakeGateway())
    r = agent.run(TurnInput(case.message + " mail me@example.com", case.customer_id))
    assert r.reply == "Refunded." and r.receipts[0].outcome == "done" and r.error is None
    assert r.cost_usd == pytest.approx(2 * (1000 * 4 + 100 * 20) / 1e6)
    assert len(seen) == 2 and "me@example.com" not in json.dumps(seen)
    assert seen[0]["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in seen[0]  # always on for this model; a budget would be an error


def error(kind):
    return {"type": "error", "error": {"type": kind, "message": "x"}}


@pytest.mark.parametrize("kw", [
    {"reply": "not json"}, {"reply": "{}", "stop": "max_tokens"},
    {"reply": "{}", "stop": "refusal"},
    {"reply": error("overloaded_error"), "status": 529},
    {"reply": error("rate_limit_error"), "status": 429},
    {"reply": error("invalid_request_error"), "status": 400},
    {"reply": error("authentication_error"), "status": 401}])
def test_unusable_answers_hand_over_or_stop(kw):
    expected = LLMError if kw.get("status") not in (400, 401) else anthropic.APIStatusError
    with pytest.raises(expected):
        llm(**kw).complete_json("s", "u", Plan.model_json_schema())


def test_budget_stops_calls():
    b = Budget(llm(json.dumps({"reply": "x", "citations": []})), 0.01)
    b.complete_json("s", "u", {})
    b.complete_json("s", "u", {})  # 0.006 each, so the second one crosses the cap
    with pytest.raises(BudgetSpent):
        b.complete_json("s", "u", {})


def local(answer, finish="stop", status=200):
    import httpx as plain

    def handler(request):
        if request.url.path == "/v1/models":
            return plain.Response(200, json={"data": [{"id": "/models/Tiny-Q4.gguf"}]})
        return plain.Response(status, json={
            "choices": [{"finish_reason": finish, "message": {"content": answer}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    return LocalLLM(client=plain.Client(base_url="http://x",
                                        transport=plain.MockTransport(handler)))


def test_local_model_is_named_and_free():
    r = local('{"a": 1}').complete_json("s", "u", {})
    assert (r.data, r.model, r.cost_usd) == ({"a": 1}, "local:Tiny-Q4", 0.0)


@pytest.mark.parametrize("kw", [{"answer": "{"}, {"answer": "{}", "finish": "length"},
                                {"answer": "{}", "status": 500}, {"answer": None}])
def test_unusable_local_answers_become_llm_errors(kw):
    with pytest.raises(LLMError):
        local(**kw).complete_json("s", "u", {})
