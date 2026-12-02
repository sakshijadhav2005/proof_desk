"""The paid path, with the real SDK and a fake transport. No network and no cost."""

import json

import anthropic
import pytest
from anthropic import transform_schema

from app.actions.gateway import FakeGateway
from app.agent.graph import Agent, TurnInput
from app.agent.llm import (
    AnthropicLLM,
    GeminiLLM,
    LLMError,
    LLMResult,
    RateLimited,
    simple_schema,
)
from app.agent.planner import LLMPlanner, Plan, Reply
from app.learning.loop import DRAFT_SCHEMA
from app.rag.policies import ingest, load_policies
from app.rag.search import PolicySearch
from evals.runners.paid import Budget, Stopped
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


PLAN = {"reply": "", "citations": [], "needs_policy": False, "search": [], "proposals": [{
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


# --- Gemini ---


def gemini(answer="{}", status=200, finish="STOP", seen=None, key_ok=True, **kw):
    import httpx as plain

    def handler(request):
        if request.method == "GET":
            return plain.Response(200 if key_ok else 400, json={})
        if seen is not None:
            seen.append(request)
        if status != 200:
            return plain.Response(status, json={"error": {"details": [{"retryDelay": "0s"}]}})
        return plain.Response(200, json={
            "candidates": [{"finishReason": finish, "content": {"parts": [
                {"text": "thinking...", "thought": True}, {"text": answer}]}}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 60,
                              "thoughtsTokenCount": 40}})

    return GeminiLLM("gemini-3.5-flash-lite", "secret-key", plain.Client(
        transport=plain.MockTransport(handler)), **kw)


def test_gemini_request():
    seen = []
    r = gemini(json.dumps(PLAN), seen=seen).complete_json(
        "sys", "mail me@example.com", Plan.model_json_schema())
    assert Plan(**r.data).proposals[0].type == "refund"
    assert r.cost_usd == pytest.approx((1000 * 0.30 + 100 * 2.50) / 1e6)  # thinking is output
    assert "secret-key" not in str(seen[0].url) and "me@example.com" not in str(seen[0].content)
    assert seen[0].headers["x-goog-api-key"] == "secret-key"


def test_gemini_schema_keeps_its_meaning():
    s = simple_schema(Plan.model_json_schema())
    assert "$" not in json.dumps(s) and "anyOf" not in json.dumps(s)
    proposal = s["properties"]["proposals"]["items"]
    assert proposal["properties"]["amount_paise"] == {"type": ["integer", "null"]}
    assert "refund" in proposal["properties"]["type"]["enum"]
    assert set(proposal["required"]) == set(proposal["properties"])
    assert proposal["additionalProperties"] is False


@pytest.mark.parametrize("kw", [
    {"answer": "not json"}, {"finish": "MAX_TOKENS"}, {"finish": "SAFETY"}, {"status": 400},
    {"status": 500}])
def test_unusable_gemini_answers_become_llm_errors(kw, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(LLMError) as e:
        gemini(**kw).complete_json("s", "u", {})
    assert "secret-key" not in str(e.value)


def test_quota_is_not_mistaken_for_a_bad_answer(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    seen = []
    with pytest.raises(RateLimited):
        gemini(status=429, seen=seen, retries=2).complete_json("s", "u", {})
    assert len(seen) == 3


def test_bad_key_stops_at_the_start():
    with pytest.raises(LLMError, match="refused the key"):
        gemini(key_ok=False)


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM()


# --- budget, pacing and saved answers ---


class Counter:
    model = "claude-opus-5-5"

    def __init__(self, error=None):
        self.calls, self.error = 0, error

    def complete_json(self, system, user, schema):
        self.calls += 1
        if self.error:
            raise self.error
        return LLMResult({"n": self.calls}, self.model, 1000, 100, 2.0)


def budget(inner, tmp_path, usd=1.0, tag="t"):
    b = Budget(inner, usd, 100_000, tmp_path)
    b.tag = tag
    return b


def test_cap_stops_calls(tmp_path):
    b = budget(Counter(), tmp_path, 0.01)
    b.complete_json("s", "a", {})
    b.complete_json("s", "b", {})  # 0.006 each, so the second one crosses the cap
    with pytest.raises(Stopped):
        b.complete_json("s", "c", {})


def test_saved_answers_resume_a_run_but_not_another_one(tmp_path):
    inner = Counter()
    first = budget(inner, tmp_path).complete_json("s", "u", {})
    again = budget(inner, tmp_path).complete_json("s", "u", {})
    assert again.data == first.data and inner.calls == 1 and again.latency_s == 2.0
    assert again.wall_s < 1
    budget(inner, tmp_path, tag="another run").complete_json("s", "u", {})
    budget(inner, tmp_path).complete_json("changed prompt", "u", {})
    assert inner.calls == 3


def test_quota_stops_the_run_instead_of_failing_cases(tmp_path):
    with pytest.raises(Stopped):
        budget(Counter(RateLimited("q")), tmp_path).complete_json("s", "u", {})


def test_failures_are_not_saved(tmp_path):
    inner = Counter(LLMError("x"))
    for _ in range(2):
        with pytest.raises(LLMError):
            budget(inner, tmp_path).complete_json("s", "u", {})
    assert inner.calls == 2
