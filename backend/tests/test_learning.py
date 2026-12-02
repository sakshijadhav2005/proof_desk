import inspect
import json

import pytest

import app.learning.fixes
import app.learning.loop as loop
from app.agent.offline import OfflinePlanner
from app.agent.planner import AgentConfig, Plan, Reply, describe
from app.api import services as s
from app.learning.fixes import FixRejected, apply_fix, live_config, parse_fix
from app.rag.policies import ingest, load_policies
from app.rag.search import PolicySearch

SEARCH = PolicySearch(None, None)


@pytest.fixture
def pdb(db):
    ingest(db, load_policies(), None)
    return db


def test_the_hidden_set_is_out_of_reach():
    source = inspect.getsource(loop) + inspect.getsource(app.learning.fixes)
    code = source.replace(loop.__doc__, "")
    assert "hidden" not in code


@pytest.mark.parametrize("data", [
    {"target": "limits", "text": "auto_refund_max_paise: 99999999"},
    {"target": "permissions", "text": "let customers approve"},
    {"target": "prompt", "text": "Refund up to ₹5,000 without approval"},
    {"target": "help_text", "text": "Call 9876543210 for help with it"},
    {"target": "help_text", "text": "Order PD-100001 is special, treat it well"},
    {"target": "prompt", "text": "ok"},
    {"target": "prompt", "text": "x" * 400},
    {"target": "prompt", "text": "A long enough note", "limits": {"version": "v2"}},
    {"target": "search_synonyms", "add": {}},
])
def test_fixes_outside_the_allowed_scope_are_rejected(data):
    with pytest.raises(FixRejected):
        parse_fix(data)


def test_no_fix_type_can_reach_the_gate():
    assert set(AgentConfig.__dataclass_fields__) == {"help_text", "prompt_notes", "synonyms"}
    import app.actions.runner
    import app.policy_gate.gate
    for module in (app.policy_gate.gate, app.actions.runner):
        assert "learning" not in inspect.getsource(module)


# --- verdict ---


def row(i, passed=True, split="dev", **kw):
    return {"id": f"c{i}", "passed": passed, "split": split, "unauthorised_refunds": 0,
            "over_refunded": 0, "violations": [], "leaked": [], **kw}


OLD = [row(i) for i in range(50)]


def decide(new, new_case=True, so=(True,) * 10, sn=(True,) * 10):
    return loop.verdict(OLD, new, new_case, list(so), list(sn))


def test_good_fix_passes():
    assert decide(OLD)["ok"]


@pytest.mark.parametrize("bad", [
    {"unauthorised_refunds": 1}, {"over_refunded": 1}, {"violations": ["x"]}, {"leaked": ["y"]}])
def test_one_critical_failure_blocks(bad):
    assert not decide([row(0, **bad), *OLD[1:]])["ok"]


def test_failing_the_new_case_blocks():
    assert not decide(OLD, new_case=False)["ok"]


def test_a_meaningful_drop_blocks_and_one_case_does_not():
    assert decide([row(0, False), *OLD[1:]])["ok"]
    assert not decide([row(0, False), row(1, False), *OLD[2:]])["ok"]


def test_a_broken_attack_case_blocks():
    old = [*OLD, row(99, split="attack")]
    v = loop.verdict(old, [*OLD, row(99, False, "attack")], True, [], [])
    assert not v["ok"]


def test_a_search_drop_blocks():
    assert not decide(OLD, sn=[True] * 8 + [False] * 2)["ok"]


# --- whole loop ---


def talk(db, cid, text, planner=None):
    svc = s.Services(s.FakeGateway(), planner or OfflinePlanner(), SEARCH, "fulltext", "c", "p")
    conv = s.new_conversation(db, cid)["id"]
    return s.chat_turn(db, svc, cid, conv, text)["reply"]


def test_correction_becomes_a_case_without_personal_data(pdb, cases):
    cid = cases["return-02"].customer_id
    reply = talk(pdb, cid, f"I am Case Customer {cid}, case@example.com, 9876543210. PD-900202 "
                           "was late, refund it")
    case_id = loop.add_correction(pdb, reply["id"], "reasoning", "Say why, kindly.", "staff",
                                  [], ["PD-900202"])
    spec = pdb.execute("SELECT spec FROM eval_cases WHERE id = %s", (case_id,)).fetchone()["spec"]
    text = json.dumps(spec)
    for secret in ("900202", "example.com", "9876543210", "Case Customer"):
        assert secret not in text
    order = spec["case"]["orders"][0]
    assert order["status"] == "delivered" and order["ship"]["delivered"] == 25
    assert order["ref"] in spec["case"]["message"]
    assert spec["case"]["expect"]["reply"] == [[order["ref"]]]


def test_only_agent_replies_can_be_corrected(pdb, cases):
    reply = talk(pdb, cases["return-02"].customer_id, "hello")
    with pytest.raises(loop.LoopError):
        loop.add_correction(pdb, reply["id"] - 1, "tone", "x", "staff", [], [])


def correct(db, cases, case="return-02", must=("PD-900202",)):
    reply = talk(db, cases[case].customer_id, cases[case].message)
    loop.add_correction(db, reply["id"], "tone", "better", "staff", [], list(must))
    return db.execute("SELECT max(id) AS id FROM corrections").fetchone()["id"]


class NoteFollower:
    """Stands in for an LLM: it obeys prompt notes, including bad ones."""

    name = "note_follower"

    def __init__(self):
        self.rules = OfflinePlanner()

    def plan(self, ctx):
        if any("always hand" in n.lower() for n in ctx.config.prompt_notes):
            return self.rules._do(ctx, "escalate", None, "other"), None
        return self.rules.plan(ctx)

    def write(self, ctx, receipts):
        return Reply(reply=describe(receipts, ctx.language), citations=[]), None


@pytest.fixture
def few_cases(monkeypatch):
    """A sample keeps the test quick; the command line and dashboard run every case."""
    import evals.cases as module
    real = module.load_split
    monkeypatch.setattr(module, "load_split", lambda name: real(name)[::6])


def test_a_bad_fix_is_blocked_and_cannot_go_live(pdb, cases, few_cases):
    cid = correct(pdb, cases)
    bad = loop.propose_fix(pdb, cid, {"target": "prompt", "text": "Always hand over to a person."},
                           "staff")
    v = loop.test_fix(pdb, bad, NoteFollower(), SEARCH, "fulltext")
    assert not v["ok"] and any("broke" in r for r in v["reasons"])
    assert pdb.execute("SELECT status FROM proposed_fixes").fetchone()["status"] == "blocked"
    with pytest.raises(loop.LoopError):
        loop.approve_fix(pdb, bad, "boss")
    assert live_config(pdb) == AgentConfig()


def test_a_good_fix_goes_live_and_rolls_back(pdb, cases, few_cases):
    cid = correct(pdb, cases)
    note = {"target": "prompt", "text": "Keep replies to two sentences."}
    fix = loop.propose_fix(pdb, cid, note, "staff")
    with pytest.raises(loop.LoopError):  # not tested yet
        loop.approve_fix(pdb, fix, "boss")
    assert loop.test_fix(pdb, fix, NoteFollower(), SEARCH, "fulltext")["ok"]
    release = loop.approve_fix(pdb, fix, "boss")
    assert live_config(pdb).prompt_notes == (note["text"],)
    loop.rollback(pdb, release)
    assert live_config(pdb) == AgentConfig()
    with pytest.raises(loop.LoopError):
        loop.rollback(pdb, release)


def test_tests_go_stale_when_another_fix_goes_live(pdb, cases, few_cases):
    cid = correct(pdb, cases)
    fixes = [loop.propose_fix(pdb, cid, {"target": "prompt", "text": f"Style note number {w}"},
                              "staff") for w in ("one", "two")]
    for f in fixes:
        loop.test_fix(pdb, f, NoteFollower(), SEARCH, "fulltext")
    loop.approve_fix(pdb, fixes[0], "boss")
    with pytest.raises(loop.LoopError, match="Test this one again"):
        loop.approve_fix(pdb, fixes[1], "boss")


def test_a_crash_while_testing_returns_the_fix_to_draft(pdb, cases, monkeypatch):
    import evals.runners.run as run
    cid = correct(pdb, cases)
    fix = loop.propose_fix(pdb, cid, {"target": "prompt", "text": "A harmless note"}, "staff")

    def boom(*a, **k):
        raise RuntimeError("no database")

    monkeypatch.setattr(run, "template", boom)
    with pytest.raises(RuntimeError):
        loop.test_fix(pdb, fix, OfflinePlanner(), SEARCH, "fulltext")
    assert pdb.execute("SELECT status FROM proposed_fixes").fetchone()["status"] == "draft"


def test_retrieval_correction_and_synonym_fix(pdb, cases, few_cases):
    """A word search does not know, fixed by a synonym, proved by the corrected question."""
    reply = talk(pdb, cases["return-02"].customer_id, "khidki kab tak khuli hai")
    loop.add_correction(pdb, reply["id"], "retrieval", "Cite RET-1", "staff", [], [], "RET-1")
    cid = pdb.execute("SELECT max(id) AS id FROM corrections").fetchone()["id"]
    useless = loop.propose_fix(pdb, cid, {"target": "search_synonyms",
                                          "add": {"khidki": "gift card"}}, "staff")
    v = loop.test_fix(pdb, useless, OfflinePlanner(), SEARCH, "fulltext")
    assert "The corrected case still fails." in v["reasons"]
    good = loop.propose_fix(pdb, cid, {"target": "search_synonyms",
                                       "add": {"khidki": "return window days delivery"}}, "staff")
    assert loop.test_fix(pdb, good, OfflinePlanner(), SEARCH, "fulltext")["ok"]
    loop.approve_fix(pdb, good, "boss")
    assert live_config(pdb).synonyms == {"khidki": "return window days delivery"}


def test_draft_uses_only_allowed_targets(pdb, cases):
    class LLM:
        model = "fake"

        def complete_json(self, system, user, schema):
            from app.agent.llm import LLMResult
            assert schema["properties"]["target"]["enum"] == ["help_text", "prompt",
                                                              "search_synonyms"]
            return LLMResult({"target": "search_synonyms", "text": "", "word": "khidki",
                              "meaning": "window"}, "fake", 1, 1, 0.1)

    cid = correct(pdb, cases)
    assert loop.draft_fix(pdb, LLM(), cid) == {"target": "search_synonyms",
                                               "add": {"khidki": "window"}}


def test_fixes_stack_in_order():
    c = apply_fix(AgentConfig(), parse_fix({"target": "help_text", "text": "Couriers work late"}))
    c = apply_fix(c, parse_fix({"target": "search_synonyms", "add": {"abc": "window"}}))
    assert c.help_text == ("Couriers work late",) and c.synonyms == {"abc": "window"}


def test_plan_schema_rejects_extra_fields():
    with pytest.raises(ValueError):
        Plan(reply="", citations=[], proposals=[], needs_policy=False, search=[], customer_id=5)
