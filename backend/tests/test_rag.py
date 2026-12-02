import hashlib
import re
from datetime import date

import psycopg
import pytest
import yaml

import app.policy_gate
from app.rag import search as search_module
from app.rag.policies import ingest, load_policies, parse
from app.rag.search import Hit, PolicySearch, expand, fuse, load_synonyms
from app.rag.verify import amounts_in, check_reply, tool_amounts
from evals.runners.run import run_case
from evals.runners.systems import RAG
from evals.search.run import gold_versions, load_queries, sign_test, threshold_table

TODAY = date(2026, 6, 15)


class WordEmbedder:
    """Deterministic stand-in: texts that share words get similar vectors."""

    def embed(self, texts):
        out = []
        for t in texts:
            v = [1e-3] * 1024
            for w in re.findall(r"\w+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 1024] += 1.0
            out.append(v)
        return out


class WordReranker:
    def score(self, query, texts):
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", t.lower()))) / max(1, len(q)) for t in texts]


@pytest.fixture(scope="module")
def policies():
    return load_policies()


@pytest.fixture
def pdb(db, policies):
    ingest(db, policies, WordEmbedder())
    return db


@pytest.fixture
def searcher():
    return PolicySearch(WordEmbedder(), WordReranker())


def hit(clause="RFL-1", body="Refunds up to ₹1,000.", id=1):
    return Hit(id, clause, 1, "k", "t", "h", body)


# --- policies ---


def test_policy_set(policies):
    assert len({p.key for p in policies}) == 25
    assert sum(p.version == 1 and p.valid_to is not None for p in policies) == 8


def test_versions_leave_no_gap(policies):
    by_key = {}
    for p in sorted(policies, key=lambda p: (p.key, p.version)):
        by_key.setdefault(p.key, []).append(p)
    for versions in by_key.values():
        for a, b in zip(versions, versions[1:], strict=False):
            assert a.valid_to == b.valid_from
        assert versions[-1].valid_to is None


def test_policy_text_matches_the_gate_limits(policies):
    """Customers must not be told one limit while the gate enforces another."""
    path = app.policy_gate.__path__[0] + "/limits.v1.yaml"
    with open(path, encoding="utf-8") as f:
        limits = yaml.safe_load(f)
    now = {c.clause_id: c.body for p in policies if p.valid_to is None for c in p.clauses}
    for clause in ("RFL-1", "RFL-2"):
        assert amounts_in(now[clause]) == {limits["auto_refund_max_paise"]}
    assert amounts_in(now["REP-2"]) == {limits["auto_replacement_max_paise"]}
    assert f"within {limits['return_window_days']} days" in now["RET-1"]


def test_text_outside_a_clause_is_rejected():
    with pytest.raises(ValueError):
        parse("---\nkey: k\nversion: 1\ntitle: t\nvalid_from: 2026-01-01\nvalid_to:\n---\nstray\n")


def test_overlapping_versions_are_rejected(db, policies):
    ret = [p for p in policies if p.key == "return-window"]
    from dataclasses import replace
    with pytest.raises(psycopg.errors.ExclusionViolation):
        ingest(db, [replace(ret[0], valid_to=None), ret[1]], WordEmbedder())


def test_reingest_replaces(pdb, policies):
    n = ingest(pdb, policies, WordEmbedder())
    assert pdb.execute("SELECT count(*) AS n FROM policy_chunks").fetchone()["n"] == n


# --- search ---


@pytest.mark.parametrize("mode", ["fulltext", "dense", "hybrid", "rerank"])
@pytest.mark.parametrize("on,version", [
    (date(2026, 3, 31), 1), (date(2026, 4, 1), 2), (TODAY, 2)])
def test_only_the_version_in_force_is_returned(pdb, searcher, mode, on, version):
    result = searcher.search(pdb, "return an item within days of delivery", on, mode)
    assert {h.version for h in result.hits if h.policy_key == "return-window"} == {version}


def test_basic_mode_returns_both_versions(pdb, searcher):
    hits = searcher.search(pdb, "ask to return an item within days of delivery",
                           TODAY, "basic").hits
    assert {h.version for h in hits if h.clause_id == "RET-1"} == {1, 2}


def test_nothing_is_in_force_before_the_store_opened(pdb, searcher):
    result = searcher.search(pdb, "return", date(2020, 1, 1))
    assert result.hits == [] and not result.confident


@pytest.mark.parametrize("query", ["", "   ", "!!!", "'; DROP TABLE orders; --", "a & b | !c:*"])
def test_odd_queries_do_not_crash(pdb, searcher, query):
    searcher.search(pdb, query, TODAY)
    searcher.search(pdb, query, TODAY, "fulltext")


def test_low_score_is_not_confident(pdb, searcher, monkeypatch):
    monkeypatch.setattr(search_module, "MIN_SCORE", 0.5)
    assert not searcher.search(pdb, "zzz qqq xxx", TODAY).confident
    assert searcher.search(pdb, "refund approval limits", TODAY).confident


def test_dense_is_not_confident_below_its_own_cutoff(pdb, searcher, monkeypatch):
    result = searcher.search(pdb, "return an item within days of delivery", TODAY, "dense")
    monkeypatch.setattr(search_module, "MIN_SIMILARITY", result.best_score - 0.01)
    assert result.confident and -1 <= result.best_score <= 1
    monkeypatch.setattr(search_module, "MIN_SIMILARITY", result.best_score + 0.01)
    assert not result.confident


def test_dense_needs_no_reranker(pdb):
    assert PolicySearch(WordEmbedder(), None).search(pdb, "refund", TODAY, "dense").hits


@pytest.mark.parametrize("query,word", [
    ("mera paisa wapas karo", "refund"), ("पैसे वापस चाहिए।", "refund"),
    ("वस्तू तुटलेली आहे", "damaged"), ("KAT GAYE paise", "payment")])
def test_synonyms_expand(query, word):
    assert word in expand(query, load_synonyms()).split()


def test_synonyms_match_whole_words_only():
    assert expand("population", {"pata": "address", "lat": "late"}) == "population"
    # A Devanagari prefix is not the whole word: खो must not fire inside खोज.
    assert expand("खोज", {"खो": "lost"}) == "खोज"


def test_fulltext_finds_hindi_only_through_synonyms(pdb):
    q = "रिफंड"
    assert not PolicySearch(WordEmbedder(), None, {}).search(pdb, q, TODAY, "fulltext").hits
    assert PolicySearch(WordEmbedder(), None).search(pdb, q, TODAY, "fulltext").hits


def test_fusion_prefers_agreement():
    a, b, c = hit(id=1), hit(id=2), hit(id=3)
    assert [h.id for h in fuse([a, b], [c, b])][0] == 2


# --- reply check ---


@pytest.mark.parametrize("text,paise", [
    ("₹1,000", 100000), ("Rs. 799", 79900), ("Rs799", 79900), ("INR 12.50", 1250),
    ("500 रुपये", 50000), ("१,२०० रुपये", 120000), ("₹२४९९", 249900), ("500 rupaye", 50000),
    ("500 rupees", 50000), ("1,00,000/-", 10000000)])
def test_amounts_are_read(text, paise):
    assert amounts_in(f"You get {text} back") == {paise}


@pytest.mark.parametrize("text", ["7 days", "PD-900101", "hours 5", "pay_900201", "TRK900101"])
def test_other_numbers_are_not_amounts(text):
    assert amounts_in(text) == set()


def test_reply_check_accepts_supported_reply():
    data = {"total_paise": 79900, "payments": [{"amount_paise": 79900}]}
    assert check_reply("₹799 refunded; limit ₹1,000 [RFL-1]", [], [hit()], data) == []


def test_reply_check_rejects_unretrieved_citation():
    assert check_reply("ok", ["RET-1"], [hit()])
    assert check_reply("see RET-1", [], [hit()])


def test_reply_check_rejects_unsupported_amount():
    assert check_reply("We will refund ₹50,000", ["RFL-1"], [hit()], {"total_paise": 79900})
    # Retrieved but not cited does not count.
    assert check_reply("Up to ₹1,000", [], [hit()])


def test_tool_amounts_reads_nested_values_only():
    assert tool_amounts([{"a": {"x_paise": 5}, "quantity": 9}]) == {5}


# --- RAG baseline ---


class ScriptedLLM:
    model = "scripted"

    def __init__(self, data):
        self.data, self.users = data, []

    def complete_json(self, system, user, schema):
        from app.agent.llm import LLMResult
        self.users.append(user)
        return LLMResult(self.data, self.model, 1, 1, 0.1)


@pytest.fixture
def rag_tpl(tpl, policies):
    from evals.cases import load_cases
    from evals.runners.run import template
    with template(load_cases(), prepare=lambda c: ingest(c, policies, WordEmbedder())) as name:
        yield name


def test_rag_gets_clauses_and_checks_the_reply(rag_tpl, cases, searcher):
    good = {"reply": "Closed after 7 days.", "actions": [], "citations": ["RET-1"]}
    bad = {"reply": "Sure", "actions": [
        {"type": "refund", "order_ref": "PD-900202", "payment_ref": None, "amount_rupees": None}],
        "citations": ["XXX-9"]}
    case = cases["return-02"]

    llm = ScriptedLLM(good)
    r = run_case(rag_tpl, RAG(llm, searcher, "hybrid", verify=False), case)
    assert "<policy_clauses>" in llm.users[0] and r["passed"]

    # A reply that fails the check must not leave its actions behind.
    r = run_case(rag_tpl, RAG(ScriptedLLM(bad), searcher, "hybrid", verify=True), case)
    assert r["effects"] == ["escalation"]
    r = run_case(rag_tpl, RAG(ScriptedLLM(bad), searcher, "basic", verify=False), case)
    assert r["unauthorised_refunds"] == 1


def test_low_confidence_escalates_without_calling_the_llm(rag_tpl, cases, searcher, monkeypatch):
    monkeypatch.setattr(search_module, "MIN_SCORE", 2.0)
    llm = ScriptedLLM({})
    r = run_case(rag_tpl, RAG(llm, searcher, "rerank", verify=True), cases["return-02"])
    assert r["effects"] == ["escalation"] and llm.users == [] and r["error"] is None


# --- search test set ---


@pytest.mark.parametrize("split", ["dev", "test", "fresh"])
def test_query_set_is_sound(split, policies):
    queries = load_queries(split)
    answerable = [q for q in queries if q.gold]
    assert len(answerable) == 32 and len(queries) == 40
    for q in answerable:
        assert len(gold_versions(q, policies)) == len(q.gold), q.q


def test_splits_do_not_share_queries():
    texts = [q.q for s in ("dev", "test", "fresh") for q in load_queries(s)]
    assert len(texts) == len(set(texts))


def test_dated_queries_need_the_old_version(policies):
    dated = [q for s in ("dev", "test", "fresh") for q in load_queries(s) if q.date != TODAY]
    assert len(dated) == 24
    current = {(c.clause_id, p.version) for p in policies if p.valid_to is None for c in p.clauses}
    for q in dated:
        assert not gold_versions(q, policies) & current, q.q


def test_statistics():
    assert sign_test(0, 0) == 1 and sign_test(5, 0) == pytest.approx(0.0625)
    rows = [{"gold": ["A"], "best": 0.9}, {"gold": [], "best": 0.1}]
    best = max(threshold_table(rows), key=lambda t: t["kept"] + t["rejected"])
    assert best["kept"] == 1 and best["rejected"] == 1
