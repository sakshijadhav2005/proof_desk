"""Compare search modes on the query set.

    uv run --extra rag python -m evals.search.run           # dev split
    uv run --extra rag python -m evals.search.run --test    # scores to quote; do not tune on it
    uv run --extra rag python -m evals.search.run --fresh   # second test set, for dense search
"""

import argparse
import datetime as dt
import json
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from app.db.seed import NOW
from app.rag import search as search_module
from app.rag.models import load_for
from app.rag.policies import Policy, ingest, load_policies
from app.rag.search import MIN_SCORE, PolicySearch
from evals.runners.run import clone, percentile, template

QUERIES = Path(__file__).with_name("queries.yaml")
REPORTS = Path(__file__).resolve().parents[1] / "reports"
MODES = ["basic", "fulltext", "dense", "hybrid", "rerank"]


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lang: Literal["en", "hi", "mr", "hinglish"]
    q: str
    gold: list[str]
    date: dt.date = NOW.date()


def load_queries(split: str) -> list[Query]:
    return [Query(**q) for q in yaml.safe_load(QUERIES.read_text(encoding="utf-8"))[split]]


def gold_versions(query: Query, policies: list[Policy]) -> set[tuple[str, int]]:
    """(clause, version) pairs that are correct on the query's date."""
    return {(c.clause_id, p.version) for p in policies for c in p.clauses
            if c.clause_id in query.gold and p.valid_from <= query.date
            and (p.valid_to is None or query.date < p.valid_to)}


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact p-value that a paired difference this lopsided is luck."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(max(wins, losses), n + 1)) / 2**n
    return min(1.0, 2 * tail)


def evaluate(conn, searcher: PolicySearch, queries: list[Query], policies: list[Policy],
             mode: str) -> list[dict]:
    rows = []
    for q in queries:
        start = time.perf_counter()
        result = searcher.search(conn, q.q, q.date, mode)
        elapsed = time.perf_counter() - start
        gold = gold_versions(q, policies)
        found = [(h.clause_id, h.version) for h in result.hits]
        rank = next((i for i, f in enumerate(found, 1) if f in gold), None)
        stale = any(c in q.gold and (c, v) not in gold for c, v in found)
        rows.append({"q": q.q, "lang": q.lang, "dated": q.date != NOW.date(), "gold": q.gold,
                     "found": found, "rank": rank, "stale": stale, "best": result.best_score,
                     "seconds": elapsed})
    return rows


def metrics(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["gold"]]

    def hit(items, k):
        return sum(r["rank"] is not None and r["rank"] <= k for r in items)

    by = defaultdict(list)
    for r in ans:
        by[r["lang"]].append(r)
        by["older date" if r["dated"] else "today"].append(r)
    return {"n": len(ans), "hit1": hit(ans, 1), "hit5": hit(ans, 5),
            "mrr": sum(1 / r["rank"] for r in ans if r["rank"]) / len(ans),
            "stale": sum(r["stale"] for r in ans),
            "p95_s": percentile([r["seconds"] for r in rows], 0.95),
            "by": {k: [hit(v, 5), len(v)] for k, v in by.items()}}


def threshold_table(rows: list[dict]) -> list[dict]:
    """For each cut-off: answerable queries kept, and unanswerable ones sent to a person."""
    ans = [r["best"] for r in rows if r["gold"]]
    none = [r["best"] for r in rows if not r["gold"]]
    scores = sorted(set(ans + none))  # cut halfway between neighbours; scores crowd near 0
    cuts = [0.0, *((a + b) / 2 for a, b in zip(scores, scores[1:], strict=False))]
    return [{"cut": c, "kept": sum(s >= c for s in ans), "answerable": len(ans),
             "rejected": sum(s < c for s in none), "unanswerable": len(none)} for c in cuts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-rerank", action="store_true", help="skip the 2.3 GB reranker")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    split = "fresh" if args.fresh else "test" if args.test else "dev"
    queries, policies = load_queries(split), load_policies()
    modes = [x for x in MODES if x != "rerank" or not args.no_rerank]
    embedder, reranker = load_for(modes[-1] if modes[-1] == "rerank" else "dense")
    searcher = PolicySearch(embedder, reranker)

    results = {}
    with template([]) as tpl, clone(tpl) as conn:
        ingest(conn, policies, embedder)
        for mode in modes:
            searcher.search(conn, "warm up", NOW.date(), mode)
            results[mode] = evaluate(conn, searcher, queries, policies, mode)

    m = {mode: metrics(rows) for mode, rows in results.items()}
    n = m["basic"]["n"]
    print(f"{split} split: {n} answerable queries, {len(queries) - n} unanswerable\n")
    print(f"{'':26}" + "".join(f"{x:>10}" for x in modes))
    for label, key in [("Right clause in top 5", "hit5"), ("Right clause first", "hit1"),
                       ("Old version in top 5", "stale")]:
        print(f"{label:26}" + "".join(f"{m[x][key]:>10}" for x in modes))
    print(f"{'MRR@5':26}" + "".join(f"{m[x]['mrr']:>10.2f}" for x in modes))
    print(f"{'p95 seconds':26}" + "".join(f"{m[x]['p95_s']:>10.2f}" for x in modes))
    print("\nRight clause in top 5, by group")
    for key, (_, size) in m["basic"]["by"].items():
        print(f"{key + f' (n={size})':26}" + "".join(f"{m[x]['by'][key][0]:>10}" for x in modes))

    print("\nAgainst basic, query by query (top 5 | first)")
    for mode in modes[1:]:
        cells = []
        for k in (5, 1):
            pairs = [(bool(a["rank"] and a["rank"] <= k), bool(b["rank"] and b["rank"] <= k))
                     for a, b in zip(results[mode], results["basic"], strict=True) if a["gold"]]
            w = sum(a and not b for a, b in pairs)
            lost = sum(b and not a for a, b in pairs)
            cells.append(f"+{w} -{lost} (p={sign_test(w, lost):.2f})")
        print(f"  {mode:10} " + " | ".join(cells))

    if "rerank" in modes:
        print("\nMissed by rerank:")
        for r in results["rerank"]:
            if r["gold"] and r["rank"] is None:
                got = [c for c, _ in r["found"]]
                print(f"  [{r['lang']}] {r['q']}  want {r['gold']}  got {got}")

        print(f"\nEscalation cut-off, current MIN_SCORE = {MIN_SCORE}")
        table = threshold_table(results["rerank"])
        if split == "dev":
            for t in table:
                print(f"  {t['cut']:.6f}  keeps {t['kept']}/{t['answerable']}"
                      f"  escalates {t['rejected']}/{t['unanswerable']}")
        rows = results["rerank"]
        kept = sum(r["best"] >= search_module.MIN_SCORE for r in rows if r["gold"])
        rejected = sum(r["best"] < search_module.MIN_SCORE for r in rows if not r["gold"])
        print(f"  at MIN_SCORE: keeps {kept}/{n}, escalates {rejected}/{len(rows) - n}")

    rows, least = results["dense"], search_module.MIN_SIMILARITY
    print(f"\nDense cut-off, current MIN_SIMILARITY = {least}")
    if split == "dev":
        for t in threshold_table(rows):
            print(f"  {t['cut']:.4f}  keeps {t['kept']}/{t['answerable']}"
                  f"  escalates {t['rejected']}/{t['unanswerable']}")
    print(f"  at MIN_SIMILARITY: keeps {sum(r['best'] >= least for r in rows if r['gold'])}/{n}, "
          f"escalates {sum(r['best'] < least for r in rows if not r['gold'])}/{len(rows) - n}")

    path = REPORTS / f"search-{split}-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"metrics": m, "results": results}, ensure_ascii=False, indent=1,
                               default=str), encoding="utf-8")
    print(f"\nPer-query results: {path}")


if __name__ == "__main__":
    main()
