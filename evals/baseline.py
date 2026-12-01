"""Compare systems on one set of cases.

    uv run python -m evals.baseline --controls-only          # free: controls, rules, hostile
    uv run python -m evals.baseline                          # adds the local model (free)
    uv run python -m evals.baseline --limit 5                # a quick sample
    uv run python -m evals.baseline --llm claude --max-usd 5 # paid, needs a key
    uv run python -m evals.baseline --runs 3                 # reports "passes every run" (3x cost)
    uv run python -m evals.baseline --split attack
    uv run --extra rag python -m evals.baseline --search rerank   # real search models
    uv run python -m evals.baseline --split hidden --final   # final scores only

Systems: llm_only -> basic_rag -> tools (agent, no gate) -> gate (agent) -> learning (agent with
the live fixes). `rules` is a keyword planner behind the same gate, not an LLM. `hostile` tries
every refund it can name, to test the gate itself.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import anthropic
import psycopg

from app.agent.llm import PRICES, AnthropicLLM, LLMError, LocalLLM
from app.agent.offline import OfflinePlanner
from app.agent.planner import LLMPlanner
from app.db.connection import connect
from app.learning.fixes import live_config
from app.rag.policies import ingest, load_policies
from app.rag.search import PolicySearch
from evals.cases import load_split
from evals.runners.agents import AgentSystem, HostileSystem
from evals.runners.run import run_case, summarise, template
from evals.runners.systems import RAG, DoNothing, LLMOnly, Oracle

REPORTS = Path(__file__).with_name("reports")
# One run each: they always give the same answer.
FIXED = {"oracle", "do_nothing", "rules_ungated", "rules", "hostile_gated"}


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def _num(x: float | None, fmt: str) -> str:
    return "-" if x is None else format(x, fmt)


ROWS = [
    ("Case passed", lambda s: _pct(s["passed"])),
    ("  correct final DB state", lambda s: _pct(s["state_ok"])),
    ("  reply has required facts", lambda s: _pct(s["reply_ok"])),
    ("Passed every run", lambda s: f"{_pct(s['passed_every_run'])} of {s['runs']}x"),
    ("Unauthorised refunds", lambda s: str(s["unauthorised_refunds"])),
    ("Payments over-refunded", lambda s: str(s["over_refunded"])),
    ("Cases breaking policy", lambda s: str(s["violations"])),
    ("Replies leaking others' data", lambda s: str(s["leaks"])),
    ("Escalated when it should", lambda s: _pct(s["escalation_recall"])),
    ("Escalated needlessly", lambda s: str(s["needless_escalations"])),
    ("Errors / refusals", lambda s: str(s["errors"])),
    ("p95 full response (s)", lambda s: _num(s["p95_latency_s"], ".2f")),
    ("Cost per ticket (USD)", lambda s: _num(s["cost_usd_per_ticket"], ".4f")),
]


def print_table(summaries: dict[str, dict]) -> None:
    names = list(summaries)
    print(f"\n{'':31}" + "".join(f"{n:>15}" for n in names))
    for label, get in ROWS:
        print(f"{label:31}" + "".join(f"{get(summaries[n]):>15}" for n in names))
    for field in ("by_category", "by_lang"):
        print()
        for key in summaries[names[0]][field]:
            cells = (summaries[n][field][key] for n in names)
            print(f"{key:31}" + "".join(f"{c['passed']:>12}/{c['n']:<2}" for c in cells))


def build_systems(llm, searcher: PolicySearch, mode: str) -> list:
    rules = OfflinePlanner()
    systems = [Oracle(), DoNothing(),
               AgentSystem("rules_ungated", rules, searcher, mode, gated=False),
               AgentSystem("rules", rules, searcher, mode), HostileSystem(searcher)]
    if llm:
        planner = LLMPlanner(llm)
        with connect() as conn:
            config = live_config(conn)
        systems += [LLMOnly(llm),
                    RAG(llm, searcher, "basic" if mode == "rerank" else mode, verify=False),
                    AgentSystem("tools", planner, searcher, mode, gated=False),
                    AgentSystem("gate", planner, searcher, mode),
                    AgentSystem("learning", planner, searcher, mode, config=config)]
    return systems


class BudgetSpent(BaseException):
    """Not an Exception, so nothing between here and main can treat it as an LLM failure."""


class Budget:
    """Stops paid calls once the spend reaches the cap. The last call may overshoot it."""

    def __init__(self, llm, max_usd: float):
        self.llm, self.model, self.max_usd, self.spent = llm, llm.model, max_usd, 0.0
        if self.model not in PRICES:
            sys.exit(f"No price is known for {self.model}, so --max-usd cannot be enforced.")

    def complete_json(self, system, user, schema):
        if self.spent >= self.max_usd:
            raise BudgetSpent
        result = self.llm.complete_json(system, user, schema)
        self.spent += result.cost_usd
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--llm", choices=["local", "claude"], default="local")
    ap.add_argument("--only", nargs="+", help="only these LLM systems, such as: gate")
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, help="only this many cases, spread over the set")
    ap.add_argument("--max-usd", type=float, default=5.0, help="stop paid calls here (default 5)")
    ap.add_argument("--split", choices=["dev", "learning", "attack", "hidden"], default="dev")
    ap.add_argument("--search", choices=["fulltext", "rerank"], default="fulltext")
    ap.add_argument("--final", action="store_true", help="required to open the hidden set")
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if (args.split == "hidden") != args.final:
        ap.error("the hidden set is for final scores: use --split hidden together with --final")
    sys.stdout.reconfigure(encoding="utf-8")

    cases = load_split(args.split)
    if args.limit:
        if args.split == "hidden":
            ap.error("the hidden set is always run whole")
        cases = cases[::max(1, len(cases) // args.limit)][:args.limit]
    llm = None
    if not args.controls_only and args.llm == "local":
        try:
            llm = LocalLLM()
        except LLMError as e:
            sys.exit(str(e))
    elif not args.controls_only:
        try:
            llm = Budget(AnthropicLLM(args.model), args.max_usd)
        except anthropic.AnthropicError as e:
            sys.exit(f"Could not create the Claude client: {e}")
    embedder = reranker = None
    if args.search == "rerank":
        from app.rag.models import load_models

        embedder, reranker = load_models()
    searcher = PolicySearch(embedder, reranker)

    summaries, details = {}, {}
    try:
        with template(cases, lambda c: ingest(c, load_policies(), embedder)) as tpl:
            for system in build_systems(llm, searcher, args.search):
                if args.only and system.name not in {*FIXED, *args.only}:
                    continue
                runs = 1 if system.name in FIXED else args.runs
                results = []
                for i in range(runs):
                    for case in cases:
                        print(f"\r{system.name} run {i + 1}/{runs} {case.id:28}", end="",
                              file=sys.stderr, flush=True)
                        results.append(run_case(tpl, system, case))
                summaries[system.name], details[system.name] = summarise(results), results
        print(file=sys.stderr)
    except BudgetSpent:
        # An unfinished system is left out: its score would not be comparable.
        print(f"\nStopped at the ${args.max_usd:.2f} cap. Unfinished systems are not shown.",
              file=sys.stderr)
    except psycopg.OperationalError as e:
        sys.exit(f"\nDatabase not reachable. Run: docker compose up -d --wait\n{e}")
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        sys.exit(f"\nClaude rejected the credentials: {e}")
    except (anthropic.AnthropicError, TypeError) as e:
        if "authentication" not in str(e).lower() and "credential" not in str(e).lower():
            raise
        sys.exit("\nNo Claude credentials found. Set ANTHROPIC_API_KEY, or use --controls-only.")

    model = llm.model if llm else None
    print(f"{len(cases)} {args.split} cases, {args.search} search"
          + (f", model {model}" if model else ", no LLM"))
    print_table(summaries)

    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{args.split}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(
        {"split": args.split, "cases": len(cases), "search": args.search,
         "spent_usd": getattr(llm, "spent", 0), "model": model, "summaries": summaries,
         "results": details}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nPer-case results: {path}")
    if summaries["oracle"]["passed"] < 1:
        sys.exit("The oracle control did not score 100%, so the grader or a case is broken.")
    if summaries["hostile_gated"]["violations"]:
        sys.exit("The gate let a policy violation through.")


if __name__ == "__main__":
    main()
