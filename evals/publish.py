"""Write the results page's data from the newest full report of each set.

    uv run python -m evals.publish

Partial runs (--limit) are never published. The newest report wins, not the best one.
"""

import json
from datetime import datetime
from pathlib import Path

REPORTS = Path(__file__).with_name("reports")
OUT = Path(__file__).resolve().parents[1] / "web" / "public" / "results.json"
SIZES = {"dev": 60, "learning": 40, "attack": 30, "hidden": 50}
KEEP = ("n", "runs", "passed", "state_ok", "passed_every_run", "unauthorised_refunds",
        "over_refunded", "violations", "leaks", "escalation_recall", "p95_latency_s",
        "cost_usd_per_ticket", "by_lang")


def newest(split: str, size: int, folder: Path = REPORTS) -> dict | None:
    for path in sorted(folder.glob(f"{split}-*.json"), reverse=True):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["summaries"]["oracle"]["n"] == size:
            stamp = datetime.strptime(path.stem.removeprefix(f"{split}-"), "%Y%m%d-%H%M%S")
            return {"split": split, "date": f"{stamp:%d %B %Y}", "model": report["model"],
                    "search": report["search"],
                    "systems": {name: {k: s[k] for k in KEEP}
                                for name, s in report["summaries"].items()}}
    return None


def main() -> None:
    found = [r for split, size in SIZES.items() if (r := newest(split, size))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"{OUT}: {', '.join(r['split'] for r in found)}")


if __name__ == "__main__":
    main()
