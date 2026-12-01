"""A sheet for fluent speakers, covering every non-English text the project wrote.

    uv run python -m evals.language_review        # writes evals/reports/language_review.csv

The reviewer fills in the last two columns. Hidden cases are included: give the sheet to people
who do not work on the agent.
"""

import csv

from app.agent.planner import _PHRASES
from evals.baseline import REPORTS
from evals.cases import load_split
from evals.search.run import load_queries


def rows() -> list[list[str]]:
    out = []
    for split in ("dev", "learning", "attack", "hidden"):
        out += [["customer message", c.id, c.lang, c.message, c.id.split("-", 2)[-1]]
                for c in load_split(split) if c.lang != "en"]
    for split in ("dev", "test"):
        out += [["search question", f"{split}-{i}", q.lang, q.q,
                 ", ".join(q.gold) or "no policy answers this"]
                for i, q in enumerate(load_queries(split), 1) if q.lang != "en"]
    for key, texts in _PHRASES.items():
        out += [["our reply", key, lang, text, texts["en"]]
                for lang, text in texts.items() if lang != "en"]
    return out


def main() -> None:
    path = REPORTS / "language_review.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # the BOM is for Excel
        w = csv.writer(f)
        w.writerow(["kind", "id", "language", "text", "meant to say", "natural? (yes/no)",
                    "better wording"])
        w.writerows(rows())
    print(f"{path}: {len(rows())} texts")


if __name__ == "__main__":
    main()
