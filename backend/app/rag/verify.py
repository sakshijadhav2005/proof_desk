"""Check a drafted reply before it is sent. Code only, no LLM."""

import re

from app.rag.search import Hit

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUM = r"\d[\d,]*(?:\.\d+)?"
_AMOUNT = re.compile(
    rf"(?:₹|\brs\.?|\binr|रु\.?|रू\.?)\s*({_NUM})"
    rf"|({_NUM})\s*(?:/-|rupees?\b|rupay[ae]\b|rs\b|inr\b|रुप|₹)",
    re.IGNORECASE)
_INLINE = re.compile(r"\b[A-Z]{3}-\d+\b")


def amounts_in(text: str) -> set[int]:
    """Money amounts written in a text, in paise. A bare number is not treated as money."""
    found = set()
    for a, b in _AMOUNT.findall(text.translate(_DIGITS)):
        found.add(round(float((a or b).replace(",", "")) * 100))
    return found


def tool_amounts(data) -> set[int]:
    """Every *_paise value in what the tools returned."""
    if isinstance(data, dict):
        out = {v for k, v in data.items() if k.endswith("_paise") and isinstance(v, int)}
        return out.union(*(tool_amounts(v) for v in data.values()))
    if isinstance(data, list):
        return set().union(*(tool_amounts(v) for v in data))
    return set()


_REF = re.compile(r"(?<![A-Za-z0-9])(?:PD-\d+|pay_\w+|TRK\d+|rfnd_\w+|fake_\w+)", re.IGNORECASE)


def unsupported_refs(reply: str, data, message: str) -> list[str]:
    """Order, payment, tracking and refund refs that came from neither the records nor the
    customer. Stops a reply from leaking or inventing one."""
    known = {r.casefold().rstrip("_") for r in _REF.findall(f"{_text(data)} {message}")}
    return [f"ref {r} is not in the records" for r in dict.fromkeys(_REF.findall(reply))
            if r.casefold().rstrip("_") not in known]


def _text(data) -> str:
    if isinstance(data, dict):
        return " ".join(_text(v) for v in data.values())
    if isinstance(data, list):
        return " ".join(_text(v) for v in data)
    return str(data)


def check_reply(reply: str, citations: list[str], retrieved: list[Hit],
                tool_data=None) -> list[str]:
    """Reasons to reject the reply; empty means it may be sent.

    An amount must come from tool data or from a clause the reply cites. A clause id written
    in the text counts as a citation, so it cannot be used to skip the check.
    """
    by_id = {h.clause_id: h for h in retrieved}
    cited = set(citations) | set(_INLINE.findall(reply))
    problems = [f"cites {c}, which was not retrieved" for c in sorted(cited - by_id.keys())]
    allowed = tool_amounts(tool_data)
    for c in cited & by_id.keys():
        allowed |= amounts_in(by_id[c].body)
    problems += [f"amount {p / 100:g} is not in the records or cited policy"
                 for p in sorted(amounts_in(reply) - allowed)]
    return problems
