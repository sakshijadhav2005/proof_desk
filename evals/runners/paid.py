"""Wraps an LLM for evals: a spending cap, a pace, and saved answers so a run can be resumed."""

import hashlib
import json
import time
from pathlib import Path

from app.agent.llm import LLM, PRICES, LLMError, LLMResult, RateLimited

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "answers"


class Stopped(BaseException):
    """Not an Exception, so nothing can score a spent quota as a failed case."""


class Budget:
    def __init__(self, llm: LLM, max_usd: float, rpm: int, folder: Path = CACHE):
        self.model, self.max_usd, self.spent = llm.model, max_usd, 0.0
        if self.model not in PRICES:
            raise LLMError(f"No price is known for {self.model}, so the cap cannot be enforced.")
        self.tag = ""  # one system in one run; answers are never shared between these
        self._llm, self._gap, self._last, self._folder = llm, 60 / rpm, 0.0, folder

    def complete_json(self, system: str, user: str, schema: dict) -> LLMResult:
        start = time.perf_counter()
        key = json.dumps([self.model, self.tag, system, user, schema], sort_keys=True)
        path = self._folder / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if path.exists():
            r = LLMResult(**json.loads(path.read_text(encoding="utf-8")))
        else:
            if self.spent >= self.max_usd:
                raise Stopped(f"Stopped at the ${self.max_usd:.2f} cap.")
            time.sleep(max(0.0, self._last + self._gap - time.monotonic()))
            self._last = time.monotonic()
            try:
                r = self._llm.complete_json(system, user, schema)
            except RateLimited:
                raise Stopped("The provider's quota is used up for now.") from None
            self.spent += r.cost_usd or 0
            self._folder.mkdir(parents=True, exist_ok=True)
            saved = {k: v for k, v in vars(r).items() if k != "wall_s"}
            path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        r.wall_s = time.perf_counter() - start
        return r
