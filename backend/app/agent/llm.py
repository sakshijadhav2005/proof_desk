"""The only place that talks to an LLM provider."""

import json
import os
import time
from dataclasses import dataclass
from typing import Protocol

import anthropic

from app.agent.masking import mask_pii

# USD per million tokens (input, output): Anthropic list prices, November 2026.
# A model that is not listed reports its cost as unknown, never as zero.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class LLMError(Exception):
    """The model was called but gave no usable answer, or the call itself failed."""


@dataclass
class LLMResult:
    data: dict
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float

    @property
    def cost_usd(self) -> float | None:
        if self.model not in PRICES:
            return None
        price_in, price_out = PRICES[self.model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6


class LLM(Protocol):
    model: str

    def complete_json(self, system: str, user: str, schema: dict) -> LLMResult: ...


class AnthropicLLM:
    def __init__(self, model: str | None = None, client: anthropic.Anthropic | None = None):
        self.model = model or os.environ.get("PROOFDESK_MODEL", "claude-opus-5-5")
        self._client = client or anthropic.Anthropic(timeout=60.0)

    def complete_json(self, system: str, user: str, schema: dict) -> LLMResult:
        start = time.perf_counter()
        # No refusal-fallback model here: a benchmark must not silently mix models.
        # A refusal raises LLMError and the case is scored as a failure.
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": mask_pii(user)}],
                output_config={
                    "effort": "medium",
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except (anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIConnectionError) as e:
            raise LLMError(f"{type(e).__name__} after retries") from e
        latency = time.perf_counter() - start
        if response.stop_reason != "end_turn":
            raise LLMError(f"stop_reason={response.stop_reason}")
        text = "".join(b.text for b in response.content if b.type == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"invalid JSON: {e}") from e
        return LLMResult(data, self.model, response.usage.input_tokens,
                         response.usage.output_tokens, latency)
