"""The only place that talks to an LLM provider."""

import json
import os
import time
from dataclasses import dataclass
from typing import Protocol

import anthropic
import httpx

from app.agent.masking import mask_pii

# USD per million tokens (input, output): paid list prices, December 2026. Gemini's free tier costs
# nothing, but the code cannot see which tier a key is on, so it counts the list price.
# A model that is not listed reports its cost as unknown, never as zero.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.6-flash": (0.75, 3.75),  # doubles on 1 January 2027
    "gemini-3.8-flash": (0.75, 3.75),  # doubles on 1 January 2027
}


class LLMError(Exception):
    """The model was called but gave no usable answer, or the call itself failed."""


@dataclass
class LLMResult:
    data: dict
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float  # the call itself
    wall_s: float | None = None  # including waits for quota; differs when a saved answer is used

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


class RateLimited(LLMError):
    """The provider's quota is used up for now. Says nothing about the model's quality."""


class GeminiLLM:
    """Google Gemini over REST. The key comes from GEMINI_API_KEY and is sent in a header, so it
    never appears in a URL or an error message. On the free tier Google may use the content to
    improve its products: made-up customers only."""

    def __init__(self, model: str | None = None, key: str | None = None,
                 client: httpx.Client | None = None, retries: int = 1):
        key = key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("Set GEMINI_API_KEY to use Gemini.")
        self.model = model or os.environ.get("PROOFDESK_GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._headers = {"x-goog-api-key": key}
        self._client = client or httpx.Client(timeout=60)
        self._retries = retries
        self._url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}"
        # Checks the key and the model name without using any generation quota.
        try:
            r = self._client.get(self._url, headers=self._headers)
        except httpx.HTTPError as e:
            raise LLMError(f"Gemini cannot be reached: {type(e).__name__}") from e
        if r.status_code != 200:
            raise LLMError(f"Gemini refused the key or does not know {self.model} "
                           f"(HTTP {r.status_code}).")

    def complete_json(self, system: str, user: str, schema: dict) -> LLMResult:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": mask_pii(user)}]}],
            # Thinking tokens count towards the maximum.
            "generationConfig": {"temperature": 0, "seed": 1, "maxOutputTokens": 4000,
                                 "responseMimeType": "application/json",
                                 "responseJsonSchema": simple_schema(schema)},
        }
        for attempt in range(self._retries + 1):
            start = time.perf_counter()
            try:
                r = self._client.post(f"{self._url}:generateContent", headers=self._headers,
                                      json=body)
            except httpx.HTTPError as e:
                raise LLMError(f"Gemini: {type(e).__name__}") from e
            latency = time.perf_counter() - start
            if r.status_code not in (429, 500, 503) or attempt == self._retries:
                break
            time.sleep(_retry_delay(r, attempt))
        if r.status_code == 429:
            raise RateLimited("Gemini quota reached")
        if r.status_code != 200:
            raise LLMError(f"Gemini: HTTP {r.status_code}")
        try:
            data = r.json()
            candidate = data["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise LLMError(f"finishReason={candidate.get('finishReason')}")
            text = "".join(x.get("text", "") for x in candidate["content"]["parts"]
                           if not x.get("thought"))
            answer, usage = json.loads(text), data["usageMetadata"]
            # Thinking is billed as output.
            out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
            return LLMResult(answer, self.model, usage["promptTokenCount"], out, latency)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMError(f"Gemini: unreadable answer ({type(e).__name__})") from e


def _retry_delay(r: httpx.Response, attempt: int) -> float:
    """What the server asks for, when it says, up to a minute."""
    try:
        for d in r.json()["error"]["details"]:
            if "retryDelay" in d:
                return min(60.0, max(0.0, float(d["retryDelay"].removesuffix("s"))) + 0.5)
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return min(60.0, 2.0 * 2**attempt)


def simple_schema(schema: dict) -> dict:
    """The same schema in the plainest form: references written out, "X or null" as a type list,
    and titles dropped. Gemini documents these forms; it does not document $defs."""
    defs = schema.get("$defs", {})

    def walk(x):
        if isinstance(x, list):
            return [walk(v) for v in x]
        if not isinstance(x, dict):
            return x
        if "$ref" in x:
            return walk(defs[x["$ref"].rsplit("/", 1)[-1]])
        if "anyOf" in x:
            types = [v.get("type") for v in x["anyOf"]]
            if all(isinstance(t, str) for t in types) and all(len(v) == 1 for v in x["anyOf"]):
                return {"type": types}
        return {k: {n: walk(v) for n, v in val.items()} if k == "properties" else walk(val)
                for k, val in x.items() if k not in ("$defs", "title")}

    return walk(schema)
