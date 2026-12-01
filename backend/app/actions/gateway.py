"""Payment gateways. Both are safe to call again with the same key."""

import hashlib
import hmac
import threading
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx


class GatewayRejected(Exception):
    """The gateway definitely did not refund."""


class GatewayUnknown(Exception):
    """No clear answer, so the refund may have happened. Retry with the same key."""


@dataclass(frozen=True)
class GatewayRefund:
    gateway_ref: str
    status: Literal["pending", "processed", "failed"]


class Gateway(Protocol):
    name: str

    def refund(self, payment_ref: str, amount_paise: int, key: str) -> GatewayRefund: ...


class FakeGateway:
    """Default. Moves no money; remembers keys so a retry returns the first answer."""

    name = "fake"

    def __init__(self):
        self._done: dict[str, GatewayRefund] = {}
        self._lock = threading.Lock()

    def refund(self, payment_ref, amount_paise, key):
        with self._lock:
            ref = "fake_" + hashlib.sha256(key.encode()).hexdigest()[:14]
            return self._done.setdefault(key, GatewayRefund(ref, "processed"))


class RazorpayGateway:
    """Razorpay test mode. Refuses live keys."""

    name = "razorpay_test"

    def __init__(self, key_id: str, key_secret: str, client: httpx.Client | None = None):
        if not key_id.startswith("rzp_test_"):
            raise ValueError("ProofDesk only accepts Razorpay test keys (rzp_test_...)")
        self._client = client or httpx.Client(timeout=15)
        self._auth = (key_id, key_secret)

    def refund(self, payment_ref, amount_paise, key):
        try:
            r = self._client.post(
                f"https://api.razorpay.com/v1/payments/{payment_ref}/refund",
                auth=self._auth, headers={"X-Refund-Idempotency": key},
                json={"amount": amount_paise, "speed": "normal", "receipt": key})
        except httpx.HTTPError as e:
            raise GatewayUnknown(type(e).__name__) from e
        # 409: the same key is still in progress. 429 and 5xx: no clear answer.
        if r.status_code in (409, 429) or r.status_code >= 500:
            raise GatewayUnknown(f"HTTP {r.status_code}")
        if r.status_code >= 400:
            raise GatewayRejected(f"HTTP {r.status_code}")
        try:
            data = r.json()
            return GatewayRefund(data["id"], data["status"])
        except (ValueError, KeyError) as e:
            raise GatewayUnknown("unreadable response") from e


def verify_signature(body: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.encode(), signature.encode())
