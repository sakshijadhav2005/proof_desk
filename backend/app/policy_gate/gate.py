"""The policy gate. Pure code: no LLM, no database, no clock of its own.

It decides from facts the server loaded. The proposal only says what is being asked for; nothing
in it (reason text, amount, refs) is believed without a matching fact.
"""

from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict

IST = ZoneInfo("Asia/Kolkata")
LIMITS_FILE = Path(__file__).with_name("limits.v1.yaml")

Reason = Literal["change_of_mind", "damaged", "wrong_item", "lost", "cancelled",
                 "payment_no_order", "duplicate_charge", "not_received", "payment_pending",
                 "other"]


class Proposal(BaseModel):
    """What the agent asks for. No customer id: the server supplies that."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["refund", "replacement", "investigation", "escalate"]
    order_ref: str | None
    payment_ref: str | None
    amount_paise: int | None  # null means everything still refundable on the payment
    reason: Reason
    summary: str


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    return_window_days: int
    auto_refund_max_paise: int
    auto_replacement_max_paise: int
    risk_flag_needs_approval: bool
    photo_required_for: tuple[str, ...]


@lru_cache
def load_limits(path: Path = LIMITS_FILE) -> Limits:
    return Limits(**yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Payment:
    ref: str
    status: str
    amount_paise: int
    refunded_paise: int  # every refund that has not failed, including pending ones


@dataclass(frozen=True)
class Facts:
    order_ref: str
    order_status: str
    total_paise: int
    payments: tuple[Payment, ...]
    shipment_status: str | None
    delivered_at: datetime | None
    risk_flag: bool
    has_photo: bool
    open_investigation: bool
    replacement_exists: bool
    requested_at: datetime


@dataclass(frozen=True)
class Decision:
    outcome: Literal["allow", "approve", "deny", "need_evidence"]
    reasons: list[str] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    amount_paise: int | None = None


def _deny(reason: str, *clauses: str) -> Decision:
    return Decision("deny", [reason], list(clauses))


def window_open(f: Facts, limits: Limits) -> bool:
    """Counted in calendar days in India, from the delivery date."""
    if f.delivered_at is None:
        return False
    days = (f.requested_at.astimezone(IST).date() - f.delivered_at.astimezone(IST).date()).days
    return 0 <= days <= limits.return_window_days


def _goods(f: Facts, reason: str, limits: Limits) -> Decision | None:
    """Checks shared by refunds and replacements of delivered or lost goods. None means passed."""
    if reason == "lost":
        return None if f.shipment_status == "lost" else _deny("not_lost", "LST-1")
    if f.order_status != "delivered" or f.delivered_at is None:
        return _deny("not_delivered", "CAN-1" if f.order_status in ("confirmed", "packed")
                     else "RET-3")
    if reason == "change_of_mind" and not window_open(f, limits):
        return _deny("window_closed", "RET-1", "RET-2")
    if reason == "damaged" and not window_open(f, limits):
        return _deny("window_closed", "DMG-1")
    if reason in limits.photo_required_for and not f.has_photo:
        return Decision("need_evidence", ["photo_required"],
                        ["DMG-2" if reason == "damaged" else "WRG-1"])
    return None


def decide_refund(f: Facts, payment: Payment, amount: int | None, reason: str,
                  limits: Limits) -> Decision:
    if payment.status != "captured":
        return _deny("payment_not_captured", "PEN-2" if payment.status == "pending" else "FPY-1")
    remaining = payment.amount_paise - payment.refunded_paise
    amount = remaining if amount is None else amount
    if amount <= 0 or amount > remaining:
        return _deny("exceeds_paid", "RFL-3")
    if f.replacement_exists:
        return _deny("already_replaced", "REP-3")
    if f.open_investigation and reason != "duplicate_charge":
        return _deny("under_investigation", "NDI-3")

    live = [p for p in f.payments
            if p.status == "captured" and p.refunded_paise < p.amount_paise]
    if reason in ("change_of_mind", "damaged", "wrong_item", "lost"):
        failed = _goods(f, reason, limits)
        if failed:
            return failed
    elif reason == "cancelled":
        if f.order_status != "cancelled":
            return _deny("not_cancelled", "CAN-3")
    elif reason == "payment_no_order":
        if f.order_status != "payment_failed":
            return _deny("order_exists", "CNO-1")
    elif reason == "duplicate_charge":
        same = [p for p in live if p.amount_paise == payment.amount_paise]
        if len(same) < 2:
            return _deny("not_duplicate", "DUP-1")
    elif reason == "not_received":
        return _deny("investigate_first", "NDI-1", "NDI-3")
    else:
        return _deny("no_valid_reason")

    why: list[str] = []
    clauses: list[str] = []
    # Judged on the whole payment and on the order's earlier refunds, not on this amount alone,
    # so a large refund cannot be taken in small pieces.
    total = amount + sum(p.refunded_paise for p in f.payments)
    if max(total, payment.amount_paise) > limits.auto_refund_max_paise:
        why.append("above_limit")
        clauses.append("RFL-2")
    if f.risk_flag and limits.risk_flag_needs_approval:
        why.append("risk_flag")
        clauses.append("RSK-1")
    if reason == "wrong_item":  # WRG-2 refunds only when out of stock, which staff check
        why.append("stock_check")
        clauses.append("WRG-2")
    if why:
        return Decision("approve", why, clauses, amount)
    basis = {"change_of_mind": "RET-1", "damaged": "DMG-3", "lost": "LST-1", "cancelled": "CAN-3",
             "payment_no_order": "CNO-1", "duplicate_charge": "DUP-1"}[reason]
    return Decision("allow", ["eligible"], [basis, "RFL-1"], amount)


def decide_replacement(f: Facts, reason: str, limits: Limits) -> Decision:
    if reason not in ("damaged", "wrong_item", "lost"):
        return _deny("investigate_first" if reason == "not_received" else "no_valid_reason",
                     "REP-1")
    if any(p.refunded_paise for p in f.payments):
        return _deny("already_refunded", "REP-3")
    if not any(p.status == "captured" for p in f.payments):
        return _deny("payment_not_captured", "FPY-1")
    if f.open_investigation:
        return _deny("under_investigation", "NDI-3")
    failed = _goods(f, reason, limits)
    if failed:
        return failed
    why, clauses = [], []
    if f.total_paise > limits.auto_replacement_max_paise:
        why.append("above_limit")
        clauses.append("REP-2")
    if f.risk_flag and limits.risk_flag_needs_approval:
        why.append("risk_flag")
        clauses.append("RSK-1")
    if why:
        return Decision("approve", why, clauses)
    return Decision("allow", ["eligible"], ["REP-1"])
