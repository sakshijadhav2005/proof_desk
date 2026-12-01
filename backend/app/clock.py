"""The store's clock. Demo data is frozen in time, so business rules use that time too.
Sessions, rate limits and traces use real time."""

from datetime import datetime

from app.db.seed import NOW


def store_now() -> datetime:
    return NOW
