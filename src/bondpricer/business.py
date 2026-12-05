"""Business-day calendar and date-adjustment conventions."""
from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from typing import Iterable

from .errors import PricingError


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, text: "str | BusinessDayConvention") -> "BusinessDayConvention":
        if isinstance(text, cls):
            return text
        key = str(text).strip().upper().replace(" ", "_")
        try:
            return cls(key)
        except ValueError:
            raise PricingError(f"unknown business-day convention: {text!r}") from None


class Calendar:
    """Weekends (default Sat/Sun) plus an explicit holiday set. Immutable."""

    __slots__ = ("_holidays", "_weekend")

    def __init__(self, holidays: Iterable[date] = (), weekend: Iterable[int] = (5, 6)):
        self._holidays = frozenset(holidays)
        self._weekend = frozenset(weekend)
        if len(self._weekend) >= 7:
            raise PricingError("calendar has no business days")

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self._weekend and d not in self._holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(400):  # guards against a degenerate holiday set
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise PricingError("no business day found within 400 days")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            r = self._roll(d, 1)
            return r if r.month == d.month else self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING:
            r = self._roll(d, -1)
            return r if r.month == d.month else self._roll(d, 1)
        raise PricingError(f"unsupported convention {bdc}")
