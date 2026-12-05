"""Day-count conventions.

Supported: ACT/360, ACT/365F, 30/360 (US, with February end-of-month rules),
30E/360, ACT/ACT ISDA (leap-year split), ACT/ACT ICMA (period relative).
"""
from __future__ import annotations

import calendar as _cal
from datetime import date
from enum import Enum
from typing import Optional

from .errors import PricingError


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @classmethod
    def parse(cls, text: "str | DayCount") -> "DayCount":
        if isinstance(text, cls):
            return text
        key = str(text).strip().upper().replace("_", " ")
        aliases = {
            "ACT/360": cls.ACT_360, "ACTUAL/360": cls.ACT_360,
            "ACT/365F": cls.ACT_365F, "ACT/365": cls.ACT_365F, "ACT/365 FIXED": cls.ACT_365F,
            "30/360": cls.THIRTY_360_US, "30/360 US": cls.THIRTY_360_US,
            "30U/360": cls.THIRTY_360_US, "BOND BASIS": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360, "30/360 EU": cls.THIRTY_E_360,
            "EUROBOND BASIS": cls.THIRTY_E_360,
            "ACT/ACT": cls.ACT_ACT_ISDA, "ACT/ACT ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT ICMA": cls.ACT_ACT_ICMA, "ACT/ACT ISMA": cls.ACT_ACT_ICMA,
        }
        if key not in aliases:
            raise PricingError(f"unknown day-count convention: {text!r}")
        return aliases[key]

    @property
    def is_thirty(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    return _cal.monthrange(year, month)[1]


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def _days_30_360_us(d1: date, d2: date) -> int:
    a, b = d1.day, d2.day
    if _is_last_feb(d1) and _is_last_feb(d2):
        b = 30
    if _is_last_feb(d1):
        a = 30
    if b == 31 and a >= 30:
        b = 30
    if a == 31:
        a = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (b - a)


def _days_30e_360(d1: date, d2: date) -> int:
    a, b = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (b - a)


def day_count_days(dc: DayCount, d1: date, d2: date) -> int:
    """Day count in the convention's own units (30/360 days or actual days)."""
    if d2 < d1:
        raise PricingError(f"end date {d2} precedes start date {d1}")
    if dc is DayCount.THIRTY_360_US:
        return _days_30_360_us(d1, d2)
    if dc is DayCount.THIRTY_E_360:
        return _days_30e_360(d1, d2)
    return (d2 - d1).days


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    freq: Optional[int] = None,
) -> float:
    """Year fraction between d1 and d2.

    ACT/ACT ICMA needs the notional regular coupon period (ref_start, ref_end)
    containing [d1, d2] and the coupon frequency.
    """
    days = day_count_days(dc, d1, d2)
    if dc is DayCount.ACT_360:
        return days / 360.0
    if dc is DayCount.ACT_365F:
        return days / 365.0
    if dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
        return days / 360.0
    if dc is DayCount.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return days / (366.0 if is_leap(d1.year) else 365.0)
        first = (date(d1.year + 1, 1, 1) - d1).days / (366.0 if is_leap(d1.year) else 365.0)
        last = (d2 - date(d2.year, 1, 1)).days / (366.0 if is_leap(d2.year) else 365.0)
        return first + (d2.year - d1.year - 1) + last
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise PricingError("ACT/ACT ICMA needs a reference period and frequency")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise PricingError("invalid ACT/ACT ICMA reference period")
        return days / (ref_days * freq)
    raise PricingError(f"unsupported day count {dc}")
