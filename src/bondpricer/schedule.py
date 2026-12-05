"""Coupon schedule generation (backward from maturity, EOM and short-stub aware)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List

from .business import BusinessDayConvention, Calendar
from .daycount import days_in_month
from .errors import PricingError

VALID_FREQS = (0, 1, 2, 3, 4, 6, 12)


def add_months(anchor: date, months: int, eom: bool = False) -> date:
    """anchor + months, always measured from the anchor so there is no drift.

    Day is clamped to month length; with eom=True an anchor that is the last day
    of its month stays on month-end.
    """
    idx = anchor.year * 12 + (anchor.month - 1) + months
    year, month = divmod(idx, 12)
    month += 1
    dim = days_in_month(year, month)
    anchor_is_eom = anchor.day == days_in_month(anchor.year, anchor.month)
    day = dim if (eom and anchor_is_eom) else min(anchor.day, dim)
    return date(year, month, day)


@dataclass(frozen=True)
class Period:
    start: date        # unadjusted accrual start
    end: date          # unadjusted accrual end
    pay: date          # business-day-adjusted payment date
    ref_start: date    # notional regular period (matters for stubs / ICMA)
    ref_end: date


def generate_schedule(
    issue: date,
    maturity: date,
    freq: int,
    bdc: BusinessDayConvention,
    cal: Calendar,
    eom: bool = False,
) -> List[Period]:
    if freq not in VALID_FREQS:
        raise PricingError(f"unsupported coupon frequency {freq}")
    if maturity <= issue:
        raise PricingError("maturity must be after issue")

    if freq == 0:  # zero coupon: one accrual period
        return [Period(issue, maturity, cal.adjust(maturity, bdc), issue, maturity)]

    step = 12 // freq
    dates = [maturity]
    k = 1
    while dates[-1] > issue:
        dates.append(add_months(maturity, -k * step, eom))
        k += 1
    # dates is descending; dates[-1] <= issue
    dates.reverse()
    periods: List[Period] = []
    for i in range(1, len(dates)):
        end = dates[i]
        start = dates[i - 1]
        ref_start = start
        if i == 1 and start < issue:      # short first stub: starts at issue
            start = issue
        periods.append(Period(start, end, cal.adjust(end, bdc), ref_start, end))
    return periods
