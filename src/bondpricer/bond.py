"""Term sheet and compilation to a settlement-specific cash-flow set.

Yield maths follows the street convention
    P_dirty = sum_i CF_i * (1 + y/f) ** -(w + i)
where w is the fraction of the (notional regular) coupon period remaining to the
next coupon and i counts later coupons. Accrual uses unadjusted accrual dates;
adjusted dates only decide *when* cash is paid (and thus which flows remain).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Optional, Tuple

from .business import BusinessDayConvention, Calendar
from .daycount import DayCount, day_count_days, year_fraction
from .errors import MaturedError, PricingError
from .schedule import VALID_FREQS, generate_schedule


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    issue: date
    maturity: date
    coupon: float                 # annual rate, e.g. 0.0725
    freq: int                     # coupons per year; 0 = zero coupon
    dc: DayCount
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    eom: bool = False
    face: float = 100.0
    yield_freq: Optional[int] = None   # compounding for zero-coupon yields (default 1)

    def __post_init__(self) -> None:
        if self.freq not in VALID_FREQS:
            raise PricingError(f"{self.bond_id}: unsupported frequency {self.freq}")
        if not (self.coupon >= 0.0):
            raise PricingError(f"{self.bond_id}: coupon must be >= 0")
        if self.face <= 0:
            raise PricingError(f"{self.bond_id}: face must be > 0")
        if self.maturity <= self.issue:
            raise PricingError(f"{self.bond_id}: maturity must be after issue")
        if self.freq == 0 and self.coupon != 0.0:
            raise PricingError(f"{self.bond_id}: freq=0 (zero coupon) requires coupon=0")
        if self.freq == 0 and self.dc is DayCount.ACT_ACT_ICMA:
            raise PricingError(f"{self.bond_id}: ACT/ACT ICMA needs a coupon frequency")
        if self.yield_freq is not None and self.yield_freq not in VALID_FREQS[1:]:
            raise PricingError(f"{self.bond_id}: invalid yield_freq {self.yield_freq}")

    @property
    def compounding(self) -> int:
        if self.freq > 0:
            return self.freq
        return self.yield_freq or 1

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TermSheet":
        try:
            return cls(
                bond_id=str(d["id"]),
                issue=date.fromisoformat(d["issue"]),
                maturity=date.fromisoformat(d["maturity"]),
                coupon=float(d["coupon"]),
                freq=int(d["freq"]),
                dc=DayCount.parse(d["dc"]),
                bdc=BusinessDayConvention.parse(d.get("bdc", "FOLLOWING")),
                eom=bool(d.get("eom", False)),
                face=float(d.get("face", 100.0)),
                yield_freq=d.get("yield_freq"),
            )
        except KeyError as exc:
            raise PricingError(f"term sheet missing field {exc}") from None
        except (TypeError, ValueError) as exc:
            if isinstance(exc, PricingError):
                raise
            raise PricingError(f"bad term sheet value: {exc}") from None


@dataclass(frozen=True)
class CompiledBond:
    bond_id: str
    settle: date
    face: float
    comp_freq: int
    amounts: Tuple[float, ...]       # cash flows remaining after settlement
    times: Tuple[float, ...]         # in compounding periods from settlement
    pay_dates: Tuple[date, ...]
    accrued: float
    next_coupon: date                # accrual end of the first remaining period


def compile_bond(ts: TermSheet, settle: date, cal: Calendar) -> CompiledBond:
    if settle < ts.issue:
        raise PricingError(f"{ts.bond_id}: settlement {settle} is before issue {ts.issue}")
    periods = generate_schedule(ts.issue, ts.maturity, ts.freq, ts.bdc, cal, ts.eom)
    if settle >= periods[-1].pay:
        raise MaturedError(f"{ts.bond_id}: matured (final payment {periods[-1].pay} <= {settle})")

    if ts.freq == 0:
        yf = year_fraction(ts.dc, settle, ts.maturity)
        return CompiledBond(
            ts.bond_id, settle, ts.face, ts.compounding,
            (ts.face,), (yf * ts.compounding,), (periods[0].pay,), 0.0, ts.maturity,
        )

    j = next(i for i, p in enumerate(periods) if p.pay > settle)
    first = periods[j]
    s = min(max(settle, first.start), first.end)   # clamp (pay-lag / PRECEDING edge cases)

    def yf(p, a, b):
        return year_fraction(ts.dc, a, b, p.ref_start, p.ref_end, ts.freq)

    accrued = ts.face * ts.coupon * yf(first, first.start, s)
    ref_days = day_count_days(ts.dc, first.ref_start, first.ref_end)
    w = day_count_days(ts.dc, s, first.end) / ref_days

    amounts, times, pays = [], [], []
    for k, p in enumerate(periods[j:]):
        amounts.append(ts.face * ts.coupon * yf(p, p.start, p.end))
        times.append(w + k)
        pays.append(p.pay)
    amounts[-1] += ts.face
    return CompiledBond(
        ts.bond_id, settle, ts.face, ts.freq,
        tuple(amounts), tuple(times), tuple(pays), accrued, first.end,
    )
