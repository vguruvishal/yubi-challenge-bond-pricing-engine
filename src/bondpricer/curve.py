"""Zero curve (market data), curve pricing and z-spread."""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence, Tuple

from .bond import CompiledBond
from .errors import PricingError, SolverError


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously-compounded zero rates at tenors (years, ACT/365F).

    Discount factors are interpolated log-linearly (linear in z*t), which gives
    piecewise-constant forwards; outside the pillars the zero rate is held flat.
    """
    tenors: Tuple[float, ...]
    zeros: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.zeros) or not self.tenors:
            raise PricingError("curve needs equal, non-empty tenors and zeros")
        if any(t <= 0 for t in self.tenors) or any(
            b <= a for a, b in zip(self.tenors, self.tenors[1:])
        ):
            raise PricingError("curve tenors must be positive and strictly increasing")

    @classmethod
    def from_lists(cls, tenors: Sequence[float], zeros: Sequence[float]) -> "ZeroCurve":
        return cls(tuple(float(t) for t in tenors), tuple(float(z) for z in zeros))

    def discount(self, t: float) -> float:
        if t <= 0.0:
            return 1.0
        ts, zs = self.tenors, self.zeros
        if t <= ts[0]:
            return math.exp(-zs[0] * t)
        if t >= ts[-1]:
            return math.exp(-zs[-1] * t)
        i = bisect_right(ts, t) - 1
        l0, l1 = zs[i] * ts[i], zs[i + 1] * ts[i + 1]
        w = (t - ts[i]) / (ts[i + 1] - ts[i])
        return math.exp(-(l0 + w * (l1 - l0)))


def _flow_times(cb: CompiledBond) -> Tuple[float, ...]:
    return tuple((d - cb.settle).days / 365.0 for d in cb.pay_dates)


def price_from_curve(cb: CompiledBond, curve: ZeroCurve, spread: float = 0.0) -> float:
    """Dirty price: sum CF * DF(t) * exp(-spread * t), valued at settlement."""
    return sum(a * curve.discount(t) * math.exp(-spread * t)
               for a, t in zip(cb.amounts, _flow_times(cb)))


def z_spread(cb: CompiledBond, curve: ZeroCurve, dirty_target: float,
             lo: float = -0.5, hi: float = 5.0) -> float:
    """Constant continuously-compounded spread over the curve matching dirty_target."""
    if not (dirty_target > 0.0):
        raise SolverError("target price must be positive")
    if price_from_curve(cb, curve, lo) < dirty_target or price_from_curve(cb, curve, hi) > dirty_target:
        raise SolverError(f"{cb.bond_id}: z-spread outside [{lo}, {hi}]")
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if price_from_curve(cb, curve, mid) > dirty_target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)
