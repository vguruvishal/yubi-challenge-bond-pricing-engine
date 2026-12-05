"""Price <-> yield, risk measures. Scalar, exact (float64) reference path."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from .bond import CompiledBond
from .errors import PricingError, SolverError

Y_FLOOR = -0.5     # lowest yield considered (avoids (1+y/f)<=0 and overflow)
Y_CEIL = 1000.0    # 100,000 % -- upper limit when bracketing distressed prices


def _price_and_slope(cb: CompiledBond, y: float) -> Tuple[float, float]:
    f = cb.comp_freq
    x = 1.0 + y / f
    if x <= 0.0:
        raise PricingError(f"yield {y} out of domain")
    p = 0.0
    s = 0.0
    for a, t in zip(cb.amounts, cb.times):
        pv = a * x ** (-t)
        p += pv
        s += pv * t
    return p, -s / (f * x)


def dirty_price(cb: CompiledBond, y: float) -> float:
    x = 1.0 + y / cb.comp_freq
    if x <= 0.0:
        raise PricingError(f"yield {y} out of domain")
    p = 0.0
    for a, t in zip(cb.amounts, cb.times):
        p += a * x ** (-t)
    return p


def clean_price(cb: CompiledBond, y: float) -> float:
    return dirty_price(cb, y) - cb.accrued


def yield_from_dirty(cb: CompiledBond, target: float, tol: float = 1e-12, max_iter: int = 200) -> float:
    """Unique root of dirty_price(y) = target (price is strictly decreasing in y).

    Safeguarded Newton: keeps a bracket [lo, hi] and bisects whenever a Newton step
    leaves it, so it cannot diverge.
    """
    if not (target > 0.0) or not math.isfinite(target):
        raise SolverError(f"{cb.bond_id}: price must be positive and finite, got {target}")
    lo, hi = Y_FLOOR, 1.0
    p_lo = dirty_price(cb, lo)
    if p_lo < target:
        raise SolverError(f"{cb.bond_id}: price {target} unattainable (> {p_lo:.6f} at y={Y_FLOOR})")
    while dirty_price(cb, hi) > target:
        hi *= 2.0
        if hi > Y_CEIL:
            raise SolverError(f"{cb.bond_id}: price {target} unattainable (yield > {Y_CEIL})")
    y = min(max(0.05, lo), hi)
    for _ in range(max_iter):
        p, dp = _price_and_slope(cb, y)
        err = p - target
        if abs(err) <= tol:
            return y
        if err > 0.0:
            lo = y
        else:
            hi = y
        y_new = y - err / dp if dp != 0.0 else float("nan")
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if hi - lo < 1e-16:
            return y_new
        y = y_new
    raise SolverError(f"{cb.bond_id}: no convergence in {max_iter} iterations")


def yield_from_clean(cb: CompiledBond, clean: float, **kw) -> float:
    return yield_from_dirty(cb, clean + cb.accrued, **kw)


@dataclass(frozen=True)
class Analytics:
    yield_: float
    clean: float
    dirty: float
    accrued: float
    macaulay: float      # years
    modified: float      # years
    convexity: float     # years^2
    dv01: float          # price change per +1bp, per 100 face


def analytics(cb: CompiledBond, y: float) -> Analytics:
    f = cb.comp_freq
    x = 1.0 + y / f
    if x <= 0.0:
        raise PricingError(f"yield {y} out of domain")
    p = m1 = m2 = 0.0
    for a, t in zip(cb.amounts, cb.times):
        pv = a * x ** (-t)
        p += pv
        m1 += pv * t
        m2 += pv * t * (t + 1.0)
    macaulay = m1 / (f * p)
    modified = macaulay / x
    convexity = m2 / (f * f * x * x * p)
    return Analytics(y, p - cb.accrued, p, cb.accrued, macaulay, modified, convexity,
                     modified * p * 1e-4)
