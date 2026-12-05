"""Price elasticity of demand.

Model: constant elasticity,  ln q = a + e * ln p + noise  (OLS).  The slope e is the
point elasticity d ln q / d ln p.  A 95 % t-interval is reported and a market is
labelled elastic / inelastic only when the interval excludes -1 (the revenue
break-even), otherwise "indeterminate".  No SciPy: the Student-t quantile is
computed from the regularised incomplete beta function.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .errors import PricingError


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                + a * math.log(x) + b * math.log1p(-x))
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, dof: float) -> float:
    tail = 0.5 * _betai(dof / 2.0, 0.5, dof / (dof + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_ppf(prob: float, dof: float) -> float:
    """Inverse Student-t CDF by bisection (deterministic)."""
    if not (0.5 < prob < 1.0):
        raise PricingError("t_ppf expects 0.5 < prob < 1")
    lo, hi = 0.0, 1.0
    while t_cdf(hi, dof) < prob:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, dof) < prob:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class ElasticityFit:
    elasticity: float
    intercept: float
    std_err: float
    ci_low: float
    ci_high: float
    r_squared: float
    n: int
    classification: str   # elastic | inelastic | indeterminate | anomalous (e >= 0)


def fit_elasticity(prices: Sequence[float], quantities: Sequence[float],
                   level: float = 0.95) -> ElasticityFit:
    if len(prices) != len(quantities):
        raise PricingError("prices and quantities must have equal length")
    n = len(prices)
    if n < 3:
        raise PricingError("need at least 3 observations")
    if any(not (p > 0) or not math.isfinite(p) for p in prices) or any(
        not (q > 0) or not math.isfinite(q) for q in quantities
    ):
        raise PricingError("prices and quantities must be positive and finite")
    x = [math.log(p) for p in prices]
    y = [math.log(q) for q in quantities]
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    if sxx <= 1e-18:
        raise PricingError("no price variation: elasticity is not identifiable")
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y))
    syy = math.fsum((b - my) ** 2 for b in y)
    e = sxy / sxx
    a0 = my - e * mx
    sse = max(0.0, math.fsum((b - a0 - e * a) ** 2 for a, b in zip(x, y)))
    dof = n - 2
    se = math.sqrt(sse / dof / sxx)
    tcrit = t_ppf(0.5 + level / 2.0, dof)
    lo, hi = e - tcrit * se, e + tcrit * se
    r2 = 1.0 if syy <= 1e-18 else max(0.0, 1.0 - sse / syy)
    if e >= 0:
        label = "anomalous"
    elif hi < -1.0:
        label = "elastic"
    elif lo > -1.0:
        label = "inelastic"
    else:
        label = "indeterminate"
    return ElasticityFit(e, a0, se, lo, hi, r2, n, label)


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Midpoint (arc) elasticity between two price/quantity observations."""
    if min(p1, q1, p2, q2) <= 0 or p1 == p2:
        raise PricingError("need positive points with different prices")
    return ((q2 - q1) / ((q1 + q2) / 2.0)) / ((p2 - p1) / ((p1 + p2) / 2.0))


def revenue_change(elasticity: float, price_change: float) -> float:
    """Fractional revenue change for a fractional price change, constant elasticity.

    R = p*q  =>  R'/R = (1 + dp)^(1 + e) - 1.  Revenue rises with price iff e > -1.
    """
    if price_change <= -1.0:
        raise PricingError("price change must be > -100 %")
    return (1.0 + price_change) ** (1.0 + elasticity) - 1.0
