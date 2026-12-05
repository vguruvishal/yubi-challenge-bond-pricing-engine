"""Seeded synthetic portfolio + throughput benchmark."""
from __future__ import annotations

import math
import os
import platform
import random
import time
from datetime import date, timedelta
from typing import List

import numpy as np

from .batch import BondBatch
from .bond import CompiledBond, TermSheet, compile_bond
from .business import BusinessDayConvention, Calendar
from .daycount import DayCount
from .pricing import dirty_price, yield_from_dirty
from .schedule import add_months

_FREQS = (1, 2, 2, 2, 4, 12)
_BDCS = (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING,
         BusinessDayConvention.PRECEDING)


def synthetic_term_sheets(n: int, settle: date, seed: int = 7) -> List[TermSheet]:
    rng = random.Random(seed)
    dcs = list(DayCount)
    out: List[TermSheet] = []
    for i in range(n):
        remaining = rng.randint(120, 365 * 28)
        maturity = settle + timedelta(days=remaining)
        orig_years = math.ceil(remaining / 365) + rng.randint(0, 5)
        issue = add_months(maturity, -12 * orig_years)
        out.append(TermSheet(
            bond_id=f"SYN-{i:06d}", issue=issue, maturity=maturity,
            coupon=round(rng.uniform(0.02, 0.12), 4), freq=rng.choice(_FREQS),
            dc=rng.choice(dcs), bdc=rng.choice(_BDCS), eom=rng.random() < 0.3,
        ))
    return out


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def run_benchmark(n: int = 20000, ticks: int = 30, seed: int = 7,
                  settle: date = date(2026, 12, 7)) -> dict:
    cal = Calendar([date(2026, 12, 25), date(2027, 1, 26)])
    sheets = synthetic_term_sheets(n, settle, seed)

    t0 = time.perf_counter()
    compiled: List[CompiledBond] = [compile_bond(ts, settle, cal) for ts in sheets]
    t_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    batch = BondBatch(compiled)
    t_pack = time.perf_counter() - t0

    rng = np.random.default_rng(seed)
    y0 = rng.uniform(0.02, 0.14, size=n)
    batch.dirty(y0)                                   # warm-up
    lat = np.empty(ticks)
    for k in range(ticks):                            # market ticks: parallel shocks
        y = y0 + rng.normal(0.0, 0.0010)
        s = time.perf_counter()
        batch.dirty(y)
        lat[k] = time.perf_counter() - s

    s = time.perf_counter()
    scalar = np.fromiter((dirty_price(cb, float(v)) for cb, v in zip(compiled, y0)), float, n)
    t_scalar = time.perf_counter() - s
    vec = batch.dirty(y0)
    max_batch_vs_scalar = float(np.max(np.abs(vec - scalar)))

    s = time.perf_counter()
    solved, ok = batch.implied_yield(vec)
    t_iy = time.perf_counter() - s
    rt_err = float(np.nanmax(np.abs(solved - y0)))

    sub = min(n, 2000)
    s = time.perf_counter()
    for cb, p in zip(compiled[:sub], vec[:sub]):
        yield_from_dirty(cb, float(p))
    t_iy_scalar = (time.perf_counter() - s) * n / sub   # extrapolated to n

    return {
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
        },
        "bonds": n, "cash_flows": batch.n_flows, "ticks": ticks, "seed": seed,
        "compile_s": round(t_compile, 4),
        "compile_us_per_bond": round(t_compile / n * 1e6, 1),
        "pack_s": round(t_pack, 4),
        "reprice_p50_ms": round(_pct(lat, 50) * 1e3, 3),
        "reprice_p95_ms": round(_pct(lat, 95) * 1e3, 3),
        "reprice_p99_ms": round(_pct(lat, 99) * 1e3, 3),
        "reprice_prices_per_s": round(n / float(np.median(lat))),
        "scalar_loop_s": round(t_scalar, 4),
        "speedup_vs_scalar": round(t_scalar / float(np.median(lat)), 1),
        "max_abs_batch_vs_scalar": max_batch_vs_scalar,
        "implied_yield_batch_s": round(t_iy, 4),
        "implied_yield_scalar_s_extrapolated": round(t_iy_scalar, 3),
        "implied_yield_converged": int(ok.sum()),
        "implied_yield_max_roundtrip_err": rt_err,
    }
