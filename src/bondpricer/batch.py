"""Vectorised portfolio engine (CSR layout).

All remaining cash flows of all bonds live in flat arrays with an offsets vector, so
bonds with 2 flows and bonds with 360 flows cost what they use. Per-bond sums use
np.add.reduceat, which accumulates in array order => fixed summation order and
reproducible results on a given NumPy build.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .bond import CompiledBond
from .errors import PricingError
from .pricing import Y_CEIL, Y_FLOOR


class BondBatch:
    def __init__(self, bonds: Sequence[CompiledBond]):
        if not bonds:
            raise PricingError("empty batch")
        self.ids = tuple(b.bond_id for b in bonds)
        lengths = np.fromiter((len(b.amounts) for b in bonds), dtype=np.int64, count=len(bonds))
        self.n = len(bonds)
        self.offsets = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
        self.amounts = np.concatenate([np.asarray(b.amounts, dtype=np.float64) for b in bonds])
        self.times = np.concatenate([np.asarray(b.times, dtype=np.float64) for b in bonds])
        self.freq = np.fromiter((b.comp_freq for b in bonds), dtype=np.float64, count=self.n)
        self.accrued = np.fromiter((b.accrued for b in bonds), dtype=np.float64, count=self.n)
        self._owner = np.repeat(np.arange(self.n), lengths)
        self._inv_f_flow = 1.0 / self.freq[self._owner]
        self.n_flows = int(self.amounts.size)
        for arr in (self.offsets, self.amounts, self.times, self.freq, self.accrued,
                    self._owner, self._inv_f_flow):
            arr.setflags(write=False)           # immutable => safe to share across threads

    def _terms(self, y: np.ndarray):
        x = 1.0 + y[self._owner] * self._inv_f_flow
        return x, self.amounts * x ** (-self.times)

    def dirty(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (self.n,):
            raise PricingError(f"yield vector must have shape ({self.n},)")
        if np.any(1.0 + y / self.freq <= 0.0):
            raise PricingError("yield out of domain")
        _, pv = self._terms(y)
        return np.add.reduceat(pv, self.offsets)

    def clean(self, y: np.ndarray) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def modified_duration(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        x, pv = self._terms(y)
        p = np.add.reduceat(pv, self.offsets)
        m1 = np.add.reduceat(pv * self.times, self.offsets)
        xb = 1.0 + y / self.freq
        return m1 / (self.freq * p) / xb

    def _price_slope(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x, pv = self._terms(y)
        p = np.add.reduceat(pv, self.offsets)
        s = np.add.reduceat(pv * self.times, self.offsets)
        return p, -s / (self.freq * (1.0 + y / self.freq))

    def implied_yield(self, dirty_target: np.ndarray, tol: float = 1e-12,
                      max_iter: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised safeguarded Newton. Returns (yields, ok); unsolvable -> NaN, False."""
        target = np.asarray(dirty_target, dtype=np.float64)
        if target.shape != (self.n,):
            raise PricingError(f"target vector must have shape ({self.n},)")
        lo = np.full(self.n, Y_FLOOR)
        hi = np.full(self.n, 1.0)
        valid = np.isfinite(target) & (target > 0.0)
        safe_t = np.where(valid, target, 1.0)
        valid &= self.dirty(lo) >= safe_t                 # price attainable at the floor
        for _ in range(12):                                 # widen hi until bracketed
            need = valid & (self.dirty(hi) > safe_t) & (hi < Y_CEIL)
            if not need.any():
                break
            hi = np.where(need, hi * 2.0, hi)
        valid &= self.dirty(hi) <= safe_t
        y = np.minimum(np.full(self.n, 0.05), hi)
        done = ~valid
        for _ in range(max_iter):
            p, dp = self._price_slope(y)
            err = p - safe_t
            done = done | (np.abs(err) <= tol)
            if done.all():
                break
            above = err > 0.0
            lo = np.where(~done & above, y, lo)
            hi = np.where(~done & ~above, y, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                y_new = y - err / dp
            bad = ~np.isfinite(y_new) | (y_new <= lo) | (y_new >= hi)
            y_new = np.where(bad, 0.5 * (lo + hi), y_new)
            y = np.where(done, y, y_new)
        ok = valid & (np.abs(self._price_slope(y)[0] - safe_t) <= max(tol, 1e-9))
        return np.where(ok, y, np.nan), ok
