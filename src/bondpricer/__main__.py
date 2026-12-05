"""CLI:  python -m bondpricer [--input FILE] [--out DIR] [--bench-n N | --no-bench]"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

from .bench import run_benchmark
from .bond import TermSheet, compile_bond
from .business import Calendar
from .curve import ZeroCurve, price_from_curve, z_spread
from .demand import fit_elasticity, revenue_change
from .errors import PricingError
from .pricing import analytics, yield_from_clean


def _r(x: float, nd: int = 9) -> float:
    return round(float(x), nd)


def price_market(market: dict) -> dict:
    settle = date.fromisoformat(market["valuation_date"])
    cal = Calendar(date.fromisoformat(h) for h in market.get("holidays", []))
    curve = ZeroCurve.from_lists(market["curve"]["tenors"], market["curve"]["zeros"])
    rows = []
    for raw in market["bonds"]:
        bid = raw.get("id", "?")
        try:
            ts = TermSheet.from_dict(raw)
            cb = compile_bond(ts, settle, cal)
            if "clean_price" not in raw:
                raise PricingError(f"{bid}: missing clean_price")
            y = yield_from_clean(cb, float(raw["clean_price"]))
            a = analytics(cb, y)
            dirty = a.dirty
            zs = z_spread(cb, curve, dirty)
            rows.append({
                "id": bid, "status": "ok",
                "clean_price": _r(a.clean), "accrued": _r(a.accrued), "dirty_price": _r(dirty),
                "yield_pct": _r(y * 100, 7), "macaulay": _r(a.macaulay, 7),
                "modified_duration": _r(a.modified, 7), "convexity": _r(a.convexity, 7),
                "dv01": _r(a.dv01, 9), "z_spread_bps": _r(zs * 1e4, 5),
                "curve_clean_price": _r(price_from_curve(cb, curve) - cb.accrued),
                "next_coupon": cb.next_coupon.isoformat(), "flows_remaining": len(cb.amounts),
            })
        except (PricingError, TypeError, ValueError) as exc:
            rows.append({"id": bid, "status": "error", "error": str(exc)})
    result = {"valuation_date": settle.isoformat(), "bonds": rows}
    obs = market.get("demand_observations")
    if obs:
        fit = fit_elasticity([o["price"] for o in obs], [o["quantity"] for o in obs])
        result["demand"] = {
            "elasticity": _r(fit.elasticity, 6), "ci95": [_r(fit.ci_low, 6), _r(fit.ci_high, 6)],
            "r_squared": _r(fit.r_squared, 6), "n": fit.n, "classification": fit.classification,
            "revenue_change_for_minus_1pct_price": _r(revenue_change(fit.elasticity, -0.01), 8),
            "revenue_change_for_minus_1pct_price_ci95": [
                _r(revenue_change(fit.ci_low, -0.01), 8), _r(revenue_change(fit.ci_high, -0.01), 8)],
        }
    return result


def results_hash(result: dict) -> str:
    blob = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _print_table(result: dict) -> None:
    hdr = f"{'bond':26}{'clean':>9}{'accrued':>9}{'yield%':>9}{'modDur':>8}{'DV01':>8}{'z(bp)':>9}"
    print(f"Valuation date {result['valuation_date']}\n{hdr}\n{'-' * len(hdr)}")
    for r in result["bonds"]:
        if r["status"] != "ok":
            print(f"{r['id']:26}  ERROR: {r['error']}")
            continue
        print(f"{r['id']:26}{r['clean_price']:9.4f}{r['accrued']:9.4f}{r['yield_pct']:9.4f}"
              f"{r['modified_duration']:8.3f}{r['dv01']:8.4f}{r['z_spread_bps']:9.2f}")
    d = result.get("demand")
    if d:
        print(f"\nDemand elasticity {d['elasticity']:.3f}  95% CI {d['ci95']}  "
              f"-> {d['classification']} (R2={d['r_squared']:.3f}, n={d['n']})")
        lo, hi = sorted(d["revenue_change_for_minus_1pct_price_ci95"])
        print(f"A 1% price cut changes revenue by {d['revenue_change_for_minus_1pct_price'] * 100:+.3f}% "
              f"(95% range {lo * 100:+.3f}% .. {hi * 100:+.3f}%)")


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(prog="bondpricer")
    ap.add_argument("--input", default=str(root / "data" / "sample_market.json"))
    ap.add_argument("--out", default=str(root / "outputs"))
    ap.add_argument("--bench-n", type=int, default=int(os.environ.get("BENCH_N", "20000")))
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args(argv)

    with open(args.input) as fh:
        market = json.load(fh)
    result = price_market(market)
    digest = results_hash(result)
    _print_table(result)
    print(f"\nresults sha256: {digest}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"results": result, "sha256": digest}, indent=1, sort_keys=True) + "\n")
    if not args.no_bench:
        print(f"\nBenchmark on {args.bench_n} synthetic bonds ...")
        bench = run_benchmark(args.bench_n)
        (out / "benchmark.json").write_text(json.dumps(bench, indent=1) + "\n")
        for k in ("cash_flows", "compile_us_per_bond", "reprice_p50_ms", "reprice_p99_ms",
                  "reprice_prices_per_s", "speedup_vs_scalar", "implied_yield_batch_s",
                  "implied_yield_max_roundtrip_err"):
            print(f"  {k}: {bench[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
