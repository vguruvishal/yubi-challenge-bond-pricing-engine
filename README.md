# High-Precision Bond Pricing Engine

Deterministic bond pricing from term sheets and market data: day-count conventions,
business-day calendars, cash-flow schedules (EOM, short stubs, zero-coupon), price <-> yield,
duration / convexity / DV01, zero-curve pricing and z-spread, price elasticity of demand, and a
vectorised batch engine for repricing whole portfolios on every market tick.

Pure Python 3.12 + NumPy. No SciPy, no randomness in the pricing path, no global state.

## Run

```bash
make run          # docker build + run on data/sample_market.json (prints table + 20k-bond benchmark)
make run-save     # same, and keep outputs/*.json on the host
make run-local    # no Docker:  pip install -r requirements.txt  first
make test         # 79 tests (unit, edge-case, invariant)
make docker-test  # the same tests inside the container
```

Options: `python -m bondpricer --input FILE --out DIR [--bench-n N | --no-bench]` (or `BENCH_N=200000`).
Outputs: console table, `outputs/results.json` (results + SHA-256), `outputs/benchmark.json`.

## Architectural execution flow

```
 data/sample_market.json                       (valuation date, holidays, zero curve, bonds, RFQ fills)
        |
        v
 TermSheet.from_dict ── validation (freq, coupon, dates, day-count)            bond.py
        |
        v
 generate_schedule ── backward from maturity, EOM, short first stub,          schedule.py
        |             business-day-adjusted pay dates (business.py)
        v
 compile_bond(settle) ── remaining cash flows, accrued, street time offsets   bond.py   [once per bond/settle]
        |                 year fractions from daycount.py
        +───────────────┬──────────────────────────────┐
        v               v                              v
 pricing.py        curve.py                      batch.py (CSR arrays)
 price<->yield     ZeroCurve (log-linear DF)     dirty / clean / mod. duration /
 duration, convex. price_from_curve, z_spread    implied_yield for N bonds at once
 DV01 (scalar)
        |
        v
 demand.py:  fit_elasticity (log-log OLS, t-based 95% CI), revenue_change
        |
        v
 __main__.py:  table + results.json (SHA-256 of rounded results) + benchmark.json
```

Pricing formula (street convention): `P_dirty = sum_i CF_i * (1 + y/f) ** -(w + i)`, where `w` is the
fraction of the notional regular coupon period left to the next coupon, `clean = dirty - accrued`.
Accrual uses *unadjusted* accrual dates; adjusted dates only decide when cash is paid.

## Layout

```
src/bondpricer/  daycount.py business.py schedule.py bond.py pricing.py curve.py demand.py batch.py bench.py __main__.py
tests/           test_daycount.py test_calendar_schedule.py test_pricing.py test_curve_demand.py test_batch_and_e2e.py
data/            sample_market.json
outputs/         results.json benchmark.json benchmark_10x.json
```

## Conventions and stated assumptions

- Day counts: ACT/360, ACT/365F, 30/360 US (Feb end-of-month rules), 30E/360, ACT/ACT ISDA, ACT/ACT ICMA.
- Business-day rules: UNADJUSTED, FOLLOWING, MODIFIED_FOLLOWING, PRECEDING, MODIFIED_PRECEDING; one calendar
  (weekends + explicit holiday list) per run.
- Schedules are generated backward from maturity; a first coupon period shorter than regular is a **short first
  stub** (ACT/ACT ICMA uses the notional regular period). Long stubs and ex-coupon periods are not modelled.
- Yield compounding equals coupon frequency; zero-coupon yields compound annually unless `yield_freq` is set.
- Settlement before issue is rejected; settlement on/after the final payment date raises `MaturedError`.
  Settlement between an accrual end and a delayed pay date accrues the whole coupon with `w = 0`.
- Curve pricing discounts at ACT/365F times from settlement; z-spread is a continuously-compounded parallel shift.
- Elasticity model is constant-elasticity `ln q = a + e ln p`; a market is called elastic/inelastic only if the 95%
  interval excludes -1, otherwise `indeterminate`. The bundled demand data is synthetic.
- Arithmetic is float64; correctness against a 60-digit `Decimal` evaluation is part of the test suite.
