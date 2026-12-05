# Problem 1 – High-Precision Bond Pricing Engine

- **Candidate Name:** VANGANURU GURU VISHAL
- **Institution:** VELLORE INSTITUTE OF TECHNOLOGY - AP
- **Roll Number:** 23BCE9047
- **GitHub Repository Link:** https://github.com/vguruvishal/yubi-challenge-bond-pricing-engine
- **Target Commit Hash:** `<fill in after your final commit>`

> Check the headings below against the official submission template and rename or reorder if it differs.

## 1. Problem Definition

Price fixed-income instruments deterministically and at high throughput from term sheets and market data. The
engine has to respect day-count, business-day and schedule conventions, turn a quoted price into a yield and back,
quantify price risk (duration, convexity, DV01, z-spread) and quantify how demand responds to price (elasticity).

## 2. Solution Approach with use case

Desk flow:

1. Load term sheets, a holiday calendar, a zero curve and clean-price quotes (`data/sample_market.json`).
2. Build each bond's schedule and compile it once for the settlement date (remaining flows, accrued, time offsets).
3. From a clean price, return yield, accrued, dirty price, Macaulay/modified duration, convexity, DV01 and z-spread.
4. On every market tick, reprice the whole portfolio in one array pass; implied yields for all bonds in one pass.
5. Feed RFQ fills (price, quantity) to the elasticity estimator to see whether a price cut raises or lowers revenue,
   with a confidence interval so the answer is not over-claimed.

Bad rows (matured bond, unsupported frequency, missing or non-positive price) are reported per bond and never abort
the run.

## 3. User Interface

CLI only: a console table, `outputs/results.json` (results plus SHA-256) and `outputs/benchmark.json`. No GUI.

## 4. System Architecture & Technical Approach

Street formula: `P_dirty = Σ CF_i · (1 + y/f)^-(w + i)`, `clean = dirty − accrued`, where `w` is the fraction of
the notional regular coupon period left to the next coupon. Accrual uses unadjusted accrual dates; adjusted dates only
decide when cash is paid.

- **Conventions:** ACT/360, ACT/365F, 30/360 US (Feb end-of-month rules), 30E/360, ACT/ACT ISDA (leap-year split),
  ACT/ACT ICMA (period-relative, stub-aware); UNADJUSTED / FOLLOWING / MODIFIED_FOLLOWING / PRECEDING /
  MODIFIED_PRECEDING.
- **Schedules:** generated backward from maturity, each date measured from the maturity anchor (no month-end drift),
  EOM snapping, short first stub keeping its regular reference period, zero-coupon as a single period.
- **Yield solver:** price is strictly decreasing and convex in yield, so the root is unique. Safeguarded Newton keeps a
  bracket and bisects whenever a step leaves it, so it cannot diverge. Domain is y ≥ −50 %. A test bounds the number
  of Newton evaluations so a wrong derivative cannot hide behind the bisection fallback.
- **Batch engine:** CSR layout (flat flows and times plus offsets) with `np.add.reduceat`, giving a fixed summation
  order. Arrays are read-only. Implied yield is a vectorised safeguarded Newton; unsolvable prices come back as
  NaN with `ok = False` rather than raising.
- **Curve:** log-linear discount-factor interpolation (linear in z·t), flat-zero extrapolation; z-spread by bisection.
- **Elasticity:** constant-elasticity model `ln q = a + e ln p` by OLS with a t-based 95 % CI (Student-t quantile from
  the incomplete beta function, no SciPy). Elastic/inelastic is declared only if the CI excludes −1; otherwise
  `indeterminate`. `revenue_change` gives `(1+Δp)^(1+e) − 1`.

## 5. Invariants, Concurrency & Edge Conditions

79 tests (`make test`, about 1.5 s).

**Invariants:**
- price = par at y = coupon on a coupon date (annual to monthly);
- price strictly decreasing and convex in yield (60 random bonds, 60-point grid);
- yield↔price round-trip within 1e-9 for 300 random bonds spanning all six day counts and three BDCs;
- modified duration, convexity and DV01 match central finite differences; Macaulay = modified × (1 + y/f);
- 50-digit `Decimal` evaluation of the same cash flows agrees to < 1e-9 on 200 bonds;
- batch equals scalar to 1e-13 relative; batch yields equal scalar yields;
- ACT/360, ACT/365F and ACT/ACT ISDA year fractions are additive over random date triples;
- schedules are contiguous, start at issue, end at maturity, and only the first period may be a stub;
- ACT/ACT ICMA regular period = exactly 1/f for f ∈ {1,2,3,4,6,12};
- constant-elasticity data recovers e exactly; the 95 % CI covers the truth in 92–98 % of 400 seeded trials;
- same inputs give byte-identical `results.json`, and the results hash is identical under three `PYTHONHASHSEED`
  values.

**Edge conditions:** settlement on maturity, after maturity, before issue, on a coupon date, one day before maturity,
inside a payment lag (accrual ended, cash not yet paid); zero-coupon (incl. `yield_freq`); Feb-29 and Feb-28 EOM
rolls; holiday roll across a coupon date; short first stub; negative yields; deep discount; NaN, zero, negative and
unattainable prices; yields outside the domain; elasticity with no price variation, too few points or non-positive
data; curve with unsorted or duplicate tenors; skewed cash-flow counts (1 to 336 flows per bond, mean 55) in one batch.

**Concurrency:** the engine is pure and immutable (frozen dataclasses, read-only arrays), so it needs no locks. A test
runs 32 concurrent batch reprices on 8 threads and requires identical bytes.

## 6. Empirical Benchmarks

Environment: Linux sandbox, 1 vCPU, Python 3.12.3, NumPy 2.5.4, single-threaded. **Not measured in Docker**
(Docker was unavailable where this was built). Synthetic, seeded portfolio (seed 7), mixed conventions, maturities up
to 28 years, 30 simulated market ticks. Shared-VM timings are noisy; `outputs/benchmark.json` holds the last run.

| 20,000 bonds, 1.10 M cash flows | result |
|---|---|
| Reprice all, p50 / p95 / p99 | 8.2 / 9.2 / 9.8 ms (≈ 2.4 M prices/s); an earlier run on the same box gave p50 15.4 ms |
| Speed-up vs a plain scalar Python loop | 7.6× (a first measurement of 9.0× was inflated, see §8) |
| Implied yield for all 20,000 | 0.12 s; max round-trip error 2.5e-14; 20,000 / 20,000 converged |
| Batch vs scalar, max absolute price difference | 1.6e-12 (prices ≈ 100) |
| Schedule compile | 4.0 s (≈ 200 µs per bond) |

| 200,000 bonds (10×), 10.9 M cash flows | result |
|---|---|
| Schedule compile | 40.6–41.4 s (two runs) |
| Reprice all, p50 / p99 | 133–169 ms / 145 ms (two runs) |
| Implied yield for all 200,000 | 3.0 s |
| Speed-up vs scalar loop | 5.4× |
| Peak memory | 2.1 GB |

Sample market: 9 bonds priced, 1 correctly rejected as matured; results hash
`88ec4f7b7d93b9ec45b13d361f716fed69a432faeaa87c4d35427bc17cfe06ed`. Elasticity demo (synthetic data, true e = −1.6):
estimate −1.95, 95 % CI [−3.00, −0.91], classed `indeterminate` because the interval contains −1. The engine reports
this rather than claiming the market is elastic.

Baseline: synthetic data only. Not validated against an external library (QuantLib) or vendor prices.

## 7. Trade-Off Analysis & Scalability Limits

- **CSR over a padded matrix:** bonds range from 1 to 336 remaining flows (mean 55), so padding to the longest would
  waste about 80 % of the work.
- **float64 over Decimal:** about 1e-12 absolute agreement with a 60-digit reference, at array speed.
- **Python over a compiled language:** simplest to audit; the cost shows up in compilation (below).
- **Short first stubs only:** long stubs, ex-coupon periods and per-currency joint calendars are out of scope.

Measured at 10× (200,000 bonds): **schedule compilation dominates** (about 41 s of the ≈ 45 s total; pure-Python date
arithmetic, linear in bond count). **Peak memory is 2.1 GB**, mostly the Python float and tuple objects held by
`CompiledBond`, not the NumPy arrays. **Reprice and implied-yield cost grow faster than linearly**: 10× the bonds gave 16–20× the reprice time
(8.2 ms → 133–169 ms; the 20k figure itself varied 8–15 ms across runs, so the exact ratio is uncertain) and ≈ 25× the
implied-yield time. This is consistent with the `pow` kernel becoming memory-bound once the arrays exceed cache, but
that cause was not isolated by profiling. The batch advantage over the scalar loop shrinks from 7.6× to 5.4×.

Remediation, not implemented: cache compiled schedules by term-sheet hash (compilation only repeats when a term
sheet or settlement date changes); build the flat arrays directly during compilation to avoid the tuple copies;
shard bonds across processes (the engine is immutable); move compilation and the kernel to Rust or Numba; replace
`pow` with incremental discount-factor multiplication (note this changes the summation order, so the reproducibility
tests would be re-baselined).

## 8. AI Assistance Audit Log

**Tool:** Claude (Anthropic) via claude.ai wrote the code, tests and this document in one session. Everything was run
in that session: 79 tests, the CLI, both benchmarks, and a 17-case mutation check described below.

**Reference material:** a zip of a different candidate's finished submission was supplied as a structural example. Only
its README, SUBMISSION.md, Dockerfile, Makefile, requirements and sample data were read; its source and tests were not
opened and no code was copied. Several design choices (CSR batch layout, safeguarded Newton, log-linear discount
factors, log-log OLS elasticity, a Decimal parity test) are also described in that document, so they were not
independently conceived here. They are standard techniques, but the overlap should be known.

Flaws found and fixed during the session:
1. **Three wrong test expectations (AI error, engine was right).** A "negative yield" test used price 103 on a bond with
   105 of total cash (true yield +0.39 %); a one-day-to-maturity test ignored one day of discounting; an elasticity
   intercept test forgot the `1.7·ln 100` term. Each was re-derived by hand before changing the test.
2. **Unfair speed-up baseline.** The scalar `dirty_price` also computed the Newton slope it didn't need, inflating the
   batch speed-up to 9.0×. Fixed with a lean scalar loop; honest figure 7.6×.
3. **Test-suite gaps found by mutation checking.** 17 deliberate bugs were injected one at a time. Three survived
   at first: a hard-coded ACT/ACT ICMA frequency of 2 (all tests were semiannual), a wrong Newton derivative (hidden by
   the bisection fallback), and removal of the batch attainability pre-check. The first two were real gaps, so tests
   were added (ICMA for all six frequencies; slope vs finite difference plus an evaluation-count bound) and both mutants
   are now killed. The third is defence-in-depth, since the final residual check rejects those prices anyway.
4. **Crash on a missing `clean_price`.** A bond row without it raised `KeyError` and aborted the whole run. It is now a
   per-row error, with a test.

Known limits: the Docker image was not built or run here; the results hash was verified stable across
`PYTHONHASHSEED` values on one platform, not across operating systems; no comparison with an external pricing library.
