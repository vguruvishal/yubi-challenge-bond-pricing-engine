import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from bondpricer import BondBatch, PricingError, dirty_price, yield_from_dirty, analytics
from bondpricer.__main__ import main, price_market, results_hash

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data" / "sample_market.json"


@pytest.fixture(scope="module")
def batch(synthetic_compiled):
    return BondBatch(synthetic_compiled)


@pytest.fixture(scope="module")
def yields(synthetic_compiled):
    return np.random.default_rng(3).uniform(-0.005, 0.18, size=len(synthetic_compiled))


def test_batch_equals_scalar(batch, synthetic_compiled, yields):
    scalar = np.array([dirty_price(cb, float(y)) for cb, y in zip(synthetic_compiled, yields)])
    assert np.max(np.abs(batch.dirty(yields) - scalar) / scalar) < 1e-13
    clean = batch.clean(yields)
    assert np.allclose(clean, scalar - batch.accrued, rtol=1e-13)


def test_batch_duration_equals_scalar(batch, synthetic_compiled, yields):
    md = batch.modified_duration(yields)
    ref = np.array([analytics(cb, float(y)).modified for cb, y in zip(synthetic_compiled, yields)])
    assert np.allclose(md, ref, rtol=1e-12)


def test_batch_implied_yield_matches_scalar_and_roundtrips(batch, synthetic_compiled, yields):
    prices = batch.dirty(yields)
    solved, ok = batch.implied_yield(prices)
    assert ok.all()
    assert np.max(np.abs(solved - yields)) < 1e-9
    for i in range(0, 300, 25):
        assert solved[i] == pytest.approx(yield_from_dirty(synthetic_compiled[i], float(prices[i])), abs=1e-9)


def test_batch_unsolvable_prices_are_nan_not_exceptions(batch):
    bad = np.full(batch.n, 100.0)
    bad[0], bad[1], bad[2], bad[3] = -5.0, 0.0, np.nan, 1e9
    solved, ok = batch.implied_yield(bad)
    assert not ok[:4].any() and np.isnan(solved[:4]).all()
    assert ok[4:].all()                                    # the rest are unaffected


def test_batch_bitwise_deterministic_and_thread_safe(batch, yields):
    first = batch.dirty(yields).tobytes()
    assert batch.dirty(yields).tobytes() == first
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: batch.dirty(yields).tobytes(), range(32)))
    assert all(o == first for o in outs)


def test_batch_is_immutable_and_validates_shapes(batch, yields):
    with pytest.raises(ValueError):
        batch.amounts[0] = 0.0
    with pytest.raises(PricingError):
        batch.dirty(yields[:-1])
    with pytest.raises(PricingError):
        batch.dirty(np.full(batch.n, -50.0))               # 1 + y/f <= 0
    with pytest.raises(PricingError):
        BondBatch([])


def test_batch_handles_skewed_cash_flow_counts(synthetic_compiled):
    lens = sorted(len(c.amounts) for c in synthetic_compiled)
    assert lens[0] < 5 and lens[-1] > 100                  # fixture really is skewed
    ys = np.full(len(synthetic_compiled), 0.07)
    b = BondBatch(synthetic_compiled)
    assert b.n_flows == sum(lens)
    assert np.all(np.isfinite(b.dirty(ys)))


# ---------------------------- end to end ----------------------------
def test_sample_market_end_to_end(tmp_path):
    assert main(["--input", str(MARKET), "--out", str(tmp_path), "--no-bench"]) == 0
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["sha256"] == results_hash(saved["results"])
    rows = {r["id"]: r for r in saved["results"]["bonds"]}
    assert rows["MATURED-EDGE-CASE"]["status"] == "error"                   # reported, not a crash
    ok = [r for r in rows.values() if r["status"] == "ok"]
    assert len(ok) == 9
    for r in ok:                                                            # price in -> same price out
        assert r["dirty_price"] - r["accrued"] == pytest.approx(r["clean_price"], abs=1e-8)
        assert r["macaulay"] > r["modified_duration"] > 0 and r["dv01"] > 0
    assert rows["TBILL-ZERO-2027"]["accrued"] == 0.0
    assert saved["results"]["demand"]["elasticity"] < 0


def test_runs_are_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    main(["--out", str(a), "--no-bench"])
    main(["--out", str(b), "--no-bench"])
    assert (a / "results.json").read_bytes() == (b / "results.json").read_bytes()


def test_hash_independent_of_python_hash_seed():
    env_base = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    outs = set()
    for seed in ("0", "1", "12345"):
        r = subprocess.run([sys.executable, "-m", "bondpricer", "--no-bench", "--out", str(ROOT / "outputs" / "_tmp")],
                           env={**env_base, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True)
        outs.add([ln for ln in r.stdout.splitlines() if ln.startswith("results sha256")][0])
    assert len(outs) == 1
    import shutil
    shutil.rmtree(ROOT / "outputs" / "_tmp", ignore_errors=True)


def test_price_market_reports_per_bond_errors_without_aborting():
    market = json.loads(MARKET.read_text())
    market["bonds"].append({"id": "BROKEN", "issue": "2025-01-01", "maturity": "2030-01-01", "coupon": 0.05,
                            "freq": 5, "dc": "30/360", "clean_price": 100})
    market["bonds"].append({"id": "BAD-PRICE", "issue": "2025-01-01", "maturity": "2030-01-01", "coupon": 0.05,
                            "freq": 2, "dc": "30/360", "clean_price": -3})
    rows = {r["id"]: r for r in price_market(market)["bonds"]}
    assert rows["BROKEN"]["status"] == "error" and rows["BAD-PRICE"]["status"] == "error"
    assert rows["IN-GSEC-7.10-2034"]["status"] == "ok"


def test_missing_clean_price_is_a_row_error():
    market = json.loads(MARKET.read_text())
    market["bonds"] = [{k: v for k, v in market["bonds"][0].items() if k != "clean_price"}]
    row = price_market(market)["bonds"][0]
    assert row["status"] == "error" and "clean_price" in row["error"]
