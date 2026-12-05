"""pytest-benchmark microbenchmarks for scalar and vectorized batch pricing paths."""

from datetime import date

import pytest

from bondengine.batch import generate_synthetic_batch_inputs, price_batch_arrays
from bondengine.models import Bond, DayCountConvention, Frequency, MarketData
from bondengine.pricing import price_bond
from bondengine.yield_solver import solve_yield


@pytest.mark.benchmark
def test_benchmark_scalar_price(benchmark: object) -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        coupon_rate=0.065,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    md = MarketData(settlement_date=date(2025, 4, 15), yield_rate=0.06)
    res = benchmark(price_bond, bond, md)  # type: ignore[operator]
    assert res.dirty_price > 100.0


@pytest.mark.benchmark
def test_benchmark_scalar_yield_solve(benchmark: object) -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        coupon_rate=0.065,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    md = MarketData(settlement_date=date(2025, 4, 15), clean_price=103.5)
    res = benchmark(solve_yield, bond, md)  # type: ignore[operator]
    assert res.converged


@pytest.mark.benchmark
def test_benchmark_batch_10k(benchmark: object) -> None:
    inputs = generate_synthetic_batch_inputs(10_000, seed=42)
    res = benchmark(price_batch_arrays, inputs)  # type: ignore[operator]
    assert len(res["dirty_prices"]) == 10_000
