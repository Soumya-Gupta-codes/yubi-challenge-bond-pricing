"""Tests for price elasticity of demand, vectorized batch engine, and scalar-batch parity."""

import random
from datetime import date, timedelta

import numpy as np
import pytest

from bondengine.batch import (
    generate_synthetic_batch_inputs,
    price_batch,
    price_batch_arrays,
)
from bondengine.elasticity import (
    arc_elasticity,
    calibrate_constant_elasticity,
    calibrate_semi_log_demand,
    demand_impact_of_yield_shift,
    logistic_demand_from_yield,
)
from bondengine.models import (
    Bond,
    BusinessDayConvention,
    Compounding,
    DayCountConvention,
    ElasticityObservation,
    Frequency,
    InvalidInputError,
    MarketData,
    StubRule,
)
from bondengine.pricing import price_bond
from bondengine.risk import calculate_risk


def test_constant_elasticity_recovery_from_seeded_noisy_data() -> None:
    rng = np.random.default_rng(12345)
    true_a = 1.5e6
    true_eps = 1.85
    prices = np.linspace(85.0, 115.0, 40)
    noise = rng.normal(0.0, 0.015, size=len(prices))
    quantities = true_a * (prices ** (-true_eps)) * np.exp(noise)

    obs = [
        ElasticityObservation(price=float(p), quantity=float(q))
        for p, q in zip(prices, quantities, strict=True)
    ]
    model = calibrate_constant_elasticity(obs, min_price=85.0, max_price=115.0)
    res = model.result

    assert res.elasticity == pytest.approx(true_eps, abs=0.10)
    assert res.elasticity_std_error > 0.0
    assert res.elasticity_std_error < 0.05
    assert res.r_squared > 0.98
    assert model.point_elasticity(100.0) == pytest.approx(res.elasticity, abs=1e-12)
    assert res.revenue_maximizing_price == pytest.approx(85.0)  # elastic -> lower price bound


def test_semi_log_arc_logistic_and_yield_shift_impact() -> None:
    rng = np.random.default_rng(99)
    true_a = 5000.0
    true_beta = 0.02
    prices = np.linspace(70.0, 120.0, 30)
    quantities = true_a * np.exp(-true_beta * prices) * np.exp(rng.normal(0.0, 0.01, size=30))
    obs = [
        ElasticityObservation(price=float(p), quantity=float(q))
        for p, q in zip(prices, quantities, strict=True)
    ]
    semi_model = calibrate_semi_log_demand(obs)
    assert semi_model.result.elasticity == pytest.approx(true_beta, abs=0.002)
    assert semi_model.result.revenue_maximizing_price == pytest.approx(
        1.0 / semi_model.result.elasticity, rel=1e-12
    )
    assert semi_model.point_elasticity(100.0) == pytest.approx(
        semi_model.result.elasticity * 100.0, rel=1e-12
    )

    arc = arc_elasticity(100.0, 1000.0, 105.0, 900.0)
    assert arc > 0.0

    q_low_y = logistic_demand_from_yield(0.04, q_max=1000.0, steepness_k=60.0, midpoint_yield=0.06)
    q_high_y = logistic_demand_from_yield(0.08, q_max=1000.0, steepness_k=60.0, midpoint_yield=0.06)
    assert q_high_y > q_low_y

    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    md = MarketData(settlement_date=date(2025, 4, 10), yield_rate=0.055)
    impact = demand_impact_of_yield_shift(bond, md, semi_model, yield_shift_bps=25.0)
    assert impact["shifted_dirty_price"] < impact["base_dirty_price"]
    assert impact["shifted_quantity"] > impact["base_quantity"]

    with pytest.raises(InvalidInputError):
        calibrate_constant_elasticity(obs[:2])


def test_batch_matches_scalar_within_1e_12_and_is_deterministic() -> None:
    rng = random.Random(2026)
    dcs = [
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_U_360,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    ]
    freqs = [
        Frequency.ZERO,
        Frequency.ANNUAL,
        Frequency.SEMI_ANNUAL,
        Frequency.QUARTERLY,
        Frequency.MONTHLY,
    ]
    comps = [Compounding.PERIODIC, Compounding.ANNUAL, Compounding.CONTINUOUS]

    bonds: list[Bond] = []
    mds: list[MarketData] = []
    for i in range(60):
        freq = rng.choice(freqs)
        dc = rng.choice(dcs)
        comp = rng.choice(comps)
        issue = date(2022, rng.randint(1, 12), rng.randint(1, 28))
        years = rng.randint(1, 15)
        maturity = date(issue.year + years, issue.month, issue.day)
        coupon = 0.0 if freq == Frequency.ZERO else round(rng.uniform(0.01, 0.09), 4)
        offset = rng.randint(0, (maturity - issue).days - 2)
        settle = issue + timedelta(days=offset)
        ytm = round(rng.uniform(-0.01, 0.14), 4)

        # Include some custom calendars/stubs/amortization to test both paths
        if i % 10 == 0 and freq != Frequency.ZERO:
            b = Bond(
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                calendar_name="INDIA_NSE",
                stub_rule=StubRule.LONG_FIRST,
            )
        else:
            b = Bond(
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                end_of_month=(i % 5 == 0),
            )
        bonds.append(b)
        mds.append(MarketData(settlement_date=settle, yield_rate=ytm, compounding=comp))

    batch1 = price_batch(bonds, mds)
    batch2 = price_batch(bonds, mds)
    assert batch1 == batch2  # strict determinism

    for idx, (b, m) in enumerate(zip(bonds, mds, strict=True)):
        sp = price_bond(b, m)
        sr = calculate_risk(b, m)
        assert batch1.dirty_prices[idx] == pytest.approx(sp.dirty_price, abs=1e-12)
        assert batch1.clean_prices[idx] == pytest.approx(sp.clean_price, abs=1e-12)
        assert batch1.accrued_interests[idx] == pytest.approx(sp.accrued_interest, abs=1e-12)
        assert batch1.macaulay_durations[idx] == pytest.approx(sr.macaulay_duration, abs=1e-12)
        assert batch1.modified_durations[idx] == pytest.approx(sr.modified_duration, abs=1e-12)
        assert batch1.convexities[idx] == pytest.approx(sr.convexity, abs=1e-11)
        assert batch1.dv01s[idx] == pytest.approx(sr.dv01, abs=1e-12)


def test_batch_100k_arrays_runs_and_matches_deterministically() -> None:
    inputs1 = generate_synthetic_batch_inputs(100_000, seed=42)
    inputs2 = generate_synthetic_batch_inputs(100_000, seed=42)
    res1 = price_batch_arrays(inputs1)
    res2 = price_batch_arrays(inputs2)
    assert res1["dirty_prices"].shape == (100_000,)
    assert np.array_equal(res1["dirty_prices"], res2["dirty_prices"])
    assert np.all(np.isfinite(res1["dirty_prices"]))
    assert np.all(res1["dirty_prices"] > 0.0)
