"""Targeted edge-case tests for explicit stubs, extreme yields, elasticity regimes, and API errors."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondengine.api import app
from bondengine.calendar import BusinessCalendar
from bondengine.daycount import day_count, year_fraction
from bondengine.elasticity import (
    arc_elasticity,
    calibrate_constant_elasticity,
    calibrate_semi_log_demand,
    demand_impact_of_yield_shift,
    logistic_demand_from_yield,
)
from bondengine.models import (
    Bond,
    Compounding,
    ConvergenceError,
    DayCountConvention,
    ElasticityObservation,
    Frequency,
    InvalidInputError,
    MarketData,
)
from bondengine.pricing import accrued_interest, price_bond
from bondengine.risk import calculate_risk, finite_difference_risk
from bondengine.schedule import build_schedule
from bondengine.yield_solver import solve_yield

client = TestClient(app)


def test_explicit_first_and_last_coupon_dates_and_settlement_edge_dates() -> None:
    cfs = build_schedule(
        issue_date=date(2024, 1, 10),
        maturity_date=date(2026, 6, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        first_coupon_date=date(2024, 9, 15),
        last_coupon_date=date(2026, 3, 15),
    )
    assert cfs[0].payment_date == date(2024, 9, 15)
    assert cfs[-2].payment_date == date(2026, 3, 15)
    assert cfs[-1].payment_date == date(2026, 6, 15)

    # Single explicit stub equal to first/last
    cfs_single = build_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=0.05,
        frequency=2,
        first_coupon_date=date(2024, 7, 15),
        last_coupon_date=date(2024, 7, 15),
    )
    assert len(cfs_single) == 2

    # Settlement on maturity date returns 0 accrued and 0 remaining cash flows
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=0.05,
        frequency=2,
    )
    assert accrued_interest(bond, date(2026, 1, 15)) == 0.0
    pr_mat = price_bond(bond, MarketData(settlement_date=date(2026, 1, 15), yield_rate=0.05))
    assert pr_mat.remaining_cash_flows == 0
    assert pr_mat.dirty_price == 0.0

    rk_mat = calculate_risk(bond, MarketData(settlement_date=date(2026, 1, 15), yield_rate=0.05))
    assert rk_mat.modified_duration == 0.0

    # Risk solved directly from clean_price without yield_rate
    pr_mid = price_bond(bond, MarketData(settlement_date=date(2024, 7, 15), yield_rate=0.04))
    rk_from_px = calculate_risk(
        bond, MarketData(settlement_date=date(2024, 7, 15), clean_price=pr_mid.clean_price)
    )
    assert rk_from_px.yield_rate == pytest.approx(0.04, abs=1e-10)


def test_daycount_and_calendar_edge_branches() -> None:
    # ICMA multi-period spanning outside ref_start and ref_end
    yf = year_fraction(
        date(2023, 7, 15),
        date(2025, 1, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=2,
    )
    assert yf == pytest.approx(1.5, abs=1e-12)
    assert day_count(date(2024, 3, 15), date(2024, 3, 15), DayCountConvention.ACT_360) == 0

    cal = BusinessCalendar.weekend_only()
    assert cal.business_days_between(date(2025, 1, 10), date(2025, 1, 10)) == 0


def test_yield_solver_bracket_expansion_and_errors() -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle = date(2024, 4, 15)

    # Very negative continuous yield and deep distressed positive yield
    for comp, y_val in [
        (Compounding.CONTINUOUS, -0.35),
        (Compounding.ANNUAL, -0.45),
        (Compounding.PERIODIC, 2.50),
    ]:
        pr = price_bond(
            bond, MarketData(settlement_date=settle, yield_rate=y_val, compounding=comp)
        )
        sol = solve_yield(
            bond,
            MarketData(settlement_date=settle, dirty_price=pr.dirty_price, compounding=comp),
        )
        assert sol.yield_rate == pytest.approx(y_val, abs=1e-9)

    # Price beyond continuous floor (-50.0) or settlement on maturity -> ConvergenceError
    with pytest.raises(ConvergenceError):
        solve_yield(
            bond,
            MarketData(
                settlement_date=settle,
                dirty_price=1e120,
                compounding=Compounding.CONTINUOUS,
            ),
        )

    with pytest.raises(InvalidInputError):
        solve_yield(bond, MarketData(settlement_date=settle))

    with pytest.raises(InvalidInputError):
        finite_difference_risk(bond, MarketData(settlement_date=settle))


def test_elasticity_inelastic_unit_elastic_and_error_branches() -> None:
    # Inelastic demand (eps < 1) -> bounded max_price
    obs_inel = [
        ElasticityObservation(price=90.0, quantity=105.0),
        ElasticityObservation(price=100.0, quantity=100.0),
        ElasticityObservation(price=110.0, quantity=96.0),
    ]
    m_inel = calibrate_constant_elasticity(obs_inel, min_price=90.0, max_price=110.0)
    assert m_inel.result.elasticity < 1.0
    assert m_inel.result.revenue_maximizing_price == 110.0

    # Unit elastic (eps == 1) -> midpoint
    obs_unit = [
        ElasticityObservation(price=80.0, quantity=125.0),
        ElasticityObservation(price=100.0, quantity=100.0),
        ElasticityObservation(price=125.0, quantity=80.0),
    ]
    m_unit = calibrate_constant_elasticity(obs_unit, min_price=80.0, max_price=125.0)
    assert m_unit.result.revenue_maximizing_price == pytest.approx(102.5)

    # Unbounded constant elasticity
    m_unb = calibrate_constant_elasticity(obs_inel)
    assert m_unb.result.revenue_maximizing_price is None

    # Semi-log with zero slope
    obs_flat = [
        ElasticityObservation(price=90.0, quantity=100.0),
        ElasticityObservation(price=100.0, quantity=100.0),
        ElasticityObservation(price=110.0, quantity=100.0),
    ]
    m_flat = calibrate_semi_log_demand(obs_flat)
    assert m_flat.result.revenue_maximizing_price is None

    # Logistic extreme clamping
    assert (
        logistic_demand_from_yield(-20.0, q_max=100.0, steepness_k=50.0, midpoint_yield=0.05) == 0.0
    )
    assert (
        logistic_demand_from_yield(20.0, q_max=100.0, steepness_k=50.0, midpoint_yield=0.05)
        == 100.0
    )

    with pytest.raises(InvalidInputError):
        arc_elasticity(100.0, 50.0, 100.0, 40.0)
    with pytest.raises(InvalidInputError):
        m_unit.predict_quantity(-5.0)
    with pytest.raises(InvalidInputError):
        demand_impact_of_yield_shift(
            Bond(issue_date=date(2024, 1, 15), maturity_date=date(2026, 1, 15), coupon_rate=0.05),
            MarketData(settlement_date=date(2025, 1, 15)),
            m_unit,
            10.0,
        )


def test_api_additional_branches() -> None:
    bond = {
        "issue_date": "2024-01-15",
        "maturity_date": "2028-01-15",
        "coupon_rate": 0.05,
        "frequency": 2,
    }
    # ConvergenceError -> 422 (settlement on maturity has 0 future cash flows)
    r422 = client.post(
        "/yield",
        json={
            "bond": bond,
            "market_data": {
                "settlement_date": "2028-01-15",
                "dirty_price": 100.0,
                "compounding": "ANNUAL",
            },
        },
    )
    assert r422.status_code == 422

    # Batch items payload shape + semi_log elasticity via API
    r_batch = client.post(
        "/batch-price",
        json={
            "items": [
                {"bond": bond, "market_data": {"settlement_date": "2025-01-15", "yield_rate": 0.05}}
            ]
        },
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 1

    r_semi = client.post(
        "/elasticity",
        json={
            "observations": [
                {"price": 90.0, "quantity": 1200.0},
                {"price": 100.0, "quantity": 950.0},
                {"price": 110.0, "quantity": 750.0},
            ],
            "model_type": "semi_log",
        },
    )
    assert r_semi.status_code == 200
    assert r_semi.json()["calibration"]["revenue_maximizing_price"] > 0.0
