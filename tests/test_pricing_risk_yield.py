"""Tests for pricing, yield solving, analytical risk, finite-difference checks, and QuantLib parity."""

import random
from datetime import date, timedelta

import pytest

from bondengine.models import (
    Bond,
    Compounding,
    ConvergenceError,
    DayCountConvention,
    Frequency,
    InvalidInputError,
    MarketData,
    ZeroCurvePoint,
)
from bondengine.pricing import accrued_interest, price_bond
from bondengine.risk import calculate_risk, finite_difference_risk
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import solve_yield


def test_par_bond_on_coupon_date_prices_at_face() -> None:
    for dc in (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_ACT_ICMA,
    ):
        for freq in (
            Frequency.ANNUAL,
            Frequency.SEMI_ANNUAL,
            Frequency.QUARTERLY,
            Frequency.MONTHLY,
        ):
            bond = Bond(
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029, 1, 15),
                coupon_rate=0.06,
                frequency=freq,
                face_value=100.0,
                day_count=dc,
            )
            md = MarketData(
                settlement_date=date(2025, 1, 15),
                yield_rate=0.06,
                compounding=Compounding.PERIODIC,
            )
            res = price_bond(bond, md)
            assert res.accrued_interest == 0.0
            assert res.dirty_price == pytest.approx(100.0, abs=1e-12)
            assert res.clean_price == pytest.approx(100.0, abs=1e-12)


def test_zero_coupon_formula_and_clean_accrued_identity() -> None:
    zcb = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.0,
        frequency=Frequency.ZERO,
        face_value=1000.0,
        day_count=DayCountConvention.ACT_365F,
    )
    settle = date(2024, 7, 15)
    y = 0.055
    res = price_bond(
        zcb,
        MarketData(
            settlement_date=settle,
            yield_rate=y,
            compounding=Compounding.PERIODIC,
            compounding_frequency=2,
        ),
    )
    t_years = (date(2029, 1, 15) - settle).days / 365.0
    expected = 1000.0 / ((1.0 + y / 2.0) ** (2.0 * t_years))
    assert res.accrued_interest == 0.0
    assert res.dirty_price == pytest.approx(expected, abs=1e-12)
    assert res.clean_price + res.accrued_interest == pytest.approx(res.dirty_price, abs=1e-14)


def test_price_yield_roundtrip_extreme_cases() -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        face_value=100.0,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2025, 4, 10)

    # Zero, negative, normal, deep-discount, and distressed yields
    for y in (-0.03, 0.0, 0.05, 0.25, 1.50, 3.00):
        for comp in (Compounding.PERIODIC, Compounding.ANNUAL, Compounding.CONTINUOUS):
            md = MarketData(settlement_date=settle, yield_rate=y, compounding=comp)
            pr = price_bond(bond, md)
            solved = solve_yield(
                bond,
                MarketData(settlement_date=settle, clean_price=pr.clean_price, compounding=comp),
            )
            assert solved.converged
            assert solved.yield_rate == pytest.approx(y, abs=1e-10)
            re_priced = price_bond(
                bond,
                MarketData(settlement_date=settle, yield_rate=solved.yield_rate, compounding=comp),
            )
            assert re_priced.dirty_price == pytest.approx(pr.dirty_price, abs=1e-10)


def test_100y_1day_and_after_last_coupon_settlement() -> None:
    # 100-year bond
    century = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2124, 1, 15),
        coupon_rate=0.045,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    pr_100 = price_bond(century, MarketData(settlement_date=date(2025, 1, 15), yield_rate=0.06))
    sol_100 = solve_yield(
        century, MarketData(settlement_date=date(2025, 1, 15), dirty_price=pr_100.dirty_price)
    )
    assert sol_100.yield_rate == pytest.approx(0.06, abs=1e-10)

    # 1-day to maturity
    one_day = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle_1d = date(2025, 1, 14)
    pr_1d = price_bond(one_day, MarketData(settlement_date=settle_1d, yield_rate=0.04))
    sol_1d = solve_yield(
        one_day, MarketData(settlement_date=settle_1d, dirty_price=pr_1d.dirty_price)
    )
    assert sol_1d.method == "analytic_zero"
    assert sol_1d.yield_rate == pytest.approx(0.04, abs=1e-12)


def test_zero_curve_pricing_and_error_cases() -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.05,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle = date(2024, 7, 15)
    # Flat zero curve must match flat continuous yield pricing
    flat_curve = (
        ZeroCurvePoint(tenor_years=0.5, rate=0.045),
        ZeroCurvePoint(tenor_years=5.0, rate=0.045),
    )
    pr_curve = price_bond(
        bond,
        MarketData(
            settlement_date=settle,
            zero_curve=flat_curve,
            compounding=Compounding.CONTINUOUS,
        ),
    )
    pr_yield = price_bond(
        bond,
        MarketData(
            settlement_date=settle,
            yield_rate=0.045,
            compounding=Compounding.CONTINUOUS,
        ),
    )
    assert pr_curve.dirty_price == pytest.approx(pr_yield.dirty_price, abs=1e-12)

    # Settlement on maturity has 0 remaining cash flows; solver raises ConvergenceError
    with pytest.raises(ConvergenceError):
        solve_yield(bond, MarketData(settlement_date=date(2027, 1, 15), dirty_price=100.0))

    with pytest.raises(InvalidInputError):
        price_bond(bond, MarketData(settlement_date=date(2028, 1, 1), yield_rate=0.05))


def test_analytical_risk_matches_finite_difference() -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        coupon_rate=0.0625,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    for comp in (Compounding.PERIODIC, Compounding.ANNUAL, Compounding.CONTINUOUS):
        md = MarketData(settlement_date=date(2025, 3, 20), yield_rate=0.058, compounding=comp)
        risk = calculate_risk(bond, md)
        fd = finite_difference_risk(bond, md, bump_bps=0.05)

        assert risk.modified_duration == pytest.approx(fd["modified_duration"], rel=1e-7)
        assert risk.convexity == pytest.approx(fd["convexity"], rel=1e-5)
        assert risk.dv01 == pytest.approx(fd["dv01"], rel=1e-7)
        assert risk.convexity > 0.0
        assert risk.macaulay_duration >= risk.modified_duration - 1e-12


def test_price_strictly_decreasing_in_yield_and_sum_of_cash_flows() -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=0.07,
        frequency=Frequency.QUARTERLY,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    cfs = generate_schedule(bond)
    assert sum(cf.total_amount for cf in cfs) == pytest.approx(
        sum(cf.coupon_amount for cf in cfs) + sum(cf.principal_amount for cf in cfs),
        abs=1e-12,
    )

    yields = [-0.02, 0.0, 0.03, 0.07, 0.12, 0.25]
    prices = [
        price_bond(bond, MarketData(settlement_date=date(2024, 6, 1), yield_rate=y)).dirty_price
        for y in yields
    ]
    assert all(p1 > p2 for p1, p2 in zip(prices, prices[1:], strict=False))


@pytest.mark.parity
def test_quantlib_bond_pricing_accrued_and_yield_parity() -> None:
    ql = pytest.importorskip("QuantLib", reason="QuantLib not installed; skipping parity checks")

    rng = random.Random(42)
    dc_map = [
        (DayCountConvention.THIRTY_360_US, ql.Thirty360(ql.Thirty360.NASD)),
        (DayCountConvention.THIRTY_E_360, ql.Thirty360(ql.Thirty360.EurobondBasis)),
        (DayCountConvention.ACT_360, ql.Actual360()),
        (DayCountConvention.ACT_365F, ql.Actual365Fixed()),
        (DayCountConvention.ACT_ACT_ISDA, ql.ActualActual(ql.ActualActual.ISDA)),
        (DayCountConvention.ACT_ACT_ICMA, ql.ActualActual(ql.ActualActual.ISMA)),
    ]
    freq_map = [
        (Frequency.ANNUAL, ql.Annual),
        (Frequency.SEMI_ANNUAL, ql.Semiannual),
        (Frequency.QUARTERLY, ql.Quarterly),
        (Frequency.MONTHLY, ql.Monthly),
    ]

    for _ in range(30):
        dc_enum, ql_dc = rng.choice(dc_map)
        freq_enum, ql_freq = rng.choice(freq_map)
        years = rng.randint(2, 12)
        issue = date(2023, rng.randint(1, 12), rng.randint(1, 28))
        maturity = date(issue.year + years, issue.month, issue.day)
        coupon = round(rng.uniform(0.01, 0.10), 4)
        ytm = round(rng.uniform(0.005, 0.12), 4)
        offset_days = rng.randint(1, (maturity - issue).days - 30)
        settle = issue + timedelta(days=offset_days)

        bond = Bond(
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=coupon,
            frequency=freq_enum,
            face_value=100.0,
            day_count=dc_enum,
        )
        md = MarketData(settlement_date=settle, yield_rate=ytm, compounding=Compounding.PERIODIC)
        ours = price_bond(bond, md)
        ours_acc = accrued_interest(bond, settle)

        ql_issue = ql.Date(issue.day, issue.month, issue.year)
        ql_mat = ql.Date(maturity.day, maturity.month, maturity.year)
        ql_settle = ql.Date(settle.day, settle.month, settle.year)
        ql.Settings.instance().evaluationDate = ql_settle

        ql_sch = ql.Schedule(
            ql_issue,
            ql_mat,
            ql.Period(ql_freq),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        ql_bond = ql.FixedRateBond(0, 100.0, ql_sch, [coupon], ql_dc)

        ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
        ql_clean = ql_bond.cleanPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
        ql_acc = ql_bond.accruedAmount(ql_settle)
        ql_ytm = ql_bond.bondYield(
            ql.BondPrice(ql_clean, ql.BondPrice.Clean),
            ql_dc,
            ql.Compounded,
            ql_freq,
            ql_settle,
            1e-12,
        )

        assert ours_acc == pytest.approx(ql_acc, abs=1e-9)
        assert ours.dirty_price == pytest.approx(ql_dirty, abs=1e-8)
        assert ours.clean_price == pytest.approx(ql_clean, abs=1e-8)

        solved = solve_yield(
            bond,
            MarketData(
                settlement_date=settle,
                clean_price=ql_clean,
                compounding=Compounding.PERIODIC,
            ),
        )
        assert solved.yield_rate == pytest.approx(ql_ytm, abs=1e-8)
