"""Tests for day-count conventions and QuantLib parity checks."""

from datetime import date

import pytest

from bondengine.daycount import day_count, day_count_and_fraction, year_fraction
from bondengine.models import DayCountConvention, InvalidInputError

ql = pytest.importorskip("QuantLib", reason="QuantLib not installed; skipping parity checks")


def _to_ql_date(d: date) -> "ql.Date":
    return ql.Date(d.day, d.month, d.year)


def test_30_360_feb_and_31st_edge_cases() -> None:
    # 30/360 (US/NASD BondBasis)
    assert day_count(date(2024, 1, 31), date(2024, 2, 29), DayCountConvention.THIRTY_360_US) == 29
    assert day_count(date(2024, 1, 31), date(2024, 3, 31), DayCountConvention.THIRTY_360_US) == 60
    assert day_count(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_360_US) == 33
    assert day_count(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US) == 32

    # 30U/360 (Feb EOM rule)
    assert day_count(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_U_360) == 30
    assert day_count(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_U_360) == 30
    assert day_count(date(2024, 2, 28), date(2024, 3, 31), DayCountConvention.THIRTY_U_360) == 33

    # 30E/360 (Eurobond)
    assert day_count(date(2024, 1, 31), date(2024, 3, 31), DayCountConvention.THIRTY_E_360) == 60
    assert day_count(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_E_360) == 31
    assert day_count(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_E_360) == 32


def test_act_360_act_365f_and_act_act_isda() -> None:
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 2024 is leap year: 182 days
    dc, yf = day_count_and_fraction(d1, d2, DayCountConvention.ACT_360)
    assert dc == 182
    assert yf == pytest.approx(182 / 360.0, abs=1e-15)

    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(
        182 / 365.0, abs=1e-15
    )
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
        182 / 366.0, abs=1e-15
    )

    # Cross-year leap -> non-leap
    cross = year_fraction(date(2024, 7, 1), date(2025, 7, 1), DayCountConvention.ACT_ACT_ISDA)
    expected = (date(2025, 1, 1) - date(2024, 7, 1)).days / 366.0 + (
        date(2025, 7, 1) - date(2025, 1, 1)
    ).days / 365.0
    assert cross == pytest.approx(expected, abs=1e-15)


def test_symmetry_and_zero_length() -> None:
    d1, d2 = date(2024, 3, 15), date(2026, 9, 15)
    for conv in DayCountConvention:
        assert day_count(d1, d1, conv) == 0
        assert year_fraction(d1, d1, conv) == 0.0
        assert day_count(d2, d1, conv) == -day_count(d1, d2, conv)
        assert year_fraction(d2, d1, conv) == pytest.approx(-year_fraction(d1, d2, conv), abs=1e-15)

    with pytest.raises(InvalidInputError):
        year_fraction(d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_start=d2, ref_end=d1)


@pytest.mark.parity
@pytest.mark.parametrize(
    "start,end",
    [
        (date(2023, 2, 28), date(2023, 3, 31)),
        (date(2024, 2, 29), date(2024, 3, 31)),
        (date(2024, 1, 31), date(2024, 8, 31)),
        (date(2023, 11, 15), date(2025, 5, 15)),
        (date(2024, 2, 29), date(2028, 2, 29)),
    ],
)
def test_quantlib_daycount_parity(start: date, end: date) -> None:
    qd1, qd2 = _to_ql_date(start), _to_ql_date(end)
    pairs = [
        (DayCountConvention.THIRTY_360_US, ql.Thirty360(ql.Thirty360.NASD)),
        (DayCountConvention.THIRTY_U_360, ql.Thirty360(ql.Thirty360.USA)),
        (DayCountConvention.THIRTY_E_360, ql.Thirty360(ql.Thirty360.EurobondBasis)),
        (DayCountConvention.ACT_360, ql.Actual360()),
        (DayCountConvention.ACT_365F, ql.Actual365Fixed()),
        (DayCountConvention.ACT_ACT_ISDA, ql.ActualActual(ql.ActualActual.ISDA)),
    ]
    for conv, ql_dc in pairs:
        assert day_count(start, end, conv) == ql_dc.dayCount(qd1, qd2)
        assert year_fraction(start, end, conv) == pytest.approx(
            ql_dc.yearFraction(qd1, qd2), abs=1e-14
        )


@pytest.mark.parity
def test_quantlib_icma_parity() -> None:
    ql_icma = ql.ActualActual(ql.ActualActual.ISMA)
    ref_s, ref_e = date(2024, 1, 15), date(2024, 7, 15)
    cases = [
        (date(2024, 1, 15), date(2024, 7, 15)),  # regular
        (date(2024, 3, 1), date(2024, 7, 15)),  # short first
        (date(2023, 11, 15), date(2024, 7, 15)),  # long first
        (date(2024, 1, 15), date(2024, 9, 15)),  # long last
    ]
    for s, e in cases:
        ours = year_fraction(
            s, e, DayCountConvention.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2
        )
        theirs = ql_icma.yearFraction(
            _to_ql_date(s), _to_ql_date(e), _to_ql_date(ref_s), _to_ql_date(ref_e)
        )
        assert ours == pytest.approx(theirs, abs=1e-14)
