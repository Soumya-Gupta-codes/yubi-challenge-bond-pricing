"""Fixed-income day-count conventions and year-fraction calculations.

Supports:
- 30/360 (US/NASD Bond Basis): matches ISDA 2006 / QuantLib Thirty360.NASD
- 30U/360 (US Municipal/Corporate with Feb EOM rule): matches QuantLib Thirty360.USA
- 30E/360 (Eurobond Basis): matches ISDA 2006 / QuantLib Thirty360.EurobondBasis
- ACT/360
- ACT/365F
- ACT/ACT_ISDA: matches ISDA 2006 Section 4.16(b) / QuantLib ActualActual.ISDA
- ACT/ACT_ICMA: matches ICMA Rule 251 / QuantLib ActualActual.ISMA
"""

from __future__ import annotations

import calendar as std_calendar
from datetime import date

from bondengine.models import DayCountConvention, InvalidInputError


def _is_last_day_of_february(dt: date) -> bool:
    if dt.month != 2:
        return False
    _, last_day = std_calendar.monthrange(dt.year, 2)
    return dt.day == last_day


def _days_in_year(year: int) -> int:
    return 366 if std_calendar.isleap(year) else 365


def add_months(dt: date, months: int, end_of_month: bool = False) -> date:
    """Shift a calendar date by an integer number of months, preserving EOM if requested."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    _, max_day = std_calendar.monthrange(year, month)
    if end_of_month and dt.day == std_calendar.monthrange(dt.year, dt.month)[1]:
        day = max_day
    else:
        day = min(dt.day, max_day)
    return date(year, month, day)


def _thirty_360_days(start: date, end: date, convention: DayCountConvention) -> int:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if convention == DayCountConvention.THIRTY_360_US:
        # ISDA 2006 / NASD Bond Basis (QuantLib Thirty360.NASD / BondBasis)
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif convention == DayCountConvention.THIRTY_U_360:
        # US rule with February end-of-month adjustment (QuantLib Thirty360.USA)
        if _is_last_day_of_february(start) and _is_last_day_of_february(end):
            d2 = 30
        if _is_last_day_of_february(start) or d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif convention == DayCountConvention.THIRTY_E_360:
        # Eurobond Basis (ISDA 2006 Section 4.16(g))
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
    else:  # pragma: no cover - defensive guard
        raise InvalidInputError(f"Not a 30/360 convention: {convention}")

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> float:
    if start == end:
        return 0.0
    if start.year == end.year:
        return (end - start).days / float(_days_in_year(start.year))

    first_year_end = date(start.year + 1, 1, 1)
    last_year_start = date(end.year, 1, 1)
    first_frac = (first_year_end - start).days / float(_days_in_year(start.year))
    full_years = float(end.year - start.year - 1)
    last_frac = (end - last_year_start).days / float(_days_in_year(end.year))
    return first_frac + full_years + last_frac


def _infer_icma_months(ref_start: date, ref_end: date, frequency: int | None) -> int:
    if frequency is not None and frequency > 0 and 12 % frequency == 0:
        return 12 // frequency
    approx_months = round(((ref_end - ref_start).days / 365.25) * 12.0)
    return max(1, approx_months)


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
) -> float:
    if start == end:
        return 0.0

    r_start = ref_start if ref_start is not None else start
    r_end = ref_end if ref_end is not None else end

    if r_end <= r_start:
        raise InvalidInputError("ICMA reference period must satisfy ref_end > ref_start")

    months = _infer_icma_months(r_start, r_end, frequency)
    freq_factor = 12.0 / months

    # Fast path: interval lies completely inside the reference period
    if start >= r_start and end <= r_end:
        return (end - start).days / (freq_factor * (r_end - r_start).days)

    total = 0.0
    # Handle any overlap prior to r_start by stepping notional periods backward
    if start < r_start:
        cur_end = r_start
        while start < cur_end:
            cur_start = add_months(cur_end, -months)
            seg_start = max(start, cur_start)
            seg_end = min(end, cur_end)
            if seg_end > seg_start:
                total += (seg_end - seg_start).days / (freq_factor * (cur_end - cur_start).days)
            cur_end = cur_start

    # Overlap inside [r_start, r_end]
    mid_start = max(start, r_start)
    mid_end = min(end, r_end)
    if mid_end > mid_start:
        total += (mid_end - mid_start).days / (freq_factor * (r_end - r_start).days)

    # Handle any overlap after r_end by stepping notional periods forward
    if end > r_end:
        cur_start = r_end
        while end > cur_start:
            cur_end = add_months(cur_start, months)
            seg_start = max(start, cur_start)
            seg_end = min(end, cur_end)
            if seg_end > seg_start:
                total += (seg_end - seg_start).days / (freq_factor * (cur_end - cur_start).days)
            cur_start = cur_end

    return total


def day_count(start: date, end: date, convention: DayCountConvention | str) -> int:
    """Return the integer day count between `start` and `end` under `convention`."""
    conv = DayCountConvention(convention)
    if end < start:
        return -day_count(end, start, conv)
    if conv in (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_U_360,
        DayCountConvention.THIRTY_E_360,
    ):
        return _thirty_360_days(start, end, conv)
    return (end - start).days


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Return the year fraction between `start` and `end` under `convention`."""
    conv = DayCountConvention(convention)
    if end == start:
        return 0.0
    if end < start:
        return -year_fraction(
            end,
            start,
            conv,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
        )

    if conv in (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_U_360,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
    ):
        return day_count(start, end, conv) / 360.0

    if conv == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if conv == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)

    if conv == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start=ref_start, ref_end=ref_end, frequency=frequency)

    raise InvalidInputError(f"Unsupported day-count convention: {conv}")


def day_count_and_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> tuple[int, float]:
    """Return `(day_count, year_fraction)` in a single call."""
    return (
        day_count(start, end, convention),
        year_fraction(
            start,
            end,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
        ),
    )
