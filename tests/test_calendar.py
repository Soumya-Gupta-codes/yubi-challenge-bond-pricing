"""Tests for business-day calendars and adjustment rules."""

from datetime import date

import pytest

from bondengine.calendar import BusinessCalendar, end_of_month_date, get_calendar, is_end_of_month
from bondengine.models import BusinessDayConvention, CalendarError


def test_adjustment_conventions_on_weekends_and_month_end() -> None:
    cal = BusinessCalendar.weekend_only(extra_holidays={date(2025, 1, 1)})
    # 2025-05-31 is Saturday; Following crosses into June (Mon 2025-06-02)
    sat_month_end = date(2025, 5, 31)
    assert cal.adjust(sat_month_end, BusinessDayConvention.UNADJUSTED) == date(2025, 5, 31)
    assert cal.adjust(sat_month_end, BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    assert cal.adjust(sat_month_end, BusinessDayConvention.PRECEDING) == date(2025, 5, 30)
    assert cal.adjust(sat_month_end, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)

    # 2025-01-01 is Wednesday holiday
    assert cal.adjust(date(2025, 1, 1), BusinessDayConvention.FOLLOWING) == date(2025, 1, 2)
    assert cal.adjust(date(2025, 1, 1), BusinessDayConvention.PRECEDING) == date(2024, 12, 31)


def test_india_nse_calendar_and_eom_helpers() -> None:
    nse = get_calendar("INDIA_NSE", extra_holidays={date(2026, 1, 27)})
    assert not nse.is_business_day(date(2026, 1, 26))  # Republic Day
    assert not nse.is_business_day(date(2026, 8, 15))  # Independence Day
    assert not nse.is_business_day(date(2026, 1, 27))  # Custom holiday
    assert nse.adjust(date(2026, 1, 26), BusinessDayConvention.FOLLOWING) == date(2026, 1, 28)

    assert is_end_of_month(date(2024, 2, 29))
    assert not is_end_of_month(date(2024, 2, 28))
    assert end_of_month_date(date(2024, 2, 10)) == date(2024, 2, 29)
    assert nse.last_business_day_of_month(date(2025, 5, 1)) == date(2025, 5, 30)
    assert nse.business_days_between(date(2026, 1, 23), date(2026, 1, 29)) == 2  # Fri 23, Wed 28

    with pytest.raises(CalendarError):
        get_calendar("MARS_EXCHANGE")
