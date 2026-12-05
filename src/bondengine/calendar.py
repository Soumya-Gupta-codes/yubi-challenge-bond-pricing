"""Business-day calendars and fixed-income date adjustment conventions."""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass, field
from datetime import date, timedelta

from bondengine.models import BusinessDayConvention, CalendarError

_WEEKEND_DAYS: frozenset[int] = frozenset({5, 6})  # Saturday=5, Sunday=6

# Fixed national public holidays in India (applicable across NSE/RBI markets).
# Lunar/variable holidays can be passed via `extra_holidays` per year.
INDIA_FIXED_HOLIDAYS: tuple[tuple[int, int], ...] = (
    (1, 26),  # Republic Day
    (5, 1),  # Maharashtra Day
    (8, 15),  # Independence Day
    (10, 2),  # Gandhi Jayanti
    (12, 25),  # Christmas Day
)

# Representative NSE-style variable market holidays (2024-2026) for demonstration
# alongside user-configurable extra holidays.
INDIA_NSE_SAMPLE_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2024, 1, 22),
        date(2024, 3, 8),
        date(2024, 3, 25),
        date(2024, 3, 29),
        date(2024, 4, 11),
        date(2024, 4, 17),
        date(2024, 5, 20),
        date(2024, 6, 17),
        date(2024, 7, 17),
        date(2024, 11, 1),
        date(2024, 11, 15),
        date(2025, 2, 26),
        date(2025, 3, 14),
        date(2025, 3, 31),
        date(2025, 4, 10),
        date(2025, 4, 14),
        date(2025, 4, 18),
        date(2025, 8, 27),
        date(2025, 10, 21),
        date(2025, 10, 22),
        date(2025, 11, 5),
        date(2026, 3, 3),
        date(2026, 3, 26),
        date(2026, 3, 31),
        date(2026, 4, 3),
        date(2026, 4, 14),
        date(2026, 5, 28),
        date(2026, 6, 26),
        date(2026, 9, 14),
        date(2026, 10, 20),
        date(2026, 11, 10),
        date(2026, 11, 24),
    }
)


def is_end_of_month(dt: date) -> bool:
    """Return True if `dt` is the last calendar day of its month."""
    _, last_day = std_calendar.monthrange(dt.year, dt.month)
    return dt.day == last_day


def end_of_month_date(dt: date) -> date:
    """Return the last calendar day of `dt`'s month."""
    _, last_day = std_calendar.monthrange(dt.year, dt.month)
    return date(dt.year, dt.month, last_day)


@dataclass(frozen=True)
class BusinessCalendar:
    """Configurable business-day calendar with weekend and holiday rules."""

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekends: frozenset[int] = field(default_factory=lambda: _WEEKEND_DAYS)
    fixed_annual_holidays: tuple[tuple[int, int], ...] = ()

    def is_weekend(self, dt: date) -> bool:
        """Return True if `dt` falls on a configured weekend day."""
        return dt.weekday() in self.weekends

    def is_holiday(self, dt: date) -> bool:
        """Return True if `dt` is a holiday or weekend (not a business day)."""
        if self.is_weekend(dt):
            return True
        if (dt.month, dt.day) in self.fixed_annual_holidays:
            return True
        return dt in self.holidays

    def is_business_day(self, dt: date) -> bool:
        """Return True if `dt` is a business day."""
        return not self.is_holiday(dt)

    def adjust(self, dt: date, convention: BusinessDayConvention | str) -> date:
        """Adjust `dt` according to the specified business-day convention."""
        conv = BusinessDayConvention(convention)
        if conv == BusinessDayConvention.UNADJUSTED:
            return dt

        if conv == BusinessDayConvention.FOLLOWING:
            cur = dt
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if conv == BusinessDayConvention.PRECEDING:
            cur = dt
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = dt
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != dt.month:
                cur = dt
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise CalendarError(f"Unsupported business-day convention: {conv}")

    def last_business_day_of_month(self, dt: date) -> date:
        """Return the last business day in `dt`'s calendar month."""
        return self.adjust(end_of_month_date(dt), BusinessDayConvention.PRECEDING)

    def business_days_between(self, start: date, end: date) -> int:
        """Count business days in `[start, end)`."""
        if end <= start:
            return 0
        count = 0
        cur = start
        while cur < end:
            if self.is_business_day(cur):
                count += 1
            cur += timedelta(days=1)
        return count

    @classmethod
    def null(cls) -> BusinessCalendar:
        """Calendar where every calendar day is a business day."""
        return cls(name="NONE", weekends=frozenset(), holidays=frozenset())

    @classmethod
    def weekend_only(
        cls, extra_holidays: set[date] | frozenset[date] | None = None
    ) -> BusinessCalendar:
        """Standard Saturday/Sunday weekend calendar with optional custom holidays."""
        return cls(
            name="WEEKEND",
            holidays=frozenset(extra_holidays or ()),
            weekends=_WEEKEND_DAYS,
        )

    @classmethod
    def india_nse(
        cls,
        extra_holidays: set[date] | frozenset[date] | None = None,
        include_sample_holidays: bool = True,
    ) -> BusinessCalendar:
        """India/NSE-style calendar with Sat/Sun weekends, fixed national holidays, and custom dates."""
        hols = set(INDIA_NSE_SAMPLE_HOLIDAYS) if include_sample_holidays else set()
        if extra_holidays:
            hols.update(extra_holidays)
        return cls(
            name="INDIA_NSE",
            holidays=frozenset(hols),
            weekends=_WEEKEND_DAYS,
            fixed_annual_holidays=INDIA_FIXED_HOLIDAYS,
        )


def get_calendar(
    name: str = "NONE",
    extra_holidays: set[date] | frozenset[date] | None = None,
) -> BusinessCalendar:
    """Resolve a named calendar (`NONE`, `WEEKEND`, `INDIA_NSE`) with optional extra holidays."""
    key = name.strip().upper().replace("-", "_")
    if key in ("NONE", "NULL", "UNADJUSTED"):
        if extra_holidays:
            return BusinessCalendar(
                name="CUSTOM",
                holidays=frozenset(extra_holidays),
                weekends=_WEEKEND_DAYS,
            )
        return BusinessCalendar.null()
    if key in ("WEEKEND", "TARGET", "STANDARD"):
        return BusinessCalendar.weekend_only(extra_holidays=extra_holidays)
    if key in ("INDIA_NSE", "NSE", "INDIA", "INR"):
        return BusinessCalendar.india_nse(extra_holidays=extra_holidays)
    raise CalendarError(f"Unknown calendar {name!r}; expected one of NONE, WEEKEND, INDIA_NSE")
