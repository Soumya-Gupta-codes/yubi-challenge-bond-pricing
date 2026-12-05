"""Cash-flow schedule generator supporting stubs, EOM rules, holidays, and amortization."""

from __future__ import annotations

from datetime import date

from bondengine.calendar import BusinessCalendar, get_calendar, is_end_of_month
from bondengine.daycount import add_months, year_fraction
from bondengine.models import (
    Bond,
    BusinessDayConvention,
    CashFlow,
    DayCountConvention,
    Frequency,
    ScheduleError,
    StubRule,
)


def _generate_unadjusted_dates(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    end_of_month: bool,
    stub_rule: StubRule,
    first_coupon_date: date | None,
    last_coupon_date: date | None,
) -> tuple[list[date], bool, bool]:
    """Return `(unadjusted_dates, has_front_stub, has_back_stub)`."""
    if frequency == Frequency.ZERO:
        return [issue_date, maturity_date], False, False

    months = 12 // int(frequency)

    # Explicit first and/or last coupon dates override stub stepping at the ends
    if first_coupon_date is not None or last_coupon_date is not None:
        anchor_start = first_coupon_date if first_coupon_date is not None else issue_date
        anchor_end = last_coupon_date if last_coupon_date is not None else maturity_date

        if anchor_start == anchor_end:
            dates = [issue_date]
            if anchor_start != issue_date and anchor_start != maturity_date:
                dates.append(anchor_start)
            dates.append(maturity_date)
            return dates, first_coupon_date is not None, last_coupon_date is not None

        # Step backward from anchor_end to anchor_start
        interior: list[date] = [anchor_end]
        k = 1
        eom_flag = end_of_month and is_end_of_month(anchor_end)
        while True:
            cand = add_months(anchor_end, -k * months, end_of_month=eom_flag)
            if cand <= anchor_start:
                break
            interior.append(cand)
            k += 1
        interior.append(anchor_start)
        interior.reverse()

        dates = []
        has_front_stub = False
        has_back_stub = False
        if issue_date < interior[0]:
            dates.append(issue_date)
            has_front_stub = True
        dates.extend(interior)
        if interior[-1] < maturity_date:
            dates.append(maturity_date)
            has_back_stub = True

        # Check if first/last explicit intervals differ from a regular period
        if first_coupon_date is not None and len(dates) >= 2:
            expected_prev = add_months(dates[1], -months, end_of_month=eom_flag)
            has_front_stub = dates[0] != expected_prev
        if last_coupon_date is not None and len(dates) >= 2:
            expected_next = add_months(dates[-2], months, end_of_month=eom_flag)
            has_back_stub = dates[-1] != expected_next

        return dates, has_front_stub, has_back_stub

    # Standard stub rules
    if stub_rule in (StubRule.SHORT_FIRST, StubRule.LONG_FIRST):
        dates = [maturity_date]
        k = 1
        eom_flag = end_of_month and is_end_of_month(maturity_date)
        while True:
            cand = add_months(maturity_date, -k * months, end_of_month=eom_flag)
            if cand <= issue_date:
                break
            dates.append(cand)
            k += 1
        dates.append(issue_date)
        dates.reverse()

        expected_start = add_months(dates[1], -months, end_of_month=eom_flag)
        has_front_stub = dates[0] != expected_start
        if stub_rule == StubRule.LONG_FIRST and has_front_stub and len(dates) > 2:
            # Merge short front stub with the first full period
            dates.pop(1)
        return dates, has_front_stub, False

    if stub_rule in (StubRule.SHORT_LAST, StubRule.LONG_LAST):
        dates = [issue_date]
        k = 1
        eom_flag = end_of_month and is_end_of_month(issue_date)
        while True:
            cand = add_months(issue_date, k * months, end_of_month=eom_flag)
            if cand >= maturity_date:
                break
            dates.append(cand)
            k += 1
        dates.append(maturity_date)

        expected_end = add_months(dates[-2], months, end_of_month=eom_flag)
        has_back_stub = dates[-1] != expected_end
        if stub_rule == StubRule.LONG_LAST and has_back_stub and len(dates) > 2:
            # Merge short back stub with the last full period
            dates.pop(-2)
        return dates, False, has_back_stub

    raise ScheduleError(f"Unsupported stub_rule: {stub_rule}")  # pragma: no cover


def generate_schedule(
    bond: Bond,
    calendar: BusinessCalendar | None = None,
) -> list[CashFlow]:
    """Generate the full deterministic cash-flow schedule for `bond`."""
    cal = calendar if calendar is not None else get_calendar(bond.calendar_name)
    bdc = bond.business_day_convention
    freq = bond.frequency

    unadj_dates, has_front_stub, has_back_stub = _generate_unadjusted_dates(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=freq,
        end_of_month=bond.end_of_month,
        stub_rule=bond.stub_rule,
        first_coupon_date=bond.first_coupon_date,
        last_coupon_date=bond.last_coupon_date,
    )

    # Adjust coupon/maturity payment dates (keep issue_date unadjusted as accrual origin)
    adj_dates: list[date] = [unadj_dates[0]]
    for raw_dt in unadj_dates[1:]:
        adj_dt = cal.adjust(raw_dt, bdc)
        if adj_dt <= adj_dates[-1]:
            # If business-day adjustment collapses a very short period into the prior date,
            # preserve monotonic schedule ordering when possible or keep maturity distinct.
            if raw_dt == unadj_dates[-1] and adj_dt <= adj_dates[-1]:
                adj_dt = raw_dt
            else:
                continue
        adj_dates.append(adj_dt)

    if len(adj_dates) < 2:
        raise ScheduleError("Schedule must contain at least issue and maturity dates")

    num_periods = len(adj_dates) - 1

    # Zero-coupon bond: single cash flow at maturity
    if freq == Frequency.ZERO:
        acc_start, acc_end = adj_dates[0], adj_dates[1]
        principal = bond.effective_redemption
        return [
            CashFlow(
                payment_date=acc_end,
                accrual_start=acc_start,
                accrual_end=acc_end,
                ref_start=acc_start,
                ref_end=acc_end,
                coupon_amount=0.0,
                principal_amount=principal,
                total_amount=principal,
                outstanding_principal=bond.face_value,
                accrual_factor=0.0,
            )
        ]

    months = 12 // int(freq)
    eom_flag = bond.end_of_month and is_end_of_month(unadj_dates[-1])

    # Map principal repayments across payment dates
    principals = [0.0] * num_periods
    if bond.equal_amortization:
        step_principal = bond.face_value / num_periods
        running = 0.0
        for idx in range(num_periods - 1):
            principals[idx] = step_principal
            running += step_principal
        principals[-1] = bond.face_value - running
    elif bond.amortization_schedule:
        amort_by_date: dict[date, float] = {}
        for ev in bond.amortization_schedule:
            ev_adj = cal.adjust(ev.payment_date, bdc)
            # Attach to earliest schedule payment_date >= ev_adj (or final maturity)
            target_idx = num_periods - 1
            for idx in range(num_periods):
                if adj_dates[idx + 1] >= ev_adj:
                    target_idx = idx
                    break
            target_dt = adj_dates[target_idx + 1]
            amort_by_date[target_dt] = amort_by_date.get(target_dt, 0.0) + ev.principal_amount

        scheduled_total = 0.0
        for idx in range(num_periods):
            amt = amort_by_date.get(adj_dates[idx + 1], 0.0)
            principals[idx] = amt
            scheduled_total += amt
        remaining_principal = max(0.0, bond.face_value - scheduled_total)
        if remaining_principal > 1e-12:
            principals[-1] += remaining_principal
    else:
        principals[-1] = bond.effective_redemption

    cash_flows: list[CashFlow] = []
    outstanding = float(bond.face_value)

    for idx in range(num_periods):
        acc_start = adj_dates[idx]
        acc_end = adj_dates[idx + 1]

        # Determine ICMA notional reference period for stubs vs regular periods
        if idx == 0 and has_front_stub:
            raw_ref_end = unadj_dates[1] if len(unadj_dates) > 1 else acc_end
            raw_ref_start = add_months(raw_ref_end, -months, end_of_month=eom_flag)
            ref_start = cal.adjust(raw_ref_start, bdc)
            ref_end = acc_end
        elif idx == num_periods - 1 and has_back_stub:
            raw_ref_start = unadj_dates[-2] if len(unadj_dates) > 1 else acc_start
            raw_ref_end = add_months(raw_ref_start, months, end_of_month=eom_flag)
            ref_start = acc_start
            ref_end = cal.adjust(raw_ref_end, bdc)
        else:
            ref_start = acc_start
            ref_end = acc_end

        if ref_end <= ref_start:
            ref_start, ref_end = acc_start, acc_end

        alpha = year_fraction(
            acc_start,
            acc_end,
            bond.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=int(freq),
        )
        coupon_amt = outstanding * bond.coupon_rate * alpha
        principal_amt = principals[idx]
        cash_flows.append(
            CashFlow(
                payment_date=acc_end,
                accrual_start=acc_start,
                accrual_end=acc_end,
                ref_start=ref_start,
                ref_end=ref_end,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=coupon_amt + principal_amt,
                outstanding_principal=outstanding,
                accrual_factor=alpha,
            )
        )
        outstanding = max(0.0, outstanding - principal_amt)

    return cash_flows


def build_schedule(
    issue_date: date,
    maturity_date: date,
    coupon_rate: float,
    frequency: Frequency | int | str = Frequency.SEMI_ANNUAL,
    face_value: float = 100.0,
    day_count: DayCountConvention | str = DayCountConvention.ACT_ACT_ICMA,
    calendar: BusinessCalendar | None = None,
    business_day_convention: BusinessDayConvention | str = BusinessDayConvention.UNADJUSTED,
    redemption_value: float | None = None,
    end_of_month: bool = False,
    stub_rule: StubRule | str = StubRule.SHORT_FIRST,
    first_coupon_date: date | None = None,
    last_coupon_date: date | None = None,
    equal_amortization: bool = False,
) -> list[CashFlow]:
    """Convenience functional entrypoint for schedule generation."""
    bond = Bond(
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=Frequency.from_any(frequency),
        face_value=face_value,
        redemption_value=redemption_value,
        day_count=DayCountConvention(day_count),
        business_day_convention=BusinessDayConvention(business_day_convention),
        calendar_name=calendar.name if calendar is not None else "NONE",
        end_of_month=end_of_month,
        stub_rule=StubRule(stub_rule),
        first_coupon_date=first_coupon_date,
        last_coupon_date=last_coupon_date,
        equal_amortization=equal_amortization,
    )
    return generate_schedule(bond, calendar=calendar)
