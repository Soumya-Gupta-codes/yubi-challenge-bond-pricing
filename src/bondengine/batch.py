"""Deterministic vectorized NumPy batch bond pricing and risk engine (100k–1M+ bonds)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondengine.calendar import BusinessCalendar, get_calendar
from bondengine.models import (
    BatchPricingResult,
    Bond,
    BusinessDayConvention,
    Compounding,
    DayCountConvention,
    InvalidInputError,
    MarketData,
    StubRule,
)
from bondengine.pricing import (
    accrued_interest,
    future_cash_flows_and_times,
    resolve_compounding_frequency,
)
from bondengine.schedule import generate_schedule

DC_TO_CODE: dict[DayCountConvention, int] = {
    DayCountConvention.THIRTY_360_US: 0,
    DayCountConvention.THIRTY_U_360: 1,
    DayCountConvention.THIRTY_E_360: 2,
    DayCountConvention.ACT_360: 3,
    DayCountConvention.ACT_365F: 4,
    DayCountConvention.ACT_ACT_ISDA: 5,
    DayCountConvention.ACT_ACT_ICMA: 6,
}

COMP_TO_CODE: dict[Compounding, int] = {
    Compounding.PERIODIC: 0,
    Compounding.ANNUAL: 1,
    Compounding.CONTINUOUS: 2,
}

_DAYS_IN_MONTH = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32)
_DAYS_BEFORE_MONTH = np.array(
    [0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int32
)

_DI400Y = 146097
_DI100Y = 36524
_DI4Y = 1461


def _is_leap_vec(year: NDArray[np.int32]) -> NDArray[np.bool_]:
    return ((year & 3) == 0) & (((year % 100) != 0) | ((year % 400) == 0))


def _days_in_month_vec(year: NDArray[np.int32], month: NDArray[np.int32]) -> NDArray[np.int32]:
    base = _DAYS_IN_MONTH[month]
    return base + ((month == 2) & _is_leap_vec(year))


def _ymd2ord_vec(
    year: NDArray[np.int32], month: NDArray[np.int32], day: NDArray[np.int32]
) -> NDArray[np.int32]:
    ym1 = year - 1
    db_year = ym1 * 365 + (ym1 // 4) - (ym1 // 100) + (ym1 // 400)
    leap_adj = (month > 2) & _is_leap_vec(year)
    return db_year + _DAYS_BEFORE_MONTH[month] + leap_adj + day


def _ord2ymd_vec(
    ordinals: NDArray[np.int32],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Vectorized exact proleptic Gregorian ordinal -> (year, month, day) conversion."""
    n = ordinals - 1
    n400, n = np.divmod(n, _DI400Y)
    year = n400 * 400 + 1
    n100, n = np.divmod(n, _DI100Y)
    n4, n = np.divmod(n, _DI4Y)
    n1, n = np.divmod(n, 365)
    year = year + n100 * 100 + n4 * 4 + n1

    edge = (n1 == 4) | (n100 == 4)
    year = np.where(edge, year - 1, year)

    leap = _is_leap_vec(year)
    est_month = np.clip((n + 50) >> 5, 1, 12)
    preceding = _DAYS_BEFORE_MONTH[est_month] + ((est_month > 2) & leap)
    est_month = np.where(preceding > n, est_month - 1, est_month)
    preceding = _DAYS_BEFORE_MONTH[est_month] + ((est_month > 2) & leap)

    rem_day = n - preceding + 1
    final_month = np.where(edge, 12, est_month)
    final_day = np.where(edge, 31, rem_day)
    return year.astype(np.int32), final_month.astype(np.int32), final_day.astype(np.int32)


def _add_months_vec(
    year: NDArray[np.int32],
    month: NDArray[np.int32],
    day: NDArray[np.int32],
    delta_months: NDArray[np.int32] | int,
    eom: NDArray[np.bool_],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    total = (year * 12 + (month - 1)) + delta_months
    ny, nm0 = np.divmod(total, 12)
    nm = nm0 + 1
    max_d = _days_in_month_vec(ny, nm)
    orig_max_d = _days_in_month_vec(year, month)
    snap_eom = eom & (day == orig_max_d)
    nd = np.where(snap_eom, max_d, np.minimum(day, max_d))
    return ny.astype(np.int32), nm.astype(np.int32), nd.astype(np.int32)


def _year_fraction_1d(
    y1: NDArray[np.int32],
    m1: NDArray[np.int32],
    d1: NDArray[np.int32],
    ord1: NDArray[np.int32],
    y2: NDArray[np.int32],
    m2: NDArray[np.int32],
    d2: NDArray[np.int32],
    ord2: NDArray[np.int32],
    dc_code: NDArray[np.int32],
    ref_ord1: NDArray[np.int32],
    ref_ord2: NDArray[np.int32],
    freq: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Vectorized 1D year-fraction slicing per active day-count convention (zero wasted work)."""
    out = np.zeros(ord1.shape, dtype=np.float64)
    active = ord2 > ord1
    if not np.any(active):
        return out

    # Code 0: 30/360 US/NASD
    idx = np.flatnonzero(active & (dc_code == 0))
    if len(idx):
        dd1 = np.where(d1[idx] == 31, 30, d1[idx])
        dd2 = d2[idx]
        dd2 = np.where((dd2 == 31) & (dd1 == 30), 30, dd2)
        out[idx] = (360.0 * (y2[idx] - y1[idx]) + 30.0 * (m2[idx] - m1[idx]) + (dd2 - dd1)) / 360.0

    # Code 1: 30U/360 (Feb EOM)
    idx = np.flatnonzero(active & (dc_code == 1))
    if len(idx):
        yy1, mm1, dd1 = y1[idx], m1[idx], d1[idx]
        yy2, mm2, dd2 = y2[idx], m2[idx], d2[idx]
        feb1 = (mm1 == 2) & (dd1 == _days_in_month_vec(yy1, mm1))
        feb2 = (mm2 == 2) & (dd2 == _days_in_month_vec(yy2, mm2))
        dd2 = np.where(feb1 & feb2, 30, dd2)
        dd1 = np.where(feb1 | (dd1 == 31), 30, dd1)
        dd2 = np.where((dd2 == 31) & (dd1 == 30), 30, dd2)
        out[idx] = (360.0 * (yy2 - yy1) + 30.0 * (mm2 - mm1) + (dd2 - dd1)) / 360.0

    # Code 2: 30E/360
    idx = np.flatnonzero(active & (dc_code == 2))
    if len(idx):
        dd1 = np.where(d1[idx] == 31, 30, d1[idx])
        dd2 = np.where(d2[idx] == 31, 30, d2[idx])
        out[idx] = (360.0 * (y2[idx] - y1[idx]) + 30.0 * (m2[idx] - m1[idx]) + (dd2 - dd1)) / 360.0

    # Code 3: ACT/360
    idx = np.flatnonzero(active & (dc_code == 3))
    if len(idx):
        out[idx] = (ord2[idx] - ord1[idx]) / 360.0

    # Code 4: ACT/365F
    idx = np.flatnonzero(active & (dc_code == 4))
    if len(idx):
        out[idx] = (ord2[idx] - ord1[idx]) / 365.0

    # Code 5: ACT/ACT_ISDA
    idx = np.flatnonzero(active & (dc_code == 5))
    if len(idx):
        yy1, yy2 = y1[idx], y2[idx]
        oo1, oo2 = ord1[idx], ord2[idx]
        diy1 = np.where(_is_leap_vec(yy1), 366.0, 365.0)
        same = yy1 == yy2
        vals = np.empty(len(idx), dtype=np.float64)
        vals[same] = (oo2[same] - oo1[same]) / diy1[same]
        diff = ~same
        if np.any(diff):
            dy1, dy2 = yy1[diff], yy2[diff]
            do1, do2 = oo1[diff], oo2[diff]
            ones = np.ones_like(dy1)
            y1_end = _ymd2ord_vec(dy1 + 1, ones, ones)
            y2_start = _ymd2ord_vec(dy2, ones, ones)
            ddiy1 = diy1[diff]
            ddiy2 = np.where(_is_leap_vec(dy2), 366.0, 365.0)
            vals[diff] = (
                (y1_end - do1) / ddiy1
                + (dy2 - dy1 - 1).astype(np.float64)
                + (do2 - y2_start) / ddiy2
            )
        out[idx] = vals

    # Code 6: ACT/ACT_ICMA
    idx = np.flatnonzero(active & (dc_code == 6))
    if len(idx):
        denom = np.maximum(
            1.0, freq[idx].astype(np.float64) * np.maximum(1, ref_ord2[idx] - ref_ord1[idx])
        )
        out[idx] = (ord2[idx] - ord1[idx]) / denom

    return out


@dataclass(frozen=True)
class BatchBondInputs:
    """Contiguous NumPy array representation for high-throughput vectorized bond pricing."""

    issue_ordinals: NDArray[np.int32]
    maturity_ordinals: NDArray[np.int32]
    settlement_ordinals: NDArray[np.int32]
    coupon_rates: NDArray[np.float64]
    frequencies: NDArray[np.int32]
    face_values: NDArray[np.float64]
    redemption_values: NDArray[np.float64]
    yield_rates: NDArray[np.float64]
    day_count_codes: NDArray[np.int32]
    compounding_codes: NDArray[np.int32]
    compounding_frequencies: NDArray[np.int32]
    end_of_month: NDArray[np.bool_]

    def __post_init__(self) -> None:
        n = len(self.issue_ordinals)
        arrays = (
            self.maturity_ordinals,
            self.settlement_ordinals,
            self.coupon_rates,
            self.frequencies,
            self.face_values,
            self.redemption_values,
            self.yield_rates,
            self.day_count_codes,
            self.compounding_codes,
            self.compounding_frequencies,
            self.end_of_month,
        )
        if any(len(arr) != n for arr in arrays):
            raise InvalidInputError("All BatchBondInputs arrays must have identical length")
        if n > 0:
            if np.any(self.maturity_ordinals <= self.issue_ordinals):
                raise InvalidInputError("All bonds must have maturity_date > issue_date")
            if np.any(self.settlement_ordinals > self.maturity_ordinals):
                raise InvalidInputError("settlement_date cannot exceed maturity_date")
            if np.any(self.face_values <= 0.0):
                raise InvalidInputError("face_values must be strictly positive")

    @property
    def count(self) -> int:
        return int(len(self.issue_ordinals))


def _discount_2d(
    times_2d: NDArray[np.float64],
    mask_2d: NDArray[np.bool_],
    y_1d: NDArray[np.float64],
    cc_1d: NDArray[np.int32],
    cf_1d: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute 2D discount factors selectively by compounding convention."""
    df_2d = np.zeros_like(times_2d)
    c0 = cc_1d == 0
    if np.any(c0):
        base0 = (1.0 + y_1d[c0] / cf_1d[c0])[:, None]
        exp0 = -(cf_1d[c0][:, None] * times_2d[c0])
        df_2d[c0] = np.where(mask_2d[c0], base0**exp0, 0.0)
    c1 = cc_1d == 1
    if np.any(c1):
        base1 = (1.0 + y_1d[c1])[:, None]
        df_2d[c1] = np.where(mask_2d[c1], base1 ** (-times_2d[c1]), 0.0)
    c2 = cc_1d == 2
    if np.any(c2):
        df_2d[c2] = np.where(mask_2d[c2], np.exp(-(y_1d[c2][:, None] * times_2d[c2])), 0.0)
    return df_2d


def _price_chunk_arrays(
    issue_ord: NDArray[np.int32],
    mat_ord: NDArray[np.int32],
    settle_ord: NDArray[np.int32],
    coupon: NDArray[np.float64],
    freq: NDArray[np.int32],
    face: NDArray[np.float64],
    redemption: NDArray[np.float64],
    ytm: NDArray[np.float64],
    dc_code: NDArray[np.int32],
    comp_code: NDArray[np.int32],
    comp_freq: NDArray[np.int32],
    eom: NDArray[np.bool_],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Price a chunk slice using compressed 1D day-count evaluation and vectorized NumPy math."""
    n = len(issue_ord)
    dirty = np.zeros(n, dtype=np.float64)
    accrued = np.zeros(n, dtype=np.float64)
    mac_dur = np.zeros(n, dtype=np.float64)
    mod_dur = np.zeros(n, dtype=np.float64)
    convexity = np.zeros(n, dtype=np.float64)
    dv01 = np.zeros(n, dtype=np.float64)

    is_zero = freq == 0
    is_cpn = ~is_zero

    # --- 1. Zero-coupon bonds ---
    if np.any(is_zero):
        idx_z = np.flatnonzero(is_zero & (mat_ord > settle_ord))
        if len(idx_z):
            s_a = settle_ord[idx_z]
            m_a = mat_ord[idx_z]
            sy, sm, sd = _ord2ymd_vec(s_a)
            my, mm, md_arr = _ord2ymd_vec(m_a)
            dc_z = np.where(dc_code[idx_z] == 6, 5, dc_code[idx_z])
            t_z = _year_fraction_1d(
                sy, sm, sd, s_a, my, mm, md_arr, m_a, dc_z, s_a, m_a, np.ones_like(dc_z)
            )
            y_z = ytm[idx_z]
            cc_z = comp_code[idx_z]
            cf_z = comp_freq[idx_z].astype(np.float64)
            df_z = np.empty(len(idx_z), dtype=np.float64)
            m0, m1, m2 = cc_z == 0, cc_z == 1, cc_z == 2
            if np.any(m0):
                df_z[m0] = (1.0 + y_z[m0] / cf_z[m0]) ** (-cf_z[m0] * t_z[m0])
            if np.any(m1):
                df_z[m1] = (1.0 + y_z[m1]) ** (-t_z[m1])
            if np.any(m2):
                df_z[m2] = np.exp(-y_z[m2] * t_z[m2])

            pv_z = redemption[idx_z] * df_z
            dirty[idx_z] = pv_z
            mac_dur[idx_z] = t_z
            base_z = np.where(m2, 1.0, np.where(m1, 1.0 + y_z, 1.0 + y_z / cf_z))
            mod_dur[idx_z] = t_z / base_z
            conv_num = np.where(
                m2,
                t_z * t_z,
                np.where(m1, t_z * (t_z + 1.0), t_z * (t_z + 1.0 / cf_z)),
            )
            convexity[idx_z] = conv_num / (base_z * base_z)
            dv01[idx_z] = pv_z * mod_dur[idx_z] * 1e-4

    # --- 2. Coupon-bearing schedules ---
    if np.any(is_cpn):
        idx_c = np.flatnonzero(is_cpn & (mat_ord > settle_ord))
        if len(idx_c):
            iss_c = issue_ord[idx_c]
            mat_c = mat_ord[idx_c]
            set_c = settle_ord[idx_c]
            cpn_c = coupon[idx_c]
            frq_c = freq[idx_c]
            fac_c = face[idx_c]
            red_c = redemption[idx_c]
            y_c = ytm[idx_c]
            dc_c = dc_code[idx_c]
            cc_c = comp_code[idx_c]
            cf_c = comp_freq[idx_c].astype(np.float64)
            eom_c = eom[idx_c]

            months_step = (12 // frq_c).astype(np.int32)
            max_rem_years = float(np.max((mat_c - iss_c) / 365.0))
            max_freq = int(np.max(frq_c))
            max_periods = int(np.ceil(max_rem_years * max_freq)) + 2

            iy, im, iday = _ord2ymd_vec(iss_c)
            my, mm, mday = _ord2ymd_vec(mat_c)
            sy, sm, sday = _ord2ymd_vec(set_c)

            k_grid = np.arange(0, max_periods + 1, dtype=np.int32)[None, :]
            deltas = -(k_grid * months_step[:, None])
            eom_mat = eom_c & (mday == _days_in_month_vec(my, mm))
            gy, gm, gd = _add_months_vec(
                my[:, None], mm[:, None], mday[:, None], deltas, eom_mat[:, None]
            )
            g_ord = _ymd2ord_vec(gy, gm, gd)

            iss_2d = iss_c[:, None]
            first_past = np.argmax(g_ord <= iss_2d, axis=1)

            rev_ord = g_ord[:, ::-1].copy()
            rev_y = gy[:, ::-1].copy()
            rev_m = gm[:, ::-1].copy()
            rev_d = gd[:, ::-1].copy()

            start_col = max_periods - first_past
            col_idx = np.arange(max_periods + 1, dtype=np.int32)[None, :]
            at_or_before = col_idx <= start_col[:, None]

            rev_ord = np.where(at_or_before, iss_2d, rev_ord)
            rev_y = np.where(at_or_before, iy[:, None], rev_y)
            rev_m = np.where(at_or_before, im[:, None], rev_m)
            rev_d = np.where(at_or_before, iday[:, None], rev_d)

            p_start_ord = rev_ord[:, :-1]
            p_end_ord = rev_ord[:, 1:]
            p_sy, p_sm, p_sd = rev_y[:, :-1], rev_m[:, :-1], rev_d[:, :-1]
            p_ey, p_em, p_ed = rev_y[:, 1:], rev_m[:, 1:], rev_d[:, 1:]

            set_2d = set_c[:, None]
            valid_period = p_end_ord > p_start_ord
            is_future = valid_period & (p_end_ord > set_2d)

            # Reference periods for ICMA (front stub detection)
            is_front_stub = (col_idx[:, :-1] == start_col[:, None]) & valid_period
            ref_sy, ref_sm, ref_sd = _add_months_vec(
                p_ey, p_em, p_ed, -months_step[:, None], eom_mat[:, None]
            )
            notional_ref_start = _ymd2ord_vec(ref_sy, ref_sm, ref_sd)
            ref_ord1 = np.where(
                is_front_stub & (p_start_ord != notional_ref_start), notional_ref_start, p_start_ord
            )
            ref_ord2 = p_end_ord

            dc_2d = np.broadcast_to(dc_c[:, None], p_start_ord.shape)
            frq_2d = np.broadcast_to(frq_c[:, None], p_start_ord.shape)

            # --- Accrued interest: evaluate ONLY on the 1D active settlement period per bond ---
            in_period = valid_period & (p_start_ord <= set_2d) & (set_2d < p_end_ord)
            has_acc_period = np.any(in_period, axis=1)
            if np.any(has_acc_period):
                ap_rows = np.flatnonzero(has_acc_period)
                ap_cols = np.argmax(in_period[ap_rows], axis=1)
                s_ap = set_c[ap_rows]
                p_s_ap = p_start_ord[ap_rows, ap_cols]
                need_acc = s_ap > p_s_ap
                if np.any(need_acc):
                    r_acc = ap_rows[need_acc]
                    c_acc = ap_cols[need_acc]
                    acc_alpha = _year_fraction_1d(
                        p_sy[r_acc, c_acc],
                        p_sm[r_acc, c_acc],
                        p_sd[r_acc, c_acc],
                        p_start_ord[r_acc, c_acc],
                        sy[r_acc],
                        sm[r_acc],
                        sday[r_acc],
                        set_c[r_acc],
                        dc_c[r_acc],
                        ref_ord1[r_acc, c_acc],
                        ref_ord2[r_acc, c_acc],
                        frq_c[r_acc],
                    )
                    accrued[idx_c[r_acc]] = fac_c[r_acc] * cpn_c[r_acc] * acc_alpha

            # --- Future cash flows: compress 2D future cells to 1D for year_fraction ---
            fut_rows, fut_cols = np.nonzero(is_future)
            alpha_fut = _year_fraction_1d(
                p_sy[fut_rows, fut_cols],
                p_sm[fut_rows, fut_cols],
                p_sd[fut_rows, fut_cols],
                p_start_ord[fut_rows, fut_cols],
                p_ey[fut_rows, fut_cols],
                p_em[fut_rows, fut_cols],
                p_ed[fut_rows, fut_cols],
                p_end_ord[fut_rows, fut_cols],
                dc_2d[fut_rows, fut_cols],
                ref_ord1[fut_rows, fut_cols],
                ref_ord2[fut_rows, fut_cols],
                frq_2d[fut_rows, fut_cols],
            )
            cf_2d = np.zeros(p_start_ord.shape, dtype=np.float64)
            cf_2d[fut_rows, fut_cols] = fac_c[fut_rows] * cpn_c[fut_rows] * alpha_fut
            cf_2d[:, -1] += red_c

            first_fut_col = np.argmax(is_future, axis=1)
            is_first_fut = fut_cols == first_fut_col[fut_rows]
            dt_sy = np.where(is_first_fut, sy[fut_rows], p_sy[fut_rows, fut_cols])
            dt_sm = np.where(is_first_fut, sm[fut_rows], p_sm[fut_rows, fut_cols])
            dt_sd = np.where(is_first_fut, sday[fut_rows], p_sd[fut_rows, fut_cols])
            dt_sord = np.where(is_first_fut, set_c[fut_rows], p_start_ord[fut_rows, fut_cols])

            dt_fut = _year_fraction_1d(
                dt_sy,
                dt_sm,
                dt_sd,
                dt_sord,
                p_ey[fut_rows, fut_cols],
                p_em[fut_rows, fut_cols],
                p_ed[fut_rows, fut_cols],
                p_end_ord[fut_rows, fut_cols],
                dc_2d[fut_rows, fut_cols],
                ref_ord1[fut_rows, fut_cols],
                ref_ord2[fut_rows, fut_cols],
                frq_2d[fut_rows, fut_cols],
            )
            dt_2d = np.zeros(p_start_ord.shape, dtype=np.float64)
            dt_2d[fut_rows, fut_cols] = dt_fut
            times_2d = np.cumsum(dt_2d, axis=1)

            df_2d = _discount_2d(times_2d, is_future, y_c, cc_c, cf_c)
            pv_2d = cf_2d * df_2d
            dirty_c = np.sum(pv_2d, axis=1)
            mac_c = np.sum(times_2d * pv_2d, axis=1) / dirty_c

            base_c = np.where(cc_c == 2, 1.0, np.where(cc_c == 1, 1.0 + y_c, 1.0 + y_c / cf_c))
            mod_c = mac_c / base_c
            conv_terms = np.where(
                cc_c[:, None] == 2,
                (times_2d * times_2d) * pv_2d,
                np.where(
                    cc_c[:, None] == 1,
                    times_2d * (times_2d + 1.0) * pv_2d,
                    times_2d * (times_2d + 1.0 / cf_c[:, None]) * pv_2d,
                ),
            )
            conv_c = np.sum(conv_terms, axis=1) / (dirty_c * base_c * base_c)
            dv01_c = dirty_c * mod_c * 1e-4

            dirty[idx_c] = dirty_c
            mac_dur[idx_c] = mac_c
            mod_dur[idx_c] = mod_c
            convexity[idx_c] = conv_c
            dv01[idx_c] = dv01_c

    clean = dirty - accrued
    return dirty, clean, accrued, mac_dur, mod_dur, convexity, dv01


def price_batch_arrays(
    inputs: BatchBondInputs,
    chunk_size: int = 25_000,
) -> dict[str, NDArray[np.float64]]:
    """Vectorized NumPy pricing and risk computation over `BatchBondInputs` in bounded memory."""
    n = inputs.count
    dirty_all = np.empty(n, dtype=np.float64)
    clean_all = np.empty(n, dtype=np.float64)
    accrued_all = np.empty(n, dtype=np.float64)
    mac_all = np.empty(n, dtype=np.float64)
    mod_all = np.empty(n, dtype=np.float64)
    conv_all = np.empty(n, dtype=np.float64)
    dv01_all = np.empty(n, dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        d, c, a, mac, mod, conv, dv = _price_chunk_arrays(
            inputs.issue_ordinals[start:end],
            inputs.maturity_ordinals[start:end],
            inputs.settlement_ordinals[start:end],
            inputs.coupon_rates[start:end],
            inputs.frequencies[start:end],
            inputs.face_values[start:end],
            inputs.redemption_values[start:end],
            inputs.yield_rates[start:end],
            inputs.day_count_codes[start:end],
            inputs.compounding_codes[start:end],
            inputs.compounding_frequencies[start:end],
            inputs.end_of_month[start:end],
        )
        dirty_all[start:end] = d
        clean_all[start:end] = c
        accrued_all[start:end] = a
        mac_all[start:end] = mac
        mod_all[start:end] = mod
        conv_all[start:end] = conv
        dv01_all[start:end] = dv

    return {
        "dirty_prices": dirty_all,
        "clean_prices": clean_all,
        "accrued_interests": accrued_all,
        "macaulay_durations": mac_all,
        "modified_durations": mod_all,
        "convexities": conv_all,
        "dv01s": dv01_all,
    }


def _is_vectorizable_bond(bond: Bond) -> bool:
    return (
        bond.business_day_convention == BusinessDayConvention.UNADJUSTED
        and bond.calendar_name.upper() in ("NONE", "NULL", "UNADJUSTED")
        and bond.stub_rule == StubRule.SHORT_FIRST
        and bond.first_coupon_date is None
        and bond.last_coupon_date is None
        and not bond.equal_amortization
        and len(bond.amortization_schedule) == 0
    )


def price_batch(
    bonds: Sequence[Bond],
    market_data_list: Sequence[MarketData],
    calendars: Sequence[BusinessCalendar | None] | None = None,
    chunk_size: int = 25_000,
) -> BatchPricingResult:
    """Deterministic batch pricing API matching scalar outputs within <= 1e-12."""
    if len(bonds) != len(market_data_list):
        raise InvalidInputError("bonds and market_data_list must have equal length")
    n = len(bonds)
    if n == 0:
        return BatchPricingResult(
            count=0,
            dirty_prices=[],
            clean_prices=[],
            accrued_interests=[],
            macaulay_durations=[],
            modified_durations=[],
            convexities=[],
            dv01s=[],
        )

    dirty_out = np.zeros(n, dtype=np.float64)
    clean_out = np.zeros(n, dtype=np.float64)
    acc_out = np.zeros(n, dtype=np.float64)
    mac_out = np.zeros(n, dtype=np.float64)
    mod_out = np.zeros(n, dtype=np.float64)
    conv_out = np.zeros(n, dtype=np.float64)
    dv01_out = np.zeros(n, dtype=np.float64)

    vec_indices: list[int] = []
    custom_indices: list[int] = []

    for i, (bond, md) in enumerate(zip(bonds, market_data_list, strict=True)):
        if md.yield_rate is None:
            raise InvalidInputError(
                f"MarketData at index {i} must supply yield_rate for batch pricing"
            )
        if md.settlement_date > bond.maturity_date:
            raise InvalidInputError(f"settlement_date exceeds maturity_date at index {i}")
        if _is_vectorizable_bond(bond) and (calendars is None or calendars[i] is None):
            vec_indices.append(i)
        else:
            custom_indices.append(i)

    if vec_indices:
        k = len(vec_indices)
        iss = np.empty(k, dtype=np.int32)
        mat = np.empty(k, dtype=np.int32)
        settle = np.empty(k, dtype=np.int32)
        cpn = np.empty(k, dtype=np.float64)
        frq = np.empty(k, dtype=np.int32)
        fac = np.empty(k, dtype=np.float64)
        red = np.empty(k, dtype=np.float64)
        ytm = np.empty(k, dtype=np.float64)
        dcc = np.empty(k, dtype=np.int32)
        cc = np.empty(k, dtype=np.int32)
        cf_f = np.empty(k, dtype=np.int32)
        eom = np.empty(k, dtype=np.bool_)

        for pos, orig_i in enumerate(vec_indices):
            b = bonds[orig_i]
            m = market_data_list[orig_i]
            iss[pos] = b.issue_date.toordinal()
            mat[pos] = b.maturity_date.toordinal()
            settle[pos] = m.settlement_date.toordinal()
            cpn[pos] = b.coupon_rate
            frq[pos] = int(b.frequency)
            fac[pos] = b.face_value
            red[pos] = b.effective_redemption
            ytm[pos] = float(m.yield_rate or 0.0)
            dcc[pos] = DC_TO_CODE[b.day_count]
            cc[pos] = COMP_TO_CODE[m.compounding]
            cf_f[pos] = resolve_compounding_frequency(b, m)
            eom[pos] = b.end_of_month

        arr_res = price_batch_arrays(
            BatchBondInputs(
                issue_ordinals=iss,
                maturity_ordinals=mat,
                settlement_ordinals=settle,
                coupon_rates=cpn,
                frequencies=frq,
                face_values=fac,
                redemption_values=red,
                yield_rates=ytm,
                day_count_codes=dcc,
                compounding_codes=cc,
                compounding_frequencies=cf_f,
                end_of_month=eom,
            ),
            chunk_size=chunk_size,
        )
        idx_arr = np.array(vec_indices, dtype=np.intp)
        dirty_out[idx_arr] = arr_res["dirty_prices"]
        clean_out[idx_arr] = arr_res["clean_prices"]
        acc_out[idx_arr] = arr_res["accrued_interests"]
        mac_out[idx_arr] = arr_res["macaulay_durations"]
        mod_out[idx_arr] = arr_res["modified_durations"]
        conv_out[idx_arr] = arr_res["convexities"]
        dv01_out[idx_arr] = arr_res["dv01s"]

    if custom_indices:
        cf_lists: list[list[float]] = []
        time_lists: list[list[float]] = []
        acc_list: list[float] = []
        y_list: list[float] = []
        cc_list: list[int] = []
        cf_f_list: list[int] = []
        max_len = 0

        for orig_i in custom_indices:
            b = bonds[orig_i]
            m = market_data_list[orig_i]
            cal = (
                calendars[orig_i]
                if (calendars is not None and calendars[orig_i] is not None)
                else get_calendar(b.calendar_name)
            )
            sched = generate_schedule(b, calendar=cal)
            fut, times = future_cash_flows_and_times(
                b, m.settlement_date, schedule=sched, calendar=cal
            )
            acc = accrued_interest(b, m.settlement_date, schedule=sched, calendar=cal)
            amts = [cf.total_amount for cf in fut]
            max_len = max(max_len, len(amts))
            cf_lists.append(amts)
            time_lists.append(times)
            acc_list.append(acc)
            y_list.append(float(m.yield_rate or 0.0))
            cc_list.append(COMP_TO_CODE[m.compounding])
            cf_f_list.append(resolve_compounding_frequency(b, m))

        m_cnt = len(custom_indices)
        if max_len > 0:
            cf_mat = np.zeros((m_cnt, max_len), dtype=np.float64)
            t_mat = np.zeros((m_cnt, max_len), dtype=np.float64)
            mask_mat = np.zeros((m_cnt, max_len), dtype=np.bool_)
            for r, (amts, tms) in enumerate(zip(cf_lists, time_lists, strict=True)):
                if amts:
                    cf_mat[r, : len(amts)] = amts
                    t_mat[r, : len(tms)] = tms
                    mask_mat[r, : len(amts)] = True

            y_arr = np.array(y_list, dtype=np.float64)
            cc_arr = np.array(cc_list, dtype=np.int32)
            cf_f_arr = np.array(cf_f_list, dtype=np.float64)

            df_mat = _discount_2d(t_mat, mask_mat, y_arr, cc_arr, cf_f_arr)
            pv_mat = cf_mat * df_mat
            d_c = np.sum(pv_mat, axis=1)
            a_c = np.array(acc_list, dtype=np.float64)
            safe_d = np.where(d_c > 0.0, d_c, 1.0)
            mac_c = np.where(d_c > 0.0, np.sum(t_mat * pv_mat, axis=1) / safe_d, 0.0)
            base_c = np.where(
                cc_arr == 2,
                1.0,
                np.where(cc_arr == 1, 1.0 + y_arr, 1.0 + y_arr / cf_f_arr),
            )
            mod_c = mac_c / base_c
            conv_terms = np.where(
                cc_arr[:, None] == 2,
                (t_mat * t_mat) * pv_mat,
                np.where(
                    cc_arr[:, None] == 1,
                    t_mat * (t_mat + 1.0) * pv_mat,
                    t_mat * (t_mat + 1.0 / cf_f_arr[:, None]) * pv_mat,
                ),
            )
            conv_c = np.where(
                d_c > 0.0, np.sum(conv_terms, axis=1) / (safe_d * base_c * base_c), 0.0
            )
            dv01_c = d_c * mod_c * 1e-4

            idx_c_arr = np.array(custom_indices, dtype=np.intp)
            dirty_out[idx_c_arr] = d_c
            clean_out[idx_c_arr] = d_c - a_c
            acc_out[idx_c_arr] = a_c
            mac_out[idx_c_arr] = mac_c
            mod_out[idx_c_arr] = mod_c
            conv_out[idx_c_arr] = conv_c
            dv01_out[idx_c_arr] = dv01_c

    return BatchPricingResult(
        count=n,
        dirty_prices=dirty_out.tolist(),
        clean_prices=clean_out.tolist(),
        accrued_interests=acc_out.tolist(),
        macaulay_durations=mac_out.tolist(),
        modified_durations=mod_out.tolist(),
        convexities=conv_out.tolist(),
        dv01s=dv01_out.tolist(),
    )


def generate_synthetic_batch_inputs(
    n: int,
    seed: int = 42,
    settlement: date = date(2025, 4, 15),
) -> BatchBondInputs:
    """Generate `n` deterministic valid synthetic bonds for benchmarking and stress testing."""
    rng = np.random.default_rng(seed)
    settle_ord = settlement.toordinal()

    issue_offsets = rng.integers(180, 1825, size=n, dtype=np.int32)
    mat_offsets = rng.integers(365, 365 * 25, size=n, dtype=np.int32)
    issue_ords = (settle_ord - issue_offsets).astype(np.int32)
    mat_ords = (settle_ord + mat_offsets).astype(np.int32)
    settle_ords = np.full(n, settle_ord, dtype=np.int32)

    freq_choices = np.array([1, 2, 4], dtype=np.int32)
    frequencies = freq_choices[rng.integers(0, len(freq_choices), size=n)]
    dc_choices = np.array([0, 2, 3, 4, 5, 6], dtype=np.int32)
    day_counts = dc_choices[rng.integers(0, len(dc_choices), size=n)]

    coupon_rates = np.round(rng.uniform(0.02, 0.09, size=n), 4)
    yield_rates = np.round(rng.uniform(0.015, 0.11, size=n), 4)
    face_values = np.full(n, 100.0, dtype=np.float64)
    redemption_values = np.full(n, 100.0, dtype=np.float64)
    compounding_codes = np.zeros(n, dtype=np.int32)
    comp_freqs = np.where(frequencies == 0, 2, frequencies).astype(np.int32)
    eom = np.zeros(n, dtype=np.bool_)

    return BatchBondInputs(
        issue_ordinals=issue_ords,
        maturity_ordinals=mat_ords,
        settlement_ordinals=settle_ords,
        coupon_rates=coupon_rates,
        frequencies=frequencies,
        face_values=face_values,
        redemption_values=redemption_values,
        yield_rates=yield_rates,
        day_count_codes=day_counts,
        compounding_codes=compounding_codes,
        compounding_frequencies=comp_freqs,
        end_of_month=eom,
    )
