"""Expected financing-fee cash flows for a fixed external exposure.

The horizon limits prospective fee savings. A false report's eventual fine
remains a liability beyond that horizon. Quotes observed on day t can first
affect a contract repriced on day t + 1; audits follow that day's trading.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .config import TRADING_DAYS_PER_YEAR

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@lru_cache(maxsize=256)
def _calendar_schedule(
    day_mod_reprice: int,
    day_mod_period: int,
    horizon_days: int,
    repricing_interval: int,
    period_days: int,
    implementation_delay: int,
    disclosure_delay: int,
) -> tuple[IntArray, IntArray, BoolArray, BoolArray, int, IntArray, IntArray, IntArray]:
    """Calendar offsets invariant to shifts by multiples of lcm(repricing_interval, period_days)."""
    times = np.arange(1, horizon_days + 1, dtype=np.int64)
    rel_quoted = ((day_mod_reprice + times) // repricing_interval) * repricing_interval - day_mod_reprice - 1
    real_visible = rel_quoted >= max(1, implementation_delay)
    wash_visible = rel_quoted >= max(1, disclosure_delay)
    wash_offset = max(1, disclosure_delay)
    first_audit_offset = ((day_mod_period + wash_offset + period_days - 1) // period_days) * period_days - day_mod_period
    # A quote precedes the audit on its own day, so only earlier audits
    # remove the signal used at a contract's most recent repricing.
    audits = np.maximum(0, (rel_quoted - 1 - first_audit_offset) // period_days + 1)
    checks = np.maximum(0, (day_mod_period + rel_quoted - 1) // period_days)
    rel_latest_audit = ((day_mod_period + rel_quoted - 1) // period_days) * period_days - day_mod_period
    for arr in (times, rel_quoted, real_visible, wash_visible, audits, checks, rel_latest_audit):
        arr.flags.writeable = False
    return times, rel_quoted, real_visible, wash_visible, first_audit_offset, audits, checks, rel_latest_audit


@lru_cache(maxsize=256)
def _uniform_discount_bundle(
    rate0: float,
    col_bucket: int,
    day_mod_reprice: int,
    day_mod_period: int,
    horizon_days: int,
    repricing_interval: int,
    period_days: int,
    implementation_delay: int,
    disclosure_delay: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Cached 1D discount, masked discounts, 8-col BLAS tile, and bit-exact scalar real annuity."""
    times, _, real_visible, wash_visible, _, _, _, _ = _calendar_schedule(
        day_mod_reprice, day_mod_period, horizon_days, repricing_interval, period_days,
        implementation_delay, disclosure_delay,
    )
    disc_1d = np.exp(-times * rate0 / TRADING_DAYS_PER_YEAR)
    # Match exact OpenBLAS dgemv SIMD lane width (8-wide for N >= 8, exact N for N < 8).
    disc_tile = np.ascontiguousarray(np.broadcast_to(disc_1d[:, None], (horizon_days, col_bucket)))
    real_scalar = float((real_visible @ disc_tile)[0] / TRADING_DAYS_PER_YEAR)
    wash_disc = (wash_visible * disc_1d)[:, None]
    real_disc = (real_visible * disc_1d)[:, None]
    for arr in (disc_1d, disc_tile, wash_disc, real_disc):
        arr.flags.writeable = False
    return disc_1d, disc_tile, wash_disc, real_disc, real_scalar


@lru_cache(maxsize=256)
def _assured_pair_schedule(
    day_mod_reprice: int,
    day_mod_period: int,
    horizon_days: int,
    repricing_interval: int,
    period_days: int,
    implementation_delay: int,
    disclosure_delay: int,
) -> tuple[IntArray, IntArray, IntArray, IntArray, IntArray, IntArray, IntArray]:
    """Cached unique (visible, audits, checks) pair tables for exact 0-ULP assured signal factors."""
    _, rel_quoted, real_visible, wash_visible, _, audits, old_audits, _ = _calendar_schedule(
        day_mod_reprice, day_mod_period, horizon_days, repricing_interval, period_days,
        implementation_delay, disclosure_delay,
    )
    checks = np.where(wash_visible, (rel_quoted - disclosure_delay) // period_days + 1, 0)
    uniq_w, inv_w = np.unique(np.stack((wash_visible.astype(np.int64), audits, checks), axis=1), axis=0, return_inverse=True)
    uniq_o, inv_o = np.unique(np.stack((real_visible.astype(np.int64), old_audits, checks), axis=1), axis=0, return_inverse=True)
    for arr in (checks, uniq_w, inv_w, uniq_o, inv_o):
        arr.flags.writeable = False
    return checks, uniq_w[:, 0], uniq_w[:, 1], uniq_w[:, 2], inv_w, uniq_o, inv_o


@lru_cache(maxsize=512)
def _cached_uniform_scalar_signal(
    rate0: float,
    col_bucket: int,
    day_mod_reprice: int,
    day_mod_period: int,
    day_mod_report: int,
    horizon_days: int,
    repricing_interval: int,
    period_days: int,
    implementation_delay: int,
    disclosure_delay: int,
    audit_probability: float,
    transparency: float,
    publish_audit_results: bool,
    reporting_interval_days: int,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Exact bit-for-bit cached factors for uniform discount_rate and scalar audit_probability."""
    _, rel_quoted, real_visible, wash_visible, first_audit_offset, audits, checks, rel_latest_audit = _calendar_schedule(
        day_mod_reprice, day_mod_period, horizon_days, repricing_interval, period_days,
        implementation_delay, disclosure_delay,
    )
    disc_1d, disc_tile, _, _, real_s = _uniform_discount_bundle(
        rate0, col_bucket, day_mod_reprice, day_mod_period, horizon_days,
        repricing_interval, period_days, implementation_delay, disclosure_delay,
    )
    q = audit_probability
    if q == 0.0:
        fine_s = 0.0
    else:
        first_disc = float(np.exp(-rate0 * first_audit_offset / TRADING_DAYS_PER_YEAR))
        rep_disc = float(np.exp(-rate0 * period_days / TRADING_DAYS_PER_YEAR))
        fine_s = float(q * first_disc / (1.0 - (1.0 - q) * rep_disc))

    if reporting_interval_days != 1:
        signals = _periodic_report_signals(
            decision_day=day_mod_report, horizon_days=horizon_days, period_days=period_days,
            implementation_delay=implementation_delay, disclosure_delay=disclosure_delay,
            audit_probability=q, transparency=transparency,
            publish_audit_results=publish_audit_results, reporting_interval_days=reporting_interval_days,
            day_mod_period=day_mod_period,
        )
        quote_index = np.maximum(rel_quoted, 0)
        disc_col = disc_1d[:, None]
        pairs = tuple(np.sum(signals[quote_index, :, idx] * disc_col, axis=0) / TRADING_DAYS_PER_YEAR for idx in range(3))
        for arr in pairs:
            arr.flags.writeable = False
        return pairs[0], pairs[1], pairs[2], fine_s

    if not publish_audit_results:
        wash_s = float(((np.power(1.0 - q, audits) * wash_visible) @ disc_tile)[0] / TRADING_DAYS_PER_YEAR)
        old_s = float(((real_visible * np.power(1.0 - q, checks)) @ disc_tile)[0] / TRADING_DAYS_PER_YEAR)
        pairs = (
            np.array([real_s, real_s], dtype=np.float64),
            np.array([real_s - (1.0 - transparency) * old_s] * 2, dtype=np.float64),
            np.array([wash_s, wash_s], dtype=np.float64),
        )
        for arr in pairs:
            arr.flags.writeable = False
        return pairs[0], pairs[1], pairs[2], fine_s

    real_offset, wash_offset = max(1, implementation_delay), max(1, disclosure_delay)
    current = (rel_latest_audit == 0)[:, None]
    k_row = np.array([[0.0, 1.0]], dtype=np.float64)
    certificate = np.where((rel_latest_audit > 0)[:, None], q, np.where(current, k_row, 0.0))
    visible = real_visible[:, None]
    real_sig = visible * (1.0 - certificate) + certificate * (rel_latest_audit >= real_offset)[:, None]
    unverified_old = np.power(1.0 - q, checks)[:, None] * np.where(current, 1.0 - k_row, 1.0)
    disp_sig = real_sig - (1.0 - transparency) * visible * unverified_old
    wash_sig = wash_visible[:, None] * (np.power(1.0 - q, audits)[:, None] - certificate * (rel_latest_audit < wash_offset)[:, None])
    disc_col = disc_1d[:, None]
    pairs = tuple(np.sum(sig * disc_col, axis=0) / TRADING_DAYS_PER_YEAR for sig in (real_sig, disp_sig, wash_sig))
    for arr in pairs:
        arr.flags.writeable = False
    return pairs[0], pairs[1], pairs[2], fine_s


def _is_uniform_rate(rate: FloatArray) -> bool:
    return rate.size > 0 and bool(np.all(rate == rate[0]))


def _power_table(base: FloatArray, max_exp: int) -> FloatArray:
    """Compute ``base[None, :] ** np.arange(max_exp + 1)[:, None]`` with only ``max_exp + 1`` rows."""
    return np.power(base[None, :], np.arange(max_exp + 1, dtype=np.int64)[:, None])


def _real_annuity_vec(
    rate: FloatArray,
    *,
    uniform: bool,
    real_visible: BoolArray,
    rel_quoted: IntArray,
    implementation_delay: int,
    horizon_days: int,
    real_persistence: FloatArray | None,
    disc_tile: FloatArray | None,
    real_scalar: float | None,
    discount: FloatArray | None,
) -> FloatArray:
    """Bit-exact real-signal annuity for uniform or heterogeneous discount rates."""
    if real_persistence is None:
        if uniform:
            assert real_scalar is not None
            return np.full(rate.shape, real_scalar, dtype=np.float64)
        assert discount is not None
        return real_visible @ discount / TRADING_DAYS_PER_YEAR
    persistence = np.asarray(real_persistence, dtype=np.float64)
    if persistence.ndim != 1 or persistence.size < horizon_days + 1 or not np.isfinite(persistence).all():
        raise ValueError("real_persistence needs one finite value per day of the horizon")
    weights = real_visible * persistence[np.clip(rel_quoted - max(1, implementation_delay), 0, None)]
    if uniform:
        assert disc_tile is not None
        return np.full(rate.shape, float((weights @ disc_tile)[0] / TRADING_DAYS_PER_YEAR), dtype=np.float64)
    assert discount is not None
    return weights @ discount / TRADING_DAYS_PER_YEAR


def _fine_factor(
    rate: FloatArray,
    first_delay: int,
    period_days: int,
    later: float | FloatArray,
    first: float | FloatArray | None = None,
) -> FloatArray:
    first_discount = np.exp(-rate * first_delay / TRADING_DAYS_PER_YEAR)
    repeat_discount = np.exp(-rate * period_days / TRADING_DAYS_PER_YEAR)
    if first is None and np.ndim(later) == 0:
        q = float(later)
        return np.zeros_like(rate) if q == 0.0 else q * first_discount / (1.0 - (1.0 - q) * repeat_discount)
    later_arr = np.broadcast_to(np.asarray(later, dtype=np.float64), rate.shape)
    denominator = 1.0 - (1.0 - later_arr) * repeat_discount
    if first is None:
        return np.divide(later_arr * first_discount, denominator, out=np.zeros_like(rate), where=later_arr > 0)
    first_arr = np.broadcast_to(np.asarray(first, dtype=np.float64), rate.shape)
    later_fine = np.divide((1.0 - first_arr) * repeat_discount * later_arr, denominator,
                           out=np.zeros_like(rate), where=later_arr > 0)
    return first_discount * (first_arr + later_fine)


def financing_discount_factors(
    discount_rate: FloatArray, *, decision_day: int, horizon_days: int,
    repricing_interval: int, period_days: int, implementation_delay: int,
    disclosure_delay: int, audit_probability: float | FloatArray,
    first_audit_probability: float | FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return real/wash annuities and the expected discounted fine factor."""
    rate = np.asarray(discount_rate, dtype=np.float64)
    dmr, dmp = decision_day % repricing_interval, decision_day % period_days
    times, _, real_visible, wash_visible, first_audit_offset, audits, _, _ = _calendar_schedule(
        dmr, dmp, horizon_days, repricing_interval, period_days, implementation_delay, disclosure_delay,
    )
    uniform = _is_uniform_rate(rate)
    if first_audit_probability is not None or np.ndim(audit_probability):
        return _firm_rate_factors(
            rate, times=times, dmr=dmr, dmp=dmp, horizon_days=horizon_days,
            repricing_interval=repricing_interval, period_days=period_days,
            implementation_delay=implementation_delay, disclosure_delay=disclosure_delay,
            real_visible=real_visible, wash_visible=wash_visible, first_audit_offset=first_audit_offset,
            audits=audits, later=audit_probability, first=first_audit_probability, uniform=uniform,
        )
    q = float(audit_probability)
    if uniform:
        r_pair, _, w_pair, fine_s = _cached_uniform_scalar_signal(
            float(rate[0]), min(rate.size, 8), dmr, dmp, 0, horizon_days, repricing_interval, period_days,
            implementation_delay, disclosure_delay, q, 0.0, False, 1,
        )
        return (
            np.full(rate.shape, float(r_pair[0]), dtype=np.float64),
            np.full(rate.shape, float(w_pair[0]), dtype=np.float64),
            np.full(rate.shape, fine_s, dtype=np.float64),
        )
    discount = np.exp(-times[:, None] * rate[None, :] / TRADING_DAYS_PER_YEAR)
    real = real_visible @ discount / TRADING_DAYS_PER_YEAR
    wash = (np.power(1.0 - q, audits) * wash_visible) @ discount / TRADING_DAYS_PER_YEAR
    return real, wash, _fine_factor(rate, first_audit_offset, period_days, q)


def _firm_rate_factors(
    rate: FloatArray, *, times: IntArray, dmr: int, dmp: int, horizon_days: int,
    repricing_interval: int, period_days: int, implementation_delay: int, disclosure_delay: int,
    real_visible: BoolArray, wash_visible: BoolArray, first_audit_offset: int, audits: IntArray,
    later: float | FloatArray, first: float | FloatArray | None, uniform: bool,
    pow_table: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The factors of ``financing_discount_factors`` with audit probabilities that differ by firm."""
    later_arr = np.broadcast_to(np.asarray(later, dtype=np.float64), rate.shape)
    fine = _fine_factor(rate, first_audit_offset, period_days, later_arr, first)
    max_a = int(audits.max()) if audits.size else 0
    if pow_table is None or pow_table.shape[0] <= max_a:
        pow_table = _power_table(1.0 - later_arr, max_a)
    if first is None:
        survival = pow_table[audits]
    elif max_a > 0:
        first_arr = np.broadcast_to(np.asarray(first, dtype=np.float64), rate.shape)
        shifted = np.empty((max_a + 1, rate.size), dtype=np.float64)
        shifted[0] = 1.0
        shifted[1:] = (1.0 - first_arr)[None, :] * pow_table[:max_a]
        survival = shifted[audits]
    else:
        survival = np.ones((audits.size, rate.size), dtype=np.float64)
    if uniform:
        _, _, wash_disc, _, real_s = _uniform_discount_bundle(
            float(rate[0]), min(rate.size, 8), dmr, dmp, horizon_days, repricing_interval, period_days,
            implementation_delay, disclosure_delay,
        )
        np.multiply(survival, wash_disc, out=survival)
        return np.full(rate.shape, real_s, dtype=np.float64), np.sum(survival, axis=0) / TRADING_DAYS_PER_YEAR, fine
    discount = np.exp(-times[:, None] * rate[None, :] / TRADING_DAYS_PER_YEAR)
    real = real_visible @ discount / TRADING_DAYS_PER_YEAR
    np.multiply(survival, wash_visible[:, None], out=survival)
    np.multiply(survival, discount, out=survival)
    return real, np.sum(survival, axis=0) / TRADING_DAYS_PER_YEAR, fine


def financing_signal_factors(
    discount_rate: FloatArray, *, decision_day: int, horizon_days: int,
    repricing_interval: int, period_days: int, implementation_delay: int,
    disclosure_delay: int, audit_probability: float | FloatArray, transparency: float,
    publish_audit_results: bool = False, published_now: BoolArray | None = None,
    reporting_interval_days: int = 1, real_persistence: FloatArray | None = None,
    first_audit_probability: float | FloatArray | None = None,
    assurance_probability: float | FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return low/high real-signal annuities, wash survival and the fine factor."""
    if assurance_probability is not None:
        if publish_audit_results or reporting_interval_days != 1 or first_audit_probability is not None:
            raise ValueError("assurance checks are modelled only with daily reports, unpublished audits "
                             "and non-jump audit probabilities")
        return assured_signal_factors(
            discount_rate, decision_day=decision_day, horizon_days=horizon_days,
            repricing_interval=repricing_interval, period_days=period_days,
            implementation_delay=implementation_delay, disclosure_delay=disclosure_delay,
            audit_probability=audit_probability, transparency=transparency,
            assurance_probability=assurance_probability, real_persistence=real_persistence,
        )
    if real_persistence is not None and (publish_audit_results or reporting_interval_days != 1):
        raise ValueError("reverting true values are modelled only with daily reports and unpublished audits")
    firm_rates = first_audit_probability is not None or np.ndim(audit_probability) > 0
    if firm_rates and (publish_audit_results or reporting_interval_days != 1):
        raise ValueError("firm-level audit probabilities are modelled only with daily reports and unpublished audits")

    rate = np.asarray(discount_rate, dtype=np.float64)
    dmr, dmp = decision_day % repricing_interval, decision_day % period_days
    times, rel_quoted, real_visible, wash_visible, first_audit_offset, audits, checks, rel_latest_audit = _calendar_schedule(
        dmr, dmp, horizon_days, repricing_interval, period_days, implementation_delay, disclosure_delay,
    )
    uniform = _is_uniform_rate(rate)

    if uniform and not firm_rates and real_persistence is None:
        dmrep = decision_day % reporting_interval_days if reporting_interval_days != 1 else 0
        r_pair, d_pair, w_pair, fine_s = _cached_uniform_scalar_signal(
            float(rate[0]), min(rate.size, 8), dmr, dmp, dmrep, horizon_days, repricing_interval, period_days,
            implementation_delay, disclosure_delay, float(audit_probability), float(transparency),
            bool(publish_audit_results), int(reporting_interval_days),
        )
        fine = np.full(rate.shape, fine_s, dtype=np.float64)
        if not publish_audit_results and reporting_interval_days == 1:
            return (
                np.full(rate.shape, float(r_pair[0]), dtype=np.float64),
                np.full(rate.shape, float(d_pair[0]), dtype=np.float64),
                np.full(rate.shape, float(w_pair[0]), dtype=np.float64),
                fine,
            )
        known = np.zeros(rate.size, dtype=bool) if published_now is None else np.asarray(published_now, dtype=bool)
        k_idx = known.astype(np.int64)
        return r_pair[k_idx], d_pair[k_idx], w_pair[k_idx], fine

    if uniform:
        _, disc_tile, _, real_disc, real_s = _uniform_discount_bundle(
            float(rate[0]), min(rate.size, 8), dmr, dmp, horizon_days, repricing_interval, period_days,
            implementation_delay, disclosure_delay,
        )
        discount = None
    else:
        disc_tile = real_disc = real_s = None
        discount = np.exp(-times[:, None] * rate[None, :] / TRADING_DAYS_PER_YEAR)

    if not publish_audit_results and reporting_interval_days == 1:
        if firm_rates:
            later_arr = np.broadcast_to(np.asarray(audit_probability, dtype=np.float64), rate.shape)
            max_exp = max(int(audits.max()) if audits.size else 0, int(checks.max()) if checks.size else 0)
            ptab = _power_table(1.0 - later_arr, max_exp)
            real, wash, fine = _firm_rate_factors(
                rate, times=times, dmr=dmr, dmp=dmp, horizon_days=horizon_days,
                repricing_interval=repricing_interval, period_days=period_days,
                implementation_delay=implementation_delay, disclosure_delay=disclosure_delay,
                real_visible=real_visible, wash_visible=wash_visible, first_audit_offset=first_audit_offset,
                audits=audits, later=later_arr, first=first_audit_probability, uniform=uniform, pow_table=ptab,
            )
            if real_persistence is not None:
                real = _real_annuity_vec(
                    rate, uniform=uniform, real_visible=real_visible, rel_quoted=rel_quoted,
                    implementation_delay=implementation_delay, horizon_days=horizon_days,
                    real_persistence=real_persistence, disc_tile=disc_tile, real_scalar=real_s, discount=discount,
                )
            if np.ndim(audit_probability):
                old_buf = ptab[checks]
                if uniform:
                    assert real_disc is not None
                    np.multiply(old_buf, real_disc, out=old_buf)
                else:
                    assert discount is not None
                    np.multiply(old_buf, real_visible[:, None], out=old_buf)
                    np.multiply(old_buf, discount, out=old_buf)
                return real, real - (1.0 - transparency) * (np.sum(old_buf, axis=0) / TRADING_DAYS_PER_YEAR), wash, fine
        else:
            real, wash, fine = financing_discount_factors(
                rate, decision_day=decision_day, horizon_days=horizon_days,
                repricing_interval=repricing_interval, period_days=period_days,
                implementation_delay=implementation_delay, disclosure_delay=disclosure_delay,
                audit_probability=audit_probability, first_audit_probability=first_audit_probability,
            )
            if real_persistence is not None:
                real = _real_annuity_vec(
                    rate, uniform=uniform, real_visible=real_visible, rel_quoted=rel_quoted,
                    implementation_delay=implementation_delay, horizon_days=horizon_days,
                    real_persistence=real_persistence, disc_tile=disc_tile, real_scalar=real_s, discount=discount,
                )
        old_vec = real_visible * np.power(1.0 - float(audit_probability), checks)
        if uniform:
            assert disc_tile is not None
            old_term: float | FloatArray = float((old_vec @ disc_tile)[0] / TRADING_DAYS_PER_YEAR)
        else:
            assert discount is not None
            old_term = old_vec @ discount / TRADING_DAYS_PER_YEAR
        return real, real - (1.0 - transparency) * old_term, wash, fine

    # Heterogeneous discount_rate with periodic reporting or published audits
    assert discount is not None
    fine = _fine_factor(rate, first_audit_offset, period_days, float(audit_probability))
    known = np.zeros(rate.size, dtype=bool) if published_now is None else np.asarray(published_now, dtype=bool)
    if reporting_interval_days != 1:
        signals = _periodic_report_signals(
            decision_day=decision_day, horizon_days=horizon_days, period_days=period_days,
            implementation_delay=implementation_delay, disclosure_delay=disclosure_delay,
            audit_probability=float(audit_probability), transparency=transparency,
            publish_audit_results=publish_audit_results, reporting_interval_days=reporting_interval_days,
        )
        quote_index = np.maximum(rel_quoted, 0)
        k_idx = known.astype(np.int64)[None, :]
        factors = tuple(np.sum(signals[quote_index[:, None], k_idx, idx] * discount, axis=0) / TRADING_DAYS_PER_YEAR
                        for idx in range(3))
        return factors[0], factors[1], factors[2], fine

    q = float(audit_probability)
    real_offset, wash_offset = max(1, implementation_delay), max(1, disclosure_delay)
    current = (rel_latest_audit == 0)[:, None]
    certificate = np.where((rel_latest_audit > 0)[:, None], q, np.where(current, known[None, :], 0.0))
    visible = real_visible[:, None]
    real_signal = visible * (1.0 - certificate) + certificate * (rel_latest_audit >= real_offset)[:, None]
    unverified_old = np.power(1.0 - q, checks)[:, None] * np.where(current, ~known[None, :], 1.0)
    displaced_signal = real_signal - (1.0 - transparency) * visible * unverified_old
    wash_signal = wash_visible[:, None] * (np.power(1.0 - q, audits)[:, None] - certificate * (rel_latest_audit < wash_offset)[:, None])
    return (
        np.sum(real_signal * discount, axis=0) / TRADING_DAYS_PER_YEAR,
        np.sum(displaced_signal * discount, axis=0) / TRADING_DAYS_PER_YEAR,
        np.sum(wash_signal * discount, axis=0) / TRADING_DAYS_PER_YEAR,
        fine,
    )


def assured_signal_factors(
    discount_rate: FloatArray, *, decision_day: int, horizon_days: int, repricing_interval: int,
    period_days: int, implementation_delay: int, disclosure_delay: int,
    audit_probability: float | FloatArray,
    transparency: float, assurance_probability: float | FloatArray,
    real_persistence: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The four factors of ``financing_signal_factors`` with pre-publication assurance checks."""
    if decision_day % period_days or not 0 < disclosure_delay < period_days:
        raise ValueError("assurance checks need decisions on audit days and a disclosure delay shorter than a period")
    rate = np.asarray(discount_rate, dtype=np.float64)
    keep = 1.0 - np.broadcast_to(np.asarray(assurance_probability, dtype=np.float64), rate.shape)
    if np.any(keep < 0) or np.any(keep > 1):
        raise ValueError("assurance_probability must be in [0, 1]")
    dmr, dmp = decision_day % repricing_interval, decision_day % period_days
    times, rel_quoted, real_visible, wash_visible, first_audit_offset, audits, old_audits, _ = _calendar_schedule(
        dmr, dmp, horizon_days, repricing_interval, period_days, implementation_delay, disclosure_delay,
    )
    checks, uw_vis, uw_aud, uw_chk, inv_w, uniq_o, inv_o = _assured_pair_schedule(
        dmr, dmp, horizon_days, repricing_interval, period_days, implementation_delay, disclosure_delay,
    )
    checks_before = (first_audit_offset - 1 - disclosure_delay) // period_days + 1
    first_discount = np.exp(-rate * first_audit_offset / TRADING_DAYS_PER_YEAR)
    repeat_discount = np.exp(-rate * period_days / TRADING_DAYS_PER_YEAR)

    is_scalar_q = np.ndim(audit_probability) == 0
    if is_scalar_q:
        q = float(audit_probability)
        if not 0.0 <= q <= 1.0:
            raise ValueError("audit_probability must be in [0, 1]")
        fine = (
            np.zeros_like(rate) if q == 0.0
            else q * (keep**checks_before) * first_discount / (1.0 - (1.0 - q) * keep * repeat_discount)
        )
    else:
        q_arr = np.broadcast_to(np.asarray(audit_probability, dtype=np.float64), rate.shape)
        if np.any(q_arr < 0.0) or np.any(q_arr > 1.0) or not np.isfinite(q_arr).all():
            raise ValueError("audit_probability must be finite and in [0, 1]")
        denom = 1.0 - (1.0 - q_arr) * keep * repeat_discount
        fine = np.divide(q_arr * (keep**checks_before) * first_discount, denom,
                         out=np.zeros_like(rate), where=q_arr > 0.0)

    max_c = int(checks.max()) if checks.size else 0
    uniform = _is_uniform_rate(rate)
    if uniform:
        disc_1d, disc_tile, _, _, real_s = _uniform_discount_bundle(
            float(rate[0]), min(rate.size, 8), dmr, dmp, horizon_days, repricing_interval, period_days,
            implementation_delay, disclosure_delay,
        )
        discount = None
        weight_mat: FloatArray = disc_1d[:, None]
    else:
        disc_1d = disc_tile = real_s = None
        discount = np.exp(-times[:, None] * rate[None, :] / TRADING_DAYS_PER_YEAR)
        weight_mat = discount
    real = _real_annuity_vec(
        rate, uniform=uniform, real_visible=real_visible, rel_quoted=rel_quoted,
        implementation_delay=implementation_delay, horizon_days=horizon_days,
        real_persistence=real_persistence, disc_tile=disc_tile, real_scalar=real_s, discount=discount,
    )

    if uniform and is_scalar_q and keep.size > 0 and bool(np.all(keep == keep[0])):
        assert disc_1d is not None
        checked_1d = np.power(float(keep[0]), np.arange(max_c + 1))[checks]
        wash_s = float(np.sum((wash_visible * (1.0 - q) ** audits) * checked_1d * disc_1d) / TRADING_DAYS_PER_YEAR)
        old_s = float(np.sum((real_visible * (1.0 - q) ** old_audits) * checked_1d * disc_1d) / TRADING_DAYS_PER_YEAR)
        return real, real - (1.0 - transparency) * old_s, np.full(rate.shape, wash_s, dtype=np.float64), fine

    k_tab = _power_table(keep, max_c)
    uo_vis, uo_aud, uo_chk = uniq_o[:, 0], uniq_o[:, 1], uniq_o[:, 2]
    if is_scalar_q:
        wash_pair = (uw_vis * (1.0 - q) ** uw_aud)[:, None] * k_tab[uw_chk]
        old_pair = (uo_vis * (1.0 - q) ** uo_aud)[:, None] * k_tab[uo_chk]
    else:
        max_a = max(int(audits.max()) if audits.size else 0, int(old_audits.max()) if old_audits.size else 0)
        q_tab = _power_table(1.0 - q_arr, max_a)
        wash_pair = (uw_vis[:, None] * q_tab[uw_aud]) * k_tab[uw_chk]
        old_pair = (uo_vis[:, None] * q_tab[uo_aud]) * k_tab[uo_chk]

    buf = wash_pair[inv_w]
    np.multiply(buf, weight_mat, out=buf)
    wash = np.sum(buf, axis=0) / TRADING_DAYS_PER_YEAR
    np.take(old_pair, inv_o, axis=0, out=buf)
    np.multiply(buf, weight_mat, out=buf)
    old = np.sum(buf, axis=0) / TRADING_DAYS_PER_YEAR
    return real, real - (1.0 - transparency) * old, wash, fine


def _periodic_report_signals(
    *, decision_day: int, horizon_days: int, period_days: int, implementation_delay: int,
    disclosure_delay: int, audit_probability: float, transparency: float,
    publish_audit_results: bool, reporting_interval_days: int,
    day_mod_period: int | None = None,
) -> FloatArray:
    """Expected incremental signals by day, initial certificate and action segment."""
    real_offset, wash_offset = max(1, implementation_delay), max(1, disclosure_delay)
    dmp = decision_day % period_days if day_mod_period is None else day_mod_period
    dmr = decision_day % reporting_interval_days
    probability = np.zeros((2, 2, 2))
    probability[0, 1, 0] = 1.0
    probability[1, 1, int(publish_audit_results and dmp == 0)] = 1.0
    wash_probability = probability.copy()
    low = np.zeros_like(probability)
    high = np.zeros_like(probability)
    wash = np.zeros_like(probability)
    alive = np.arange(2)[None, :, None]
    signals = np.zeros((horizon_days + 1, 2, 3))
    p, certificate = audit_probability, int(publish_audit_results)
    for offset in range(1, horizon_days + 1):
        implemented = float(offset >= real_offset)
        if (dmr + offset) % reporting_interval_days == 0:
            low = implemented * probability
            high = implemented * (1.0 - (1.0 - transparency) * alive) * probability
            wash = float(offset >= wash_offset) * alive * wash_probability
        rel_latest_audit = ((dmp + offset - 1) // period_days) * period_days - dmp
        certified_real = float(rel_latest_audit >= real_offset) * probability[:, :, 1].sum(axis=1)
        signals[offset, :, 0] = low[:, :, 0].sum(axis=1) + certified_real
        signals[offset, :, 1] = high[:, :, 0].sum(axis=1) + certified_real
        signals[offset, :, 2] = wash[:, :, 0].sum(axis=1)
        if (dmp + offset) % period_days == 0:
            selected = p * probability.sum(axis=(1, 2))
            selected_wash = p * wash_probability.sum(axis=(1, 2))
            probability = np.stack(((1.0 - p) * probability.sum(axis=2), np.zeros((2, 2))), axis=2)
            low = np.stack(((1.0 - p) * low.sum(axis=2), np.zeros((2, 2))), axis=2)
            high = np.stack(((1.0 - p) * high.sum(axis=2), np.zeros((2, 2))), axis=2)
            wash_probability = np.stack(((1.0 - p) * wash_probability.sum(axis=2), np.zeros((2, 2))), axis=2)
            wash = np.stack(((1.0 - p) * wash.sum(axis=2), np.zeros((2, 2))), axis=2)
            probability[:, 0, certificate] += selected
            low[:, 0, certificate] += implemented * selected
            high[:, 0, certificate] += implemented * selected
            wash_probability[:, int(offset < wash_offset), certificate] += selected_wash
    return signals
