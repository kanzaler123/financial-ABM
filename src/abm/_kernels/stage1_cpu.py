"""No-GPU CPU backends for batched Stage 1 market simulation.

Provides three clean tiers with zero GPU requirement:
1. ``numpy:cpu``: Exact 0-ULP single-process reference (:class:`MarketHarness`).
2. ``numpy-mp:cpu``: Zero-dependency multi-core CPU parallelism (0-ULP exact).
3. ``numba:cpu``: Optional fused LLVM JIT kernel parallelized across CPU cores
   via ``numba.prange`` (install with ``pip install -e ".[cpu]"``).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
import os
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..compute import BatchSimulationResult
from ..config import STRATEGY_NAMES, Stage1Config
from ..harness import MarketHarness
from ..platform_tuning import disable_power_throttling
from ..population import strategy_counts as compute_strategy_counts

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_NUMBA_BATCH_FN: Any | None = None
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_INV_2_53 = 1.0 / 9007199254740992.0  # 2^-53


def _run_one_numpy_seed(args: tuple[Stage1Config, int]) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    IntArray,
    float,
    float,
]:
    config, seed = args
    result = MarketHarness(replace(config, seed=seed)).run()
    max_cash_err = float(np.max(np.abs(result.total_cash - result.total_cash[0])))
    max_share_err = float(np.max(np.abs(result.total_shares - result.total_shares[0])))
    return (
        result.prices,
        result.execution_prices,
        result.fundamentals,
        result.volumes,
        result.spreads,
        result.depths,
        result.strategy_counts,
        max_cash_err,
        max_share_err,
    )


def _assemble_numpy_batch(
    config: Stage1Config,
    seeds: tuple[int, ...],
    rows: list[
        tuple[
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            IntArray,
            float,
            float,
        ]
    ],
    *,
    backend: str,
    device: str,
    elapsed: float,
) -> BatchSimulationResult:
    b = len(seeds)
    t = config.trading_days
    prices = np.empty((b, t + 1), dtype=np.float64)
    execution_prices = np.empty((b, t), dtype=np.float64)
    fundamentals = np.empty((b, t + 1), dtype=np.float64)
    volumes = np.empty((b, t), dtype=np.float64)
    spreads = np.empty((b, t), dtype=np.float64)
    depths = np.empty((b, t), dtype=np.float64)
    strat_counts = np.empty((b, t + 1, 3), dtype=np.int64)
    max_cash_err = np.empty(b, dtype=np.float64)
    max_share_err = np.empty(b, dtype=np.float64)
    for idx, row in enumerate(rows):
        prices[idx] = row[0]
        execution_prices[idx] = row[1]
        fundamentals[idx] = row[2]
        volumes[idx] = row[3]
        spreads[idx] = row[4]
        depths[idx] = row[5]
        strat_counts[idx] = row[6]
        max_cash_err[idx] = row[7]
        max_share_err[idx] = row[8]
    return BatchSimulationResult(
        backend=backend,
        device=device,
        dtype="float64",
        seeds=seeds,
        burn_in_days=config.burn_in_days,
        population_size=config.population_size,
        trading_days=t,
        prices=prices,
        execution_prices=execution_prices,
        fundamentals=fundamentals,
        volumes=volumes,
        spreads=spreads,
        depths=depths,
        strategy_counts=strat_counts,
        max_cash_error=max_cash_err,
        max_share_error=max_share_err,
        elapsed_seconds=elapsed,
    )


def run_stage1_batch_numpy(config: Stage1Config, seeds: tuple[int, ...]) -> BatchSimulationResult:
    """Exact 0-ULP sequential reference batch runner."""
    t0 = time.perf_counter()
    rows = [_run_one_numpy_seed((config, seed)) for seed in seeds]
    return _assemble_numpy_batch(
        config,
        seeds,
        rows,
        backend="numpy:cpu",
        device="cpu (1 process)",
        elapsed=time.perf_counter() - t0,
    )


def run_stage1_batch_numpy_mp(
    config: Stage1Config,
    seeds: tuple[int, ...],
    *,
    workers: int | None = None,
) -> BatchSimulationResult:
    """Zero-dependency multi-core CPU batch runner (0-ULP exact with MarketHarness)."""
    max_workers = max(1, workers if workers is not None else (os.cpu_count() or 1))
    active_workers = min(len(seeds), max_workers)
    if active_workers <= 1:
        res = run_stage1_batch_numpy(config, seeds)
        return replace(res, backend="numpy-mp:cpu")
    t0 = time.perf_counter()
    tasks = [(config, seed) for seed in seeds]
    with ProcessPoolExecutor(max_workers=active_workers, initializer=disable_power_throttling) as pool:
        rows = list(pool.map(_run_one_numpy_seed, tasks))
    return _assemble_numpy_batch(
        config,
        seeds,
        rows,
        backend="numpy-mp:cpu",
        device=f"cpu ({active_workers} processes)",
        elapsed=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Fused single-pass scalar kernel (pure Python & Numba @njit compatible)
# ---------------------------------------------------------------------------


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _rng_init(seed: int) -> tuple[int, int, int, int]:
    s = seed & _U64_MASK
    s0 = _splitmix64(s)
    s1 = _splitmix64(s0)
    s2 = _splitmix64(s1)
    s3 = _splitmix64(s2)
    return s0, s1, s2, s3


def _rotl64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & _U64_MASK


def _rng_u64(s0: int, s1: int, s2: int, s3: int) -> tuple[int, int, int, int, int]:
    """Thread-safe xoshiro256++ step returning (value, s0, s1, s2, s3)."""
    res = (_rotl64((s0 + s3) & _U64_MASK, 23) + s0) & _U64_MASK
    t = (s1 << 17) & _U64_MASK
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = _rotl64(s3, 45)
    return res, s0, s1, s2, s3


def _rng_uniform(s0: int, s1: int, s2: int, s3: int) -> tuple[float, int, int, int, int]:
    v, s0, s1, s2, s3 = _rng_u64(s0, s1, s2, s3)
    return (v >> 11) * _INV_2_53, s0, s1, s2, s3


def _rng_normal(s0: int, s1: int, s2: int, s3: int) -> tuple[float, int, int, int, int]:
    u1, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
    u2, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
    if u1 < 1e-300:
        u1 = 1e-300
    r = math.sqrt(-2.0 * math.log(u1))
    return r * math.cos(6.283185307179586 * u2), s0, s1, s2, s3


def _rng_gamma(shape: float, s0: int, s1: int, s2: int, s3: int) -> tuple[float, int, int, int, int]:
    """Marsaglia-Tsang gamma sampler (shape >= 1; Stage 1 requires df > 4 so shape > 2)."""
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        z, s0, s1, s2, s3 = _rng_normal(s0, s1, s2, s3)
        v = 1.0 + c * z
        if v <= 0.0:
            continue
        v3 = v * v * v
        u, s0, s1, s2, s3 = _rng_uniform(s0, s1, s2, s3)
        z2 = z * z
        if u < 1.0 - 0.0331 * z2 * z2:
            return d * v3, s0, s1, s2, s3
        if math.log(max(u, 1e-300)) < 0.5 * z2 + d * (1.0 - v3 + math.log(v3)):
            return d * v3, s0, s1, s2, s3


def _pack_stage1_scalars(config: Stage1Config) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """Pack Stage1Config into compact numeric arrays for JIT kernels."""
    fp_code = {"gaussian": 0, "student_t": 1, "garch_t": 2}[config.fundamental_process]
    ref_notional = 1 if config.reference_position_basis == "notional" else 0
    liq_notional = 1 if config.liquidity_depth_basis == "notional" else 0
    val_dir_constraint = 1 if config.value_order_constraint == "valuation_direction" else 0
    val_budget_ctrl = 1 if config.value_inventory_control == "budget_priority" else 0
    perm_net_shares = 1 if config.permanent_impact_basis == "net_shares" else 0
    counts = compute_strategy_counts(config.strategy_shares, config.population_size)

    fparams = np.array(
        [
            config.initial_price,
            config.initial_fundamental,
            config.fundamental_drift,
            config.fundamental_volatility,
            config.fundamental_shock_df,
            config.fundamental_arch,
            config.fundamental_garch,
            config.public_news_price_pass_through,
            config.initial_agent_cash,
            config.initial_agent_position,
            config.initial_wealth_dispersion,
            config.market_maker_cash,
            config.market_maker_inventory,
            config.transaction_cost_rate,
            config.price_impact,
            config.liquidity_scale,
            config.max_log_return,
            config.max_order_fraction,
            config.max_short_leverage,
            config.base_activity_rate,
            config.activity_volatility_sensitivity,
            config.liquidity_volatility_sensitivity,
            config.liquidity_stress_threshold,
            config.minimum_liquidity_fraction,
            config.value_sensitivity,
            config.trend_sensitivity,
            config.noise_scale,
            config.idiosyncratic_signal_scale,
            config.common_signal_correlation,
            config.learning_update_fraction,
            config.learning_temperature,
            config.risk_penalty,
            config.target_position_fraction,
            config.value_target_adjustment,
            config.trend_target_adjustment,
            config.noise_target_adjustment,
            config.value_no_trade_band,
            config.initial_subjective_value_dispersion,
            config.information_response_dispersion,
            config.value_update_rate,
            config.signal_volatility_floor,
            config.activity_signal_sensitivity,
            config.activity_rate_dispersion,
            config.activity_persistence,
            config.activity_shock_scale,
            config.common_signal_persistence,
            config.liquidity_need_scale,
            config.liquidity_need_persistence,
            config.permanent_impact_fraction,
            config.transient_impact_decay,
            config.order_flow_memory,
            config.base_spread_bps,
            config.spread_volatility_sensitivity,
            config.depth_resilience,
            config.volatility_ewma_decay,
            config.participation_pressure_exponent,
            config.demand_volatility_exponent,
            config.position_cap,
            config.volatility_reference_decay,
        ],
        dtype=np.float64,
    )
    iparams = np.array(
        [
            config.population_size,
            config.trading_days,
            fp_code,
            1 if config.learning_enabled else 0,
            config.learning_interval,
            config.trend_short_lookback_min,
            config.trend_short_lookback_max,
            config.trend_long_lookback_min,
            config.trend_long_lookback_max,
            ref_notional,
            liq_notional,
            val_dir_constraint,
            val_budget_ctrl,
            perm_net_shares,
            int(counts[0]),
            int(counts[1]),
            int(counts[2]),
        ],
        dtype=np.int64,
    )
    ann_deltas = np.zeros(config.trading_days + 1, dtype=np.float64)
    for event in config.announcements:
        ann_deltas[event.day] = event.fundamental_delta
    return fparams, iparams, ann_deltas


def _run_single_trajectory_scalar(
    seed: int,
    fparams: NDArray[np.float64],
    iparams: NDArray[np.int64],
    ann_deltas: NDArray[np.float64],
    prices_out: NDArray[np.float64],
    exec_prices_out: NDArray[np.float64],
    fundamentals_out: NDArray[np.float64],
    volumes_out: NDArray[np.float64],
    spreads_out: NDArray[np.float64],
    depths_out: NDArray[np.float64],
    strat_counts_out: NDArray[np.int64],
) -> tuple[float, float]:
    """Fused single-pass Stage 1 simulator (valid in both pure Python and Numba)."""
    # Unpack float parameters
    initial_price = fparams[0]
    initial_fundamental = fparams[1]
    fundamental_drift = fparams[2]
    fundamental_volatility = fparams[3]
    fundamental_shock_df = fparams[4]
    fundamental_arch = fparams[5]
    fundamental_garch = fparams[6]
    public_news_pass = fparams[7]
    initial_agent_cash = fparams[8]
    initial_agent_position = fparams[9]
    initial_wealth_disp = fparams[10]
    mm_cash = fparams[11]
    mm_inv = fparams[12]
    tx_cost_rate = fparams[13]
    price_impact = fparams[14]
    liquidity_scale = fparams[15]
    max_log_return = fparams[16]
    max_order_fraction = fparams[17]
    max_short_leverage = fparams[18]
    base_activity_rate = fparams[19]
    act_vol_sens = fparams[20]
    liq_vol_sens = fparams[21]
    liq_stress_thresh = fparams[22]
    min_liq_frac = fparams[23]
    value_sens = fparams[24]
    trend_sens = fparams[25]
    noise_scale = fparams[26]
    idio_scale = fparams[27]
    common_corr = fparams[28]
    learning_update_frac = fparams[29]
    learning_temp = fparams[30]
    risk_penalty = fparams[31]
    target_pos_frac = fparams[32]
    val_adj = fparams[33]
    trd_adj = fparams[34]
    noi_adj = fparams[35]
    val_no_trade = fparams[36]
    init_subj_disp = fparams[37]
    info_resp_disp = fparams[38]
    val_upd_rate = fparams[39]
    sig_vol_floor = fparams[40]
    act_sig_sens = fparams[41]
    act_rate_disp = fparams[42]
    act_persist = fparams[43]
    act_shock_scale = fparams[44]
    common_persist = fparams[45]
    liq_need_scale = fparams[46]
    liq_need_persist = fparams[47]
    perm_impact_frac = fparams[48]
    trans_decay = fparams[49]
    ofi_memory = fparams[50]
    base_spread_bps = fparams[51]
    spread_vol_sens = fparams[52]
    depth_resilience = fparams[53]
    vol_ewma_decay = fparams[54]
    part_press_exp = fparams[55]
    demand_vol_exp = fparams[56]
    position_cap = fparams[57]
    vol_ref_decay = fparams[58]

    # Unpack int parameters
    n = int(iparams[0])
    trading_days = int(iparams[1])
    fp_code = int(iparams[2])
    learning_enabled = int(iparams[3]) == 1
    learning_interval = int(iparams[4])
    short_min = int(iparams[5])
    short_max = int(iparams[6])
    long_min = int(iparams[7])
    long_max = int(iparams[8])
    ref_notional = int(iparams[9]) == 1
    liq_notional = int(iparams[10]) == 1
    val_dir_constraint = int(iparams[11]) == 1
    val_budget_ctrl = int(iparams[12]) == 1
    perm_net_shares = int(iparams[13]) == 1
    c0 = int(iparams[14])
    c1 = int(iparams[15])

    # Independent RNG streams per trajectory (deterministic, thread-safe)
    p0, p1, p2, p3 = _rng_init(seed * 4 + 1)
    n0, n1, n2, n3 = _rng_init(seed * 4 + 2)
    l0, l1, l2, l3 = _rng_init(seed * 4 + 3)
    f0, f1, f2, f3 = _rng_init(seed * 4 + 4)

    # Fundamental path
    fundamentals_out[0] = initial_fundamental
    cur_f = initial_fundamental
    uncond_var = fundamental_volatility * fundamental_volatility
    cond_var = uncond_var
    var_intercept = uncond_var * (1.0 - fundamental_arch - fundamental_garch)
    prev_shock = 0.0
    t_scale = (
        math.sqrt(fundamental_shock_df / (fundamental_shock_df - 2.0))
        if fp_code != 0 and fundamental_shock_df > 2.0
        else 1.0
    )
    for day in range(1, trading_days + 1):
        if fundamental_volatility > 0.0:
            if fp_code == 2:
                cond_var = var_intercept + fundamental_arch * prev_shock * prev_shock + fundamental_garch * cond_var
            else:
                cond_var = uncond_var
            if fp_code != 0:
                z, f0, f1, f2, f3 = _rng_normal(f0, f1, f2, f3)
                g, f0, f1, f2, f3 = _rng_gamma(0.5 * fundamental_shock_df, f0, f1, f2, f3)
                innov = (z / math.sqrt(2.0 * g / fundamental_shock_df)) / t_scale
            else:
                innov, f0, f1, f2, f3 = _rng_normal(f0, f1, f2, f3)
            shock = math.sqrt(cond_var) * innov
            cur_f *= math.exp(fundamental_drift - 0.5 * cond_var + shock)
            prev_shock = shock
        else:
            cur_f *= math.exp(fundamental_drift)
        cur_f += ann_deltas[day]
        fundamentals_out[day] = cur_f

    # Population arrays (allocated once per trajectory, reused across all T days)
    strategies = np.empty(n, dtype=np.int8)
    for i in range(n):
        if i < c0:
            strategies[i] = 0
        elif i < c0 + c1:
            strategies[i] = 1
        else:
            strategies[i] = 2
    for i in range(n - 1, 0, -1):
        v, p0, p1, p2, p3 = _rng_u64(p0, p1, p2, p3)
        j = int(v % (i + 1))
        tmp_s = strategies[i]
        strategies[i] = strategies[j]
        strategies[j] = tmp_s

    w_mult = np.ones(n, dtype=np.float64)
    if initial_wealth_disp > 0.0:
        w_sum = 0.0
        half_w2 = -0.5 * initial_wealth_disp * initial_wealth_disp
        for i in range(n):
            z, p0, p1, p2, p3 = _rng_normal(p0, p1, p2, p3)
            val = math.exp(half_w2 + initial_wealth_disp * z)
            w_mult[i] = val
            w_sum += val
        inv_mean = n / w_sum
        for i in range(n):
            w_mult[i] *= inv_mean

    cash = np.empty(n, dtype=np.float64)
    positions = np.empty(n, dtype=np.float64)
    ref_positions = np.empty(n, dtype=np.float64)
    desired_positions = np.empty(n, dtype=np.float64)
    ref_wealth = np.empty(n, dtype=np.float64)
    risk_aversion = np.empty(n, dtype=np.float64)
    inv_risk = np.empty(n, dtype=np.float64)
    subj_values = np.empty(n, dtype=np.float64)
    info_resp = np.empty(n, dtype=np.float64)
    pending_info = np.zeros(n, dtype=np.float64)
    val_upd_prob = np.empty(n, dtype=np.float64)
    short_lb = np.empty(n, dtype=np.int64)
    long_lb = np.empty(n, dtype=np.int64)
    base_logits = np.empty(n, dtype=np.float64)
    liq_needs = np.zeros(n, dtype=np.float64)

    submitted = np.empty(n, dtype=np.float64)
    min_positions = np.empty(n, dtype=np.float64)
    wealth_before_arr = np.empty(n, dtype=np.float64)
    executed = np.empty(n, dtype=np.float64)

    gross_ret_sum = np.zeros(n, dtype=np.float64)
    gross_ret_sq_sum = np.zeros(n, dtype=np.float64)
    cost_rate_sum = np.zeros(n, dtype=np.float64)
    perm_idx = np.arange(n, dtype=np.int64)

    short_span = short_max - short_min + 1
    long_span = long_max - long_min + 1
    half_subj2 = -0.5 * init_subj_disp * init_subj_disp
    half_act2 = -0.5 * act_rate_disp * act_rate_disp

    init_cash_sum = 0.0
    init_pos_sum = 0.0
    for i in range(n):
        wm = w_mult[i]
        ci = initial_agent_cash * wm
        pi = initial_agent_position * wm
        cash[i] = ci
        positions[i] = pi
        ref_positions[i] = pi
        desired_positions[i] = pi
        ref_wealth[i] = ci + pi * initial_price
        init_cash_sum += ci
        init_pos_sum += pi

        u, p0, p1, p2, p3 = _rng_uniform(p0, p1, p2, p3)
        ra = 0.5 + u
        risk_aversion[i] = ra
        inv_risk[i] = 1.0 / ra

        z, p0, p1, p2, p3 = _rng_normal(p0, p1, p2, p3)
        subj_values[i] = initial_fundamental * math.exp(half_subj2 + init_subj_disp * z)

        z, p0, p1, p2, p3 = _rng_normal(p0, p1, p2, p3)
        ir = 1.0 + info_resp_disp * z
        if ir < 0.25:
            ir = 0.25
        elif ir > 1.75:
            ir = 1.75
        info_resp[i] = ir

        u, p0, p1, p2, p3 = _rng_uniform(p0, p1, p2, p3)
        vp = val_upd_rate * (0.5 + u)
        if vp < 0.0:
            vp = 0.0
        elif vp > 1.0:
            vp = 1.0
        val_upd_prob[i] = vp

        v, p0, p1, p2, p3 = _rng_u64(p0, p1, p2, p3)
        short_lb[i] = short_min + int(v % short_span)
        v, p0, p1, p2, p3 = _rng_u64(p0, p1, p2, p3)
        long_lb[i] = long_min + int(v % long_span)

        z, p0, p1, p2, p3 = _rng_normal(p0, p1, p2, p3)
        ba = base_activity_rate * math.exp(half_act2 + act_rate_disp * z)
        if ba < 1e-6:
            ba = 1e-6
        elif ba > 1.0 - 1e-6:
            ba = 1.0 - 1e-6
        base_logits[i] = math.log(ba / (1.0 - ba))

    initial_total_cash = init_cash_sum + mm_cash
    initial_total_shares = init_pos_sum + mm_inv
    prices_out[0] = initial_price
    cum_prices = np.empty(trading_days + 2, dtype=np.float64)
    cum_prices[0] = 0.0
    cum_prices[1] = initial_price

    strat_counts_out[0, 0] = c0
    strat_counts_out[0, 1] = c1
    strat_counts_out[0, 2] = n - c0 - c1

    vol_ewma = uncond_var
    vol_ref_ewma = uncond_var
    mid_price = initial_price
    book_depth = liquidity_scale
    depth_fraction = 1.0
    transient_impact = 0.0
    expected_ofi = 0.0
    activity_state = 0.0
    cs0 = 0.0
    cs1 = 0.0
    cs2 = 0.0
    perf_obs = 0

    sqrt_1_m_cp2 = math.sqrt(1.0 - common_persist * common_persist)
    sqrt_1_m_corr = math.sqrt(1.0 - common_corr)
    sqrt_corr = math.sqrt(common_corr)
    exp_max_lr = math.exp(max_log_return)
    exp_margin_lr = math.exp(max_log_return + 4.0 * fundamental_volatility)
    default_vol_ref = fundamental_volatility if fundamental_volatility > sig_vol_floor else sig_vol_floor

    max_cash_err = 0.0
    max_share_err = 0.0

    for day_index in range(trading_days):
        day = day_index + 1
        price_before = prices_out[day_index]
        public_news_ret = math.log(fundamentals_out[day] / fundamentals_out[day - 1])
        public_news_imp = public_news_pass * public_news_ret

        if day_index > 0:
            prev_lr = math.log(price_before / prices_out[day_index - 1])
            prev_lr2 = prev_lr * prev_lr
            vol_ewma = vol_ewma_decay * vol_ewma + (1.0 - vol_ewma_decay) * prev_lr2
            vol_ref_ewma = vol_ref_decay * vol_ref_ewma + (1.0 - vol_ref_decay) * prev_lr2

        realized_vol = math.sqrt(vol_ewma)
        realized_vol_ref = math.sqrt(vol_ref_ewma)
        vol_scale = realized_vol if realized_vol > sig_vol_floor else sig_vol_floor
        vol_ref = realized_vol_ref if realized_vol_ref > 0.0 else default_vol_ref
        flow_vol_ratio = realized_vol / vol_ref
        flow_vol_scale = flow_vol_ratio**demand_vol_exp if demand_vol_exp != 0.0 else 1.0
        vol_stress_act = flow_vol_ratio if flow_vol_ratio < 3.0 else 3.0

        history_size = day_index + 1
        cum_last = cum_prices[history_size]

        z_c0, n0, n1, n2, n3 = _rng_normal(n0, n1, n2, n3)
        z_c1, n0, n1, n2, n3 = _rng_normal(n0, n1, n2, n3)
        z_c2, n0, n1, n2, n3 = _rng_normal(n0, n1, n2, n3)
        cs0 = common_persist * cs0 + sqrt_1_m_cp2 * z_c0
        cs1 = common_persist * cs1 + sqrt_1_m_cp2 * z_c1
        cs2 = common_persist * cs2 + sqrt_1_m_cp2 * z_c2

        z_act, n0, n1, n2, n3 = _rng_normal(n0, n1, n2, n3)
        activity_state = act_persist * activity_state + act_shock_scale * z_act

        inv_price = 1.0 / price_before
        ref_scale = (initial_price * inv_price) if ref_notional else 1.0
        buy_denom_sub = price_before * exp_max_lr * (1.0 + tx_cost_rate)
        inv_margin_price = 1.0 / (price_before * exp_margin_lr)

        net_order_flow = 0.0
        gross_order_flow = 0.0

        # Fused Pass 1: signals, target update, activity gate, order risk clipping
        for i in range(n):
            ci = cash[i]
            pi = positions[i]
            wb = ci + pi * price_before
            wealth_before_arr[i] = wb
            rw = ref_wealth[i]
            max_p = target_pos_frac * rw * inv_price
            if max_p > position_cap:
                max_p = position_cap
            max_r = max_order_fraction * rw * inv_price

            st = strategies[i]
            u_upd, n0, n1, n2, n3 = _rng_uniform(n0, n1, n2, n3)
            z_liq, n0, n1, n2, n3 = _rng_normal(n0, n1, n2, n3)
            z_ind, n0, n1, n2, n3 = _rng_normal(n0, n1, n2, n3)
            u_act, n0, n1, n2, n3 = _rng_uniform(n0, n1, n2, n3)

            ln = liq_need_persist * liq_needs[i] + liq_need_scale * flow_vol_scale * z_liq
            liq_needs[i] = ln

            cs_val = cs0 if st == 0 else (cs1 if st == 1 else cs2)
            innov = sqrt_1_m_corr * z_ind + sqrt_corr * cs_val

            val_sig = 0.0
            in_no_trade = False
            if st == 0:
                pend = pending_info[i] + public_news_ret
                if u_upd < val_upd_prob[i]:
                    subj_values[i] *= math.exp(info_resp[i] * pend)
                    pend = 0.0
                pending_info[i] = pend
                rel_mis = (subj_values[i] - price_before) * inv_price
                if abs(rel_mis) < val_no_trade:
                    in_no_trade = True
                else:
                    val_sig = value_sens * inv_risk[i] * rel_mis
                sig = val_sig + idio_scale * innov * flow_vol_scale + ln
                adj = val_adj
            elif st == 1:
                slb = short_lb[i]
                if slb > history_size:
                    slb = history_size
                llb = long_lb[i]
                if llb > history_size:
                    llb = history_size
                s_mean = (cum_last - cum_prices[history_size - slb]) / slb
                l_mean = (cum_last - cum_prices[history_size - llb]) / llb
                t_sig = trend_sens * inv_risk[i] * (math.log(s_mean / l_mean) / (vol_scale * math.sqrt(llb)))
                sig = t_sig + idio_scale * innov * flow_vol_scale + ln
                adj = trd_adj
            else:
                sig = noise_scale * innov * flow_vol_scale + ln
                adj = noi_adj

            tanh_s = math.tanh(sig)
            if in_no_trade:
                raw_t = pi
            else:
                raw_t = ref_positions[i] * ref_scale + max_p * tanh_s
                if raw_t > max_p:
                    raw_t = max_p
                elif raw_t < -max_p:
                    raw_t = -max_p

            dp = desired_positions[i] + adj * (raw_t - desired_positions[i])
            desired_positions[i] = dp

            sub = dp - pi
            if sub > max_r:
                sub = max_r
            elif sub < -max_r:
                sub = -max_r

            act_logit = base_logits[i] + activity_state + act_sig_sens * abs(tanh_s) + act_vol_sens * vol_stress_act + abs(ln)
            act_prob = 1.0 / (1.0 + math.exp(-act_logit))
            if u_act >= act_prob:
                sub = 0.0

            if st == 0:
                if val_dir_constraint and value_sens != 0.0:
                    if (val_sig > 0.0 and sub < 0.0) or (val_sig < 0.0 and sub > 0.0):
                        sub = 0.0
                if val_budget_ctrl:
                    lo = -max_p - pi
                    if -max_r > lo:
                        lo = -max_r
                    hi = max_p - pi
                    if max_r < hi:
                        hi = max_r
                    if lo <= hi:
                        if sub < lo:
                            sub = lo
                        elif sub > hi:
                            sub = hi
                    else:
                        sub = -max_r if pi > 0.0 else (max_r if pi < 0.0 else 0.0)

            min_p = -max_short_leverage * wb * inv_margin_price
            if min_p < -position_cap:
                min_p = -position_cap
            min_positions[i] = min_p

            if sub > 0.0:
                max_buy = ci / buy_denom_sub
                if sub > max_buy:
                    sub = max_buy
            else:
                avail_sale = pi - min_p
                if sub < -avail_sale:
                    sub = -avail_sale

            submitted[i] = sub
            net_order_flow += sub
            gross_order_flow += abs(sub)

        # QuasiOrderBook quote
        vol_stress_liq = realized_vol / vol_ref - liq_stress_thresh
        if vol_stress_liq < 0.0:
            vol_stress_liq = 0.0
        elif vol_stress_liq > 1.0:
            vol_stress_liq = 1.0
        target_df = math.exp(-liq_vol_sens * vol_stress_liq)
        if target_df < min_liq_frac:
            target_df = min_liq_frac
        base_depth = liquidity_scale * (initial_price / mid_price) if liq_notional else liquidity_scale
        if liq_notional:
            depth_fraction += depth_resilience * (target_df - depth_fraction)
            if depth_fraction < min_liq_frac:
                depth_fraction = min_liq_frac
            book_depth = base_depth * depth_fraction
        else:
            book_depth += depth_resilience * (base_depth * target_df - book_depth)
        min_depth = base_depth * min_liq_frac
        if min_depth < 1e-12:
            min_depth = 1e-12
        if book_depth < min_depth:
            book_depth = min_depth

        if gross_order_flow > 0.0:
            ofi = net_order_flow / gross_order_flow
            if ofi > 1.0:
                ofi = 1.0
            elif ofi < -1.0:
                ofi = -1.0
        else:
            ofi = 0.0
        ofi_surprise = ofi - expected_ofi
        if ofi_surprise > 2.0:
            ofi_surprise = 2.0
        elif ofi_surprise < -2.0:
            ofi_surprise = -2.0
        expected_ofi = ofi_memory * expected_ofi + (1.0 - ofi_memory) * ofi

        part_press = gross_order_flow / book_depth
        if part_press > 3.0:
            part_press = 3.0
        amp_press = part_press**part_press_exp if part_press_exp != 1.0 else part_press
        perm_flow_imp = (
            price_impact * net_order_flow / liquidity_scale
            if perm_net_shares
            else price_impact * ofi * amp_press
        )
        trans_flow_imp = price_impact * ofi_surprise * amp_press
        perm_imp = perm_impact_frac * perm_flow_imp
        trans_before = transient_impact
        transient_impact = trans_decay * trans_before + (1.0 - perm_impact_frac) * trans_flow_imp
        unconstrained_ret = perm_imp + (transient_impact - trans_before)
        demand_lr = unconstrained_ret
        if demand_lr > max_log_return:
            demand_lr = max_log_return
        elif demand_lr < -max_log_return:
            demand_lr = -max_log_return

        mid_price *= math.exp(public_news_imp + demand_lr)
        cur_df = book_depth / base_depth
        if cur_df < min_liq_frac:
            cur_df = min_liq_frac
        if cur_df < 1e-6:
            cur_df = 1e-6
        half_spread = 0.5 * base_spread_bps * 1e-4 * (1.0 + spread_vol_sens * realized_vol) / cur_df
        bid_price = mid_price * math.exp(-half_spread)
        ask_price = mid_price * math.exp(half_spread)
        if net_order_flow > 0.0:
            exec_price = ask_price
        elif net_order_flow < 0.0:
            exec_price = bid_price
        else:
            exec_price = mid_price

        # Settlement Pass 2: margin covers, affordability, counterparty rationing check
        unit_buy_cost = exec_price * (1.0 + tx_cost_rate)
        cost_mult = exec_price * tx_cost_rate
        disc_cash_delta = 0.0
        mand_cover_sum = 0.0
        for i in range(n):
            deficit = min_positions[i] - positions[i]
            ex = submitted[i]
            if deficit > ex:
                ex = deficit
            if ex > 0.0:
                max_buy = cash[i] / unit_buy_cost
                if ex > max_buy:
                    ex = max_buy
            executed[i] = ex
            mc = deficit if deficit > 0.0 else 0.0
            mand_cover_sum += mc
            disc = ex - mc
            disc_cash_delta += disc * exec_price + abs(disc) * cost_mult

        avail_cp_cash = mm_cash + mand_cover_sum * unit_buy_cost
        ration_scale = (avail_cp_cash / (-disc_cash_delta)) if disc_cash_delta < -avail_cp_cash else 1.0

        # Settlement Pass 3: commit balances, crumb clamp, performance window, conservation sums
        cash_delta_sum = 0.0
        exec_sum = 0.0
        exec_vol = 0.0
        total_agent_cash = 0.0
        total_agent_pos = 0.0
        for i in range(n):
            ex = executed[i]
            if ration_scale < 1.0:
                deficit = min_positions[i] - positions[i]
                mc = deficit if deficit > 0.0 else 0.0
                ex = mc + ration_scale * (ex - mc)
            tx_c = abs(ex) * cost_mult
            cd = -ex * exec_price - tx_c
            ca = cash[i] + cd
            pa = positions[i] + ex
            cash_delta_sum += cd
            exec_sum += ex
            exec_vol += abs(ex)
            if ca < 1e-12 and (abs(ca) < 1e-12 or ca < 0.0):
                ca = 0.0
            if abs(pa) < 1e-12:
                pa = 0.0
            cash[i] = ca
            positions[i] = pa
            total_agent_cash += ca
            total_agent_pos += pa

            wa = ca + pa * mid_price
            wb = wealth_before_arr[i]
            denom = wb if wb > 1e-12 else 1.0
            gret = (wa + tx_c - wb) / denom
            gross_ret_sum[i] += gret
            gross_ret_sq_sum[i] += gret * gret
            cost_rate_sum[i] += tx_c / denom

        perf_obs += 1
        mm_cash -= cash_delta_sum
        mm_inv -= exec_sum
        if abs(mm_cash) < 1e-9:
            mm_cash = 0.0
        if abs(mm_inv) < 1e-9:
            mm_inv = 0.0

        c_err = abs((total_agent_cash + mm_cash) - initial_total_cash)
        s_err = abs((total_agent_pos + mm_inv) - initial_total_shares)
        if c_err > max_cash_err:
            max_cash_err = c_err
        if s_err > max_share_err:
            max_share_err = s_err

        prices_out[day] = mid_price
        cum_prices[day + 1] = cum_prices[day] + mid_price
        exec_prices_out[day_index] = exec_price
        volumes_out[day_index] = exec_vol
        spreads_out[day_index] = ask_price - bid_price
        depths_out[day_index] = book_depth

        # Optional 60-day Logit imitation
        if day % learning_interval == 0:
            if learning_enabled:
                fit_sum0 = 0.0
                fit_sum1 = 0.0
                fit_sum2 = 0.0
                cnt0 = 0
                cnt1 = 0
                cnt2 = 0
                inv_obs = 1.0 / perf_obs
                for i in range(n):
                    m = gross_ret_sum[i] * inv_obs
                    var = gross_ret_sq_sum[i] * inv_obs - m * m
                    if var < 0.0:
                        var = 0.0
                    fit = m - risk_penalty * risk_aversion[i] * math.sqrt(var) - cost_rate_sum[i] * inv_obs
                    st = strategies[i]
                    if st == 0:
                        fit_sum0 += fit
                        cnt0 += 1
                    elif st == 1:
                        fit_sum1 += fit
                        cnt1 += 1
                    else:
                        fit_sum2 += fit
                        cnt2 += 1
                mf0 = fit_sum0 / cnt0 if cnt0 > 0 else -1e300
                mf1 = fit_sum1 / cnt1 if cnt1 > 0 else -1e300
                mf2 = fit_sum2 / cnt2 if cnt2 > 0 else -1e300
                max_mf = mf0
                if mf1 > max_mf:
                    max_mf = mf1
                if mf2 > max_mf:
                    max_mf = mf2
                w0 = math.exp((mf0 - max_mf) / learning_temp) if cnt0 > 0 else 0.0
                w1 = math.exp((mf1 - max_mf) / learning_temp) if cnt1 > 0 else 0.0
                w2 = math.exp((mf2 - max_mf) / learning_temp) if cnt2 > 0 else 0.0
                w_tot = w0 + w1 + w2
                prob0 = w0 / w_tot
                prob01 = (w0 + w1) / w_tot

                upd_count = int(round(n * learning_update_frac))
                if upd_count < 1:
                    upd_count = 1
                if upd_count > n:
                    upd_count = n
                # Partial Fisher-Yates without replacement on perm_idx
                for k in range(upd_count):
                    v, l0, l1, l2, l3 = _rng_u64(l0, l1, l2, l3)
                    j = k + int(v % (n - k))
                    tmp_idx = perm_idx[k]
                    perm_idx[k] = perm_idx[j]
                    perm_idx[j] = tmp_idx
                    agent = perm_idx[k]
                    u_ch, l0, l1, l2, l3 = _rng_uniform(l0, l1, l2, l3)
                    if u_ch < prob0:
                        strategies[agent] = 0
                    elif u_ch < prob01:
                        strategies[agent] = 1
                    else:
                        strategies[agent] = 2

            for i in range(n):
                gross_ret_sum[i] = 0.0
                gross_ret_sq_sum[i] = 0.0
                cost_rate_sum[i] = 0.0
            perf_obs = 0

        sc0 = 0
        sc1 = 0
        for i in range(n):
            st = strategies[i]
            if st == 0:
                sc0 += 1
            elif st == 1:
                sc1 += 1
        strat_counts_out[day, 0] = sc0
        strat_counts_out[day, 1] = sc1
        strat_counts_out[day, 2] = n - sc0 - sc1

    return max_cash_err, max_share_err


def _get_numba_batch_runner() -> Any:
    global _NUMBA_BATCH_FN
    if _NUMBA_BATCH_FN is not None:
        return _NUMBA_BATCH_FN
    import numba

    # Compile helper functions and the parallel batch driver once (cached on disk).
    splitmix64 = numba.njit(_splitmix64)
    rotl64 = numba.njit(_rotl64)
    rng_init = numba.njit(_rng_init)
    rng_u64 = numba.njit(_rng_u64)
    rng_uniform = numba.njit(_rng_uniform)
    rng_normal = numba.njit(_rng_normal)
    rng_gamma = numba.njit(_rng_gamma)

    # Re-bind module globals locally for clean compilation
    ns = {
        "np": np,
        "math": math,
        "_U64_MASK": _U64_MASK,
        "_INV_2_53": _INV_2_53,
        "_splitmix64": splitmix64,
        "_rotl64": rotl64,
        "_rng_init": rng_init,
        "_rng_u64": rng_u64,
        "_rng_uniform": rng_uniform,
        "_rng_normal": rng_normal,
        "_rng_gamma": rng_gamma,
    }
    import inspect

    src = inspect.getsource(_run_single_trajectory_scalar)
    exec(src, ns)  # noqa: S102
    single_jit = numba.njit(cache=False)(ns["_run_single_trajectory_scalar"])

    @numba.njit(parallel=True)
    def _batch_kernel(
        seeds: NDArray[np.int64],
        fparams: NDArray[np.float64],
        iparams: NDArray[np.int64],
        ann_deltas: NDArray[np.float64],
        prices_out: NDArray[np.float64],
        exec_prices_out: NDArray[np.float64],
        fundamentals_out: NDArray[np.float64],
        volumes_out: NDArray[np.float64],
        spreads_out: NDArray[np.float64],
        depths_out: NDArray[np.float64],
        strat_counts_out: NDArray[np.int64],
        max_cash_err_out: NDArray[np.float64],
        max_share_err_out: NDArray[np.float64],
    ) -> None:
        b = seeds.shape[0]
        for idx in numba.prange(b):
            ce, se = single_jit(
                int(seeds[idx]),
                fparams,
                iparams,
                ann_deltas,
                prices_out[idx],
                exec_prices_out[idx],
                fundamentals_out[idx],
                volumes_out[idx],
                spreads_out[idx],
                depths_out[idx],
                strat_counts_out[idx],
            )
            max_cash_err_out[idx] = ce
            max_share_err_out[idx] = se

    _NUMBA_BATCH_FN = _batch_kernel
    return _NUMBA_BATCH_FN


def run_stage1_batch_numba(
    config: Stage1Config,
    seeds: tuple[int, ...],
    *,
    dtype: str = "float64",
    workers: int | None = None,
) -> BatchSimulationResult:
    """No-GPU fused LLVM JIT multi-core CPU batch runner using Numba."""
    import numba

    if workers is not None and workers >= 1:
        numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    batch_fn = _get_numba_batch_runner()
    fparams, iparams, ann_deltas = _pack_stage1_scalars(config)
    b = len(seeds)
    t = config.trading_days
    seed_arr = np.asarray(seeds, dtype=np.int64)
    prices = np.empty((b, t + 1), dtype=np.float64)
    exec_prices = np.empty((b, t), dtype=np.float64)
    fundamentals = np.empty((b, t + 1), dtype=np.float64)
    volumes = np.empty((b, t), dtype=np.float64)
    spreads = np.empty((b, t), dtype=np.float64)
    depths = np.empty((b, t), dtype=np.float64)
    strat_counts = np.empty((b, t + 1, 3), dtype=np.int64)
    max_cash_err = np.empty(b, dtype=np.float64)
    max_share_err = np.empty(b, dtype=np.float64)

    t0 = time.perf_counter()
    batch_fn(
        seed_arr,
        fparams,
        iparams,
        ann_deltas,
        prices,
        exec_prices,
        fundamentals,
        volumes,
        spreads,
        depths,
        strat_counts,
        max_cash_err,
        max_share_err,
    )
    elapsed = time.perf_counter() - t0
    return BatchSimulationResult(
        backend="numba:cpu",
        device=f"cpu ({numba.get_num_threads()} numba threads)",
        dtype="float64" if dtype == "float64" else dtype,
        seeds=seeds,
        burn_in_days=config.burn_in_days,
        population_size=config.population_size,
        trading_days=t,
        prices=prices,
        execution_prices=exec_prices,
        fundamentals=fundamentals,
        volumes=volumes,
        spreads=spreads,
        depths=depths,
        strategy_counts=strat_counts,
        max_cash_error=max_cash_err,
        max_share_error=max_share_err,
        elapsed_seconds=elapsed,
    )


__all__ = [
    "STRATEGY_NAMES",
    "_pack_stage1_scalars",
    "_run_single_trajectory_scalar",
    "run_stage1_batch_numba",
    "run_stage1_batch_numpy",
    "run_stage1_batch_numpy_mp",
]
