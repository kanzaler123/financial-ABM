"""GPU (CUDA / Apple MPS) and PyTorch-CPU vectorized batch Stage 1 kernel.

Processes ``B`` independent trajectories simultaneously as ``(B, N)`` tensors with:
- zero host-device synchronization inside the ``T``-day simulation loop,
- automatic ``torch.cuda.CUDAGraph`` replay on CUDA to eliminate per-day Python
  dispatch overhead (100% deterministic via ``register_generator_state``),
- automatic VRAM chunking so large sweeps never OOM on 6-8 GB laptop GPUs.

Install GPU support with ``pip install -e ".[gpu]"`` (and a CUDA-enabled PyTorch
wheel on NVIDIA GPUs). Never imported in ``core-only`` / no-GPU runs.
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np
from numpy.typing import NDArray

from ..compute import BatchSimulationResult
from ..config import Stage1Config
from ..population import strategy_counts as compute_strategy_counts

FloatArray = NDArray[np.float64]


def _chunk_seed(chunk_seeds: tuple[int, ...]) -> int:
    digest = hashlib.sha256(np.asarray(chunk_seeds, dtype=np.int64).tobytes()).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


def _auto_chunk_size(
    batch_size: int,
    n_agents: int,
    trading_days: int,
    itemsize: int,
    device_obj: object,
    explicit_chunk: int | None,
) -> int:
    if explicit_chunk is not None:
        if explicit_chunk < 1:
            raise ValueError("chunk_size must be positive")
        return min(batch_size, explicit_chunk)
    import torch

    # Peak footprint per trajectory (persistent + temporary [B, N] buffers)
    bytes_per_traj = max(1, (64 * n_agents + 10 * (trading_days + 2)) * itemsize)
    if getattr(device_obj, "type", "cpu") == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device_obj)
        except Exception:
            free_bytes = 2 * (1024**3)
        # Keep well under free VRAM (avoid WDDM shared-RAM spill) AND cap per-chunk
        # working set near the L2 sweet spot (~5 MB per [B, N] tensor -> ~128 x 10k fp32).
        vram_safe = max(1, int((free_bytes * 0.40) // bytes_per_traj))
        l2_sweet_spot = max(1, int((5 * 1024 * 1024) // max(1, n_agents * itemsize)))
        return min(batch_size, vram_safe, l2_sweet_spot)
    if getattr(device_obj, "type", "cpu") == "mps":
        safe = max(1, int((2 * (1024**3)) // bytes_per_traj))
        return min(batch_size, safe)
    safe = max(1, int((512 * (1024**2)) // bytes_per_traj))
    return min(batch_size, safe)


def _build_fundamental_batch(config: Stage1Config, seeds: tuple[int, ...]) -> FloatArray:
    """Build exact (B, T + 1) fundamental paths deterministically per seed."""
    b = len(seeds)
    t = config.trading_days
    paths = np.empty((b, t + 1), dtype=np.float64)
    paths[:, 0] = config.initial_fundamental

    ann_deltas = np.zeros(t + 1, dtype=np.float64)
    for event in config.announcements:
        ann_deltas[event.day] = event.fundamental_delta

    uncond_var = config.fundamental_volatility**2
    var_intercept = uncond_var * (1.0 - config.fundamental_arch - config.fundamental_garch)

    innovations = np.empty((b, t), dtype=np.float64)
    if config.fundamental_volatility > 0.0:
        t_scale = (
            math.sqrt(config.fundamental_shock_df / (config.fundamental_shock_df - 2.0))
            if config.fundamental_process in ("student_t", "garch_t")
            else 1.0
        )
        for idx, seed in enumerate(seeds):
            f_seed = np.random.SeedSequence(seed).spawn(4)[3]
            rng = np.random.default_rng(f_seed)
            if config.fundamental_process in ("student_t", "garch_t"):
                innovations[idx] = rng.standard_t(config.fundamental_shock_df, size=t) / t_scale
            else:
                innovations[idx] = rng.standard_normal(size=t)

    current = np.full(b, config.initial_fundamental, dtype=np.float64)
    cond_var = np.full(b, uncond_var, dtype=np.float64)
    prev_shock = np.zeros(b, dtype=np.float64)
    for day in range(1, t + 1):
        if config.fundamental_volatility > 0.0:
            if config.fundamental_process == "garch_t":
                cond_var = var_intercept + config.fundamental_arch * (prev_shock**2) + config.fundamental_garch * cond_var
            else:
                cond_var[:] = uncond_var
            shock = np.sqrt(cond_var) * innovations[:, day - 1]
            current = current * np.exp(config.fundamental_drift - 0.5 * cond_var + shock)
            prev_shock = shock
        else:
            current = current * math.exp(config.fundamental_drift)
        if ann_deltas[day] != 0.0:
            current = current + ann_deltas[day]
        if np.any(current <= 0.0) or not np.all(np.isfinite(current)):
            raise ValueError(f"announcement on day {day} creates an invalid fundamental")
        paths[:, day] = current
    return paths


def _run_chunk_torch(
    config: Stage1Config,
    chunk_seeds: tuple[int, ...],
    fundamentals_np: FloatArray,
    *,
    device_obj: object,
    tensor_dtype: object,
    ledger_dtype: object,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    NDArray[np.int64],
    FloatArray,
    FloatArray,
]:
    import torch

    b = len(chunk_seeds)
    n = config.population_size
    t = config.trading_days
    is_cuda = getattr(device_obj, "type", "cpu") == "cuda"

    gen_device = device_obj if getattr(device_obj, "type", "cpu") != "mps" else torch.device("cpu")
    gen = torch.Generator(device=gen_device)
    gen.manual_seed(_chunk_seed(chunk_seeds))

    def _rand_bn() -> torch.Tensor:
        out = torch.rand((b, n), generator=gen, device=gen_device, dtype=tensor_dtype)
        return out if gen_device == device_obj else out.to(device_obj)

    def _randn_bn() -> torch.Tensor:
        out = torch.randn((b, n), generator=gen, device=gen_device, dtype=tensor_dtype)
        return out if gen_device == device_obj else out.to(device_obj)

    def _randn_shape(shape: tuple[int, ...]) -> torch.Tensor:
        out = torch.randn(shape, generator=gen, device=gen_device, dtype=tensor_dtype)
        return out if gen_device == device_obj else out.to(device_obj)

    with torch.inference_mode():
        # Population initialization
        counts_np = compute_strategy_counts(config.strategy_shares, n)
        c0, c1 = int(counts_np[0]), int(counts_np[1])
        base_strat = torch.full((n,), 2, device=device_obj, dtype=torch.int8)
        base_strat[:c0] = 0
        base_strat[c0 : c0 + c1] = 1
        perm = torch.argsort(_rand_bn(), dim=1)
        strategies = base_strat.unsqueeze(0).expand(b, n).gather(1, perm).contiguous()

        if config.initial_wealth_dispersion > 0.0:
            d = config.initial_wealth_dispersion
            w_mult = torch.exp(-0.5 * d * d + d * _randn_bn())
            w_mult.div_(w_mult.mean(dim=1, keepdim=True))
        else:
            w_mult = torch.ones((b, n), device=device_obj, dtype=tensor_dtype)

        cash = (config.initial_agent_cash * w_mult).to(tensor_dtype)
        positions = (config.initial_agent_position * w_mult).to(tensor_dtype)
        ref_positions = positions.clone()
        desired_positions = positions.clone()
        ref_wealth = cash + positions * config.initial_price

        risk_aversion = 0.5 + _rand_bn()
        inv_risk = 1.0 / risk_aversion

        d_sv = config.initial_subjective_value_dispersion
        subjective_values = config.initial_fundamental * torch.exp(-0.5 * d_sv * d_sv + d_sv * _randn_bn())
        info_resp = torch.clamp(1.0 + config.information_response_dispersion * _randn_bn(), 0.25, 1.75)
        pending_info = torch.zeros((b, n), device=device_obj, dtype=tensor_dtype)
        val_upd_prob = torch.clamp(config.value_update_rate * (0.5 + _rand_bn()), 0.0, 1.0)

        short_span = config.trend_short_lookback_max - config.trend_short_lookback_min + 1
        long_span = config.trend_long_lookback_max - config.trend_long_lookback_min + 1
        short_lb = config.trend_short_lookback_min + torch.floor(_rand_bn() * short_span).to(torch.int64).clamp(
            0, short_span - 1
        )
        long_lb = config.trend_long_lookback_min + torch.floor(_rand_bn() * long_span).to(torch.int64).clamp(
            0, long_span - 1
        )
        inv_short_lb_full = 1.0 / short_lb.to(tensor_dtype)
        inv_long_lb_full = 1.0 / long_lb.to(tensor_dtype)
        inv_sqrt_long_full = torch.rsqrt(long_lb.to(tensor_dtype))

        d_act = config.activity_rate_dispersion
        base_act = torch.clamp(
            config.base_activity_rate * torch.exp(-0.5 * d_act * d_act + d_act * _randn_bn()),
            1e-6,
            1.0 - 1e-6,
        )
        base_logits = torch.log(base_act / (1.0 - base_act))
        liq_needs = torch.zeros((b, n), device=device_obj, dtype=tensor_dtype)

        # Fixed-address state tensors (mutated in-place so CUDA Graphs stay valid!)
        mm_cash = torch.full((b,), config.market_maker_cash, device=device_obj, dtype=ledger_dtype)
        mm_inv = torch.full((b,), config.market_maker_inventory, device=device_obj, dtype=ledger_dtype)
        initial_total_cash = cash.sum(dim=1, dtype=ledger_dtype) + mm_cash
        initial_total_shares = positions.sum(dim=1, dtype=ledger_dtype) + mm_inv

        uncond_var = config.fundamental_volatility**2
        vol_ewma = torch.full((b,), uncond_var, device=device_obj, dtype=tensor_dtype)
        vol_ref_ewma = torch.full((b,), uncond_var, device=device_obj, dtype=tensor_dtype)
        mid_price = torch.full((b,), config.initial_price, device=device_obj, dtype=tensor_dtype)
        prev_mid_price = torch.full((b,), config.initial_price, device=device_obj, dtype=tensor_dtype)
        book_depth = torch.full((b,), config.liquidity_scale, device=device_obj, dtype=tensor_dtype)
        depth_fraction = torch.ones((b,), device=device_obj, dtype=tensor_dtype)
        transient_impact = torch.zeros((b,), device=device_obj, dtype=tensor_dtype)
        expected_ofi = torch.zeros((b,), device=device_obj, dtype=tensor_dtype)
        activity_state = torch.zeros((b,), device=device_obj, dtype=tensor_dtype)
        common_signal_state = torch.zeros((b, 3), device=device_obj, dtype=tensor_dtype)

        learning_enabled = config.learning_enabled
        gross_ret_sum = torch.zeros((b, n), device=device_obj, dtype=tensor_dtype) if learning_enabled else None
        gross_ret_sq_sum = torch.zeros((b, n), device=device_obj, dtype=tensor_dtype) if learning_enabled else None
        cost_rate_sum = torch.zeros((b, n), device=device_obj, dtype=tensor_dtype) if learning_enabled else None
        perf_obs = 0

        fundamentals_t = torch.as_tensor(fundamentals_np, device=device_obj, dtype=tensor_dtype)
        public_news_returns = torch.log(fundamentals_t[:, 1:] / fundamentals_t[:, :-1])

        # Output buffers on GPU
        prices_out = torch.empty((b, t + 1), device=device_obj, dtype=tensor_dtype)
        prices_out[:, 0] = config.initial_price
        cum_prices = torch.empty((b, t + 2), device=device_obj, dtype=tensor_dtype)
        cum_prices[:, 0] = 0.0
        cum_prices[:, 1] = config.initial_price

        exec_prices_out = torch.empty((b, t), device=device_obj, dtype=tensor_dtype)
        volumes_out = torch.empty((b, t), device=device_obj, dtype=tensor_dtype)
        spreads_out = torch.empty((b, t), device=device_obj, dtype=tensor_dtype)
        depths_out = torch.empty((b, t), device=device_obj, dtype=tensor_dtype)
        strat_counts_out = torch.empty((b, t + 1, 3), device=device_obj, dtype=torch.int64)
        strat_counts_out[:, 0, 0] = c0
        strat_counts_out[:, 0, 1] = c1
        strat_counts_out[:, 0, 2] = n - c0 - c1

        max_cash_err = torch.zeros((b,), device=device_obj, dtype=ledger_dtype)
        max_share_err = torch.zeros((b,), device=device_obj, dtype=ledger_dtype)

        # Pre-allocated GPU constants (avoid per-day scalar CPU->GPU copies & *_like allocations)
        zeros_11 = torch.zeros((1, 1), device=device_obj, dtype=tensor_dtype)
        ones_11 = torch.ones((1, 1), device=device_obj, dtype=tensor_dtype)
        zeros_b = torch.zeros((b,), device=device_obj, dtype=tensor_dtype)
        ones_b = torch.ones((b,), device=device_obj, dtype=tensor_dtype)
        zeros_ledger_b = torch.zeros((b,), device=device_obj, dtype=ledger_dtype)
        ones_ledger_b = torch.ones((b,), device=device_obj, dtype=ledger_dtype)
        default_vol_ref_t = torch.full(
            (b,), max(config.fundamental_volatility, config.signal_volatility_floor), device=device_obj, dtype=tensor_dtype
        )
        liq_scale_t = torch.full((b,), config.liquidity_scale, device=device_obj, dtype=tensor_dtype)
        val_adj_t = torch.tensor(config.value_target_adjustment, device=device_obj, dtype=tensor_dtype)
        trd_adj_t = torch.tensor(config.trend_target_adjustment, device=device_obj, dtype=tensor_dtype)
        noi_adj_t = torch.tensor(config.noise_target_adjustment, device=device_obj, dtype=tensor_dtype)

        sqrt_1_m_cp2 = math.sqrt(1.0 - config.common_signal_persistence**2)
        sqrt_1_m_corr = math.sqrt(1.0 - config.common_signal_correlation)
        sqrt_corr = math.sqrt(config.common_signal_correlation)
        exp_max_lr = math.exp(config.max_log_return)
        exp_margin_lr = math.exp(config.max_log_return + 4.0 * config.fundamental_volatility)
        pos_cap = float(config.position_cap)
        ref_notional = config.reference_position_basis == "notional"
        liq_notional = config.liquidity_depth_basis == "notional"
        val_dir_constraint = config.value_order_constraint == "valuation_direction" and config.value_sensitivity != 0.0
        val_budget_ctrl = config.value_inventory_control == "budget_priority"
        perm_net_shares = config.permanent_impact_basis == "net_shares"
        max_long_lb = config.trend_long_lookback_max
        upd_count = max(1, min(n, int(round(n * config.learning_update_fraction))))

        # Cached strategy views (mutated in-place only on learning days)
        strategies_i64 = strategies.to(torch.int64)
        val_mask = strategies == 0
        trd_mask = strategies == 1
        noi_mask = strategies == 2
        adj_rates = torch.where(val_mask, val_adj_t, torch.where(trd_mask, trd_adj_t, noi_adj_t))
        cur_strat_counts = torch.stack((val_mask.sum(dim=1), trd_mask.sum(dim=1), noi_mask.sum(dim=1)), dim=1)

        # Fixed-address day counter tensor for CUDA Graph steady-state steps
        day_idx_t = torch.zeros((1,), device=device_obj, dtype=torch.int64)
        hist_idx_t = torch.ones((1,), device=device_obj, dtype=torch.int64)

        def _daily_step(steady_state: bool, update_vol: bool, day_index_py: int = 0) -> None:
            price_before = mid_price.clone()
            price_before_col = price_before.unsqueeze(1)
            if steady_state:
                day_col = day_idx_t.expand(b, 1)
                hist_col = hist_idx_t.expand(b, 1)
                public_news_ret = public_news_returns.gather(1, day_col).squeeze(1)
            else:
                public_news_ret = public_news_returns[:, day_index_py]
            public_news_imp = config.public_news_price_pass_through * public_news_ret

            wealth_before = cash + positions * price_before_col

            if update_vol:
                prev_lr = torch.log(price_before / prev_mid_price)
                prev_lr2 = prev_lr * prev_lr
                vol_ewma.mul_(config.volatility_ewma_decay).add_(prev_lr2, alpha=1.0 - config.volatility_ewma_decay)
                vol_ref_ewma.mul_(config.volatility_reference_decay).add_(
                    prev_lr2, alpha=1.0 - config.volatility_reference_decay
                )

            realized_vol = torch.sqrt(vol_ewma)
            realized_vol_ref = torch.sqrt(vol_ref_ewma)
            vol_scale = torch.clamp(realized_vol, min=config.signal_volatility_floor)
            vol_ref = torch.where(realized_vol_ref > 0.0, realized_vol_ref, default_vol_ref_t)
            flow_vol_ratio = realized_vol / vol_ref
            if config.demand_volatility_exponent != 0.0:
                flow_vol_scale = torch.pow(flow_vol_ratio, config.demand_volatility_exponent)
            else:
                flow_vol_scale = ones_b
            flow_vol_col = flow_vol_scale.unsqueeze(1)

            inv_price_col = 1.0 / price_before_col
            max_pos = torch.clamp(config.target_position_fraction * ref_wealth * inv_price_col, max=pos_cap)
            max_rebal = config.max_order_fraction * ref_wealth * inv_price_col

            # Value information arrival & signal (in-place state updates)
            pending_info.copy_(torch.where(val_mask, pending_info + public_news_ret.unsqueeze(1), pending_info))
            val_updates = val_mask & (_rand_bn() < val_upd_prob)
            subjective_values.copy_(
                torch.where(val_updates, subjective_values * torch.exp(info_resp * pending_info), subjective_values)
            )
            pending_info.masked_fill_(val_updates, 0.0)

            rel_mispricing = (subjective_values - price_before_col) * inv_price_col
            in_no_trade = val_mask & (torch.abs(rel_mispricing) < config.value_no_trade_band)
            val_signal = torch.where(in_no_trade, zeros_11, config.value_sensitivity * inv_risk * rel_mispricing)

            # Trend signal via prefix-sum lookup
            if steady_state:
                cum_last = cum_prices.gather(1, hist_col)
                short_means = (cum_last - torch.gather(cum_prices, 1, hist_idx_t - short_lb)) * inv_short_lb_full
                long_means = (cum_last - torch.gather(cum_prices, 1, hist_idx_t - long_lb)) * inv_long_lb_full
                trend_signal = (
                    config.trend_sensitivity
                    * inv_risk
                    * (torch.log(short_means / long_means) * (inv_sqrt_long_full / vol_scale.unsqueeze(1)))
                )
            else:
                history_size = day_index_py + 1
                cum_last = cum_prices[:, history_size : history_size + 1]
                slb = torch.clamp(short_lb, max=history_size)
                llb = torch.clamp(long_lb, max=history_size)
                short_means = (cum_last - torch.gather(cum_prices, 1, history_size - slb)) / slb.to(tensor_dtype)
                long_means = (cum_last - torch.gather(cum_prices, 1, history_size - llb)) / llb.to(tensor_dtype)
                trend_signal = (
                    config.trend_sensitivity
                    * inv_risk
                    * (
                        torch.log(short_means / long_means)
                        / (vol_scale.unsqueeze(1) * torch.sqrt(llb.to(tensor_dtype)))
                    )
                )

            # Liquidity needs + correlated strategy innovations
            liq_needs.mul_(config.liquidity_need_persistence).add_(
                _randn_bn().mul_(flow_vol_col), alpha=config.liquidity_need_scale
            )
            common_signal_state.mul_(config.common_signal_persistence).add_(
                _randn_shape((b, 3)), alpha=sqrt_1_m_cp2
            )
            common_per_agent = torch.gather(common_signal_state, 1, strategies_i64)
            innovations = _randn_bn().mul_(sqrt_1_m_corr).add_(common_per_agent, alpha=sqrt_corr)

            idio_term = innovations * flow_vol_col
            signals = torch.where(
                val_mask,
                val_signal + idio_term * config.idiosyncratic_signal_scale,
                torch.where(
                    trd_mask,
                    trend_signal + idio_term * config.idiosyncratic_signal_scale,
                    idio_term * config.noise_scale,
                ),
            )
            signals.add_(liq_needs)

            tanh_signals = torch.tanh(signals)
            ref_pos_eff = ref_positions * (config.initial_price * inv_price_col) if ref_notional else ref_positions
            raw_target = torch.clamp(ref_pos_eff + max_pos * tanh_signals, min=-max_pos, max=max_pos)
            raw_target = torch.where(in_no_trade, positions, raw_target)

            desired_positions.add_(adj_rates * (raw_target - desired_positions))
            submitted = torch.clamp(desired_positions - positions, min=-max_rebal, max=max_rebal)

            # Asynchronous activity arrival
            vol_stress_act = torch.clamp(flow_vol_ratio, max=3.0)
            activity_state.mul_(config.activity_persistence).add_(_randn_shape((b,)), alpha=config.activity_shock_scale)
            act_logits = (
                base_logits
                + activity_state.unsqueeze(1)
                + torch.abs(tanh_signals).mul_(config.activity_signal_sensitivity)
                + vol_stress_act.unsqueeze(1).mul_(config.activity_volatility_sensitivity)
                + torch.abs(liq_needs)
            )
            submitted = torch.where(_rand_bn() < torch.sigmoid(act_logits), submitted, zeros_11)

            if val_dir_constraint:
                opposing = val_mask & (((val_signal > 0.0) & (submitted < 0.0)) | ((val_signal < 0.0) & (submitted > 0.0)))
                submitted = torch.where(opposing, zeros_11, submitted)

            if val_budget_ctrl:
                lo = torch.maximum(-max_pos - positions, -max_rebal)
                hi = torch.minimum(max_pos - positions, max_rebal)
                budget_ord = torch.where(lo <= hi, torch.clamp(submitted, min=lo, max=hi), -torch.sign(positions) * max_rebal)
                submitted = torch.where(val_mask, budget_ord, submitted)

            # Affordability & margin-floor pre-clip
            buy_denom_sub = price_before_col * (exp_max_lr * (1.0 + config.transaction_cost_rate))
            margin_floor_col = price_before_col * exp_margin_lr
            min_positions = torch.clamp(-(config.max_short_leverage * wealth_before / margin_floor_col), min=-pos_cap)
            avail_sales = positions - min_positions
            submitted = torch.where(
                submitted > 0.0,
                torch.minimum(submitted, cash / buy_denom_sub),
                torch.maximum(submitted, -avail_sales),
            )

            # QuasiOrderBook quote (in-place state updates)
            net_flow = submitted.sum(dim=1)
            gross_flow = torch.abs(submitted).sum(dim=1)
            vol_stress_liq = torch.clamp(realized_vol / vol_ref - config.liquidity_stress_threshold, 0.0, 1.0)
            target_df = torch.clamp(
                torch.exp(-config.liquidity_volatility_sensitivity * vol_stress_liq),
                min=config.minimum_liquidity_fraction,
            )
            base_depth = (config.liquidity_scale * config.initial_price) / mid_price if liq_notional else liq_scale_t
            if liq_notional:
                depth_fraction.add_(target_df - depth_fraction, alpha=config.depth_resilience).clamp_(
                    min=config.minimum_liquidity_fraction
                )
                book_depth.copy_(base_depth * depth_fraction)
            else:
                book_depth.add_(base_depth * target_df - book_depth, alpha=config.depth_resilience)
            book_depth.copy_(torch.maximum(book_depth, torch.clamp(base_depth * config.minimum_liquidity_fraction, min=1e-12)))

            safe_gross = torch.where(gross_flow > 0.0, gross_flow, ones_b)
            ofi = torch.where(gross_flow > 0.0, torch.clamp(net_flow / safe_gross, -1.0, 1.0), zeros_b)
            ofi_surprise = torch.clamp(ofi - expected_ofi, -2.0, 2.0)
            expected_ofi.mul_(config.order_flow_memory).add_(ofi, alpha=1.0 - config.order_flow_memory)

            part_press = torch.clamp(gross_flow / book_depth, max=3.0)
            amp_press = (
                torch.pow(part_press, config.participation_pressure_exponent)
                if config.participation_pressure_exponent != 1.0
                else part_press
            )
            perm_flow_imp = (
                config.price_impact * net_flow / config.liquidity_scale
                if perm_net_shares
                else config.price_impact * ofi * amp_press
            )
            trans_flow_imp = config.price_impact * ofi_surprise * amp_press
            perm_imp = config.permanent_impact_fraction * perm_flow_imp
            trans_before = transient_impact.clone()
            transient_impact.mul_(config.transient_impact_decay).add_(
                trans_flow_imp, alpha=1.0 - config.permanent_impact_fraction
            )
            demand_lr = torch.clamp(perm_imp + (transient_impact - trans_before), -config.max_log_return, config.max_log_return)

            prev_mid_price.copy_(price_before)
            mid_price.mul_(torch.exp(public_news_imp + demand_lr))
            cur_df = torch.clamp(book_depth / base_depth, min=max(config.minimum_liquidity_fraction, 1e-6))
            half_spread = 0.5 * config.base_spread_bps * 1e-4 * (1.0 + config.spread_volatility_sensitivity * realized_vol) / cur_df
            bid_price = mid_price * torch.exp(-half_spread)
            ask_price = mid_price * torch.exp(half_spread)
            exec_price = torch.where(net_flow > 0.0, ask_price, torch.where(net_flow < 0.0, bid_price, mid_price))
            exec_col = exec_price.unsqueeze(1)

            # Settlement (branchless margin covers + counterparty rationing)
            deficit = min_positions - positions
            executed = torch.maximum(submitted, deficit)
            unit_buy_col = exec_col * (1.0 + config.transaction_cost_rate)
            executed = torch.where(executed > 0.0, torch.minimum(executed, cash / unit_buy_col), executed)

            mandatory_covers = torch.clamp(deficit, min=0.0)
            discretionary = executed - mandatory_covers
            cost_mult_col = exec_col * config.transaction_cost_rate
            disc_cash_delta = (discretionary * exec_col + torch.abs(discretionary) * cost_mult_col).sum(
                dim=1, dtype=ledger_dtype
            )
            avail_cp_cash = mm_cash + mandatory_covers.sum(dim=1, dtype=ledger_dtype) * (
                exec_price.to(ledger_dtype) * (1.0 + config.transaction_cost_rate)
            )
            ration_needed = disc_cash_delta < -avail_cp_cash
            safe_disc = torch.where(ration_needed, -disc_cash_delta, ones_ledger_b)
            ration_scale = torch.where(ration_needed, avail_cp_cash / safe_disc, ones_ledger_b).to(tensor_dtype)
            executed = mandatory_covers + ration_scale.unsqueeze(1) * discretionary

            tx_costs = torch.abs(executed) * cost_mult_col
            trader_cash_delta = -executed * exec_col - tx_costs
            cash_delta_sum = trader_cash_delta.sum(dim=1, dtype=ledger_dtype)
            exec_sum = executed.sum(dim=1, dtype=ledger_dtype)

            cash.add_(trader_cash_delta)
            positions.add_(executed)
            cash.masked_fill_((torch.abs(cash) < 1e-12) | (cash < 0.0), 0.0)
            positions.masked_fill_(torch.abs(positions) < 1e-12, 0.0)

            mm_cash.sub_(cash_delta_sum)
            mm_inv.sub_(exec_sum)
            mm_cash.copy_(torch.where(torch.abs(mm_cash) < 1e-9, zeros_ledger_b, mm_cash))
            mm_inv.copy_(torch.where(torch.abs(mm_inv) < 1e-9, zeros_ledger_b, mm_inv))

            total_cash = cash.sum(dim=1, dtype=ledger_dtype) + mm_cash
            total_shares = positions.sum(dim=1, dtype=ledger_dtype) + mm_inv
            max_cash_err.copy_(torch.maximum(max_cash_err, torch.abs(total_cash - initial_total_cash)))
            max_share_err.copy_(torch.maximum(max_share_err, torch.abs(total_shares - initial_total_shares)))

            if learning_enabled:
                assert gross_ret_sum is not None and gross_ret_sq_sum is not None and cost_rate_sum is not None
                wealth_after = cash + positions * mid_price.unsqueeze(1)
                denom = torch.where(wealth_before > 1e-12, wealth_before, ones_11)
                gret = (wealth_after + tx_costs - wealth_before) / denom
                gross_ret_sum.add_(gret)
                gross_ret_sq_sum.add_(gret * gret)
                cost_rate_sum.add_(tx_costs / denom)

            exec_vol = torch.abs(executed).sum(dim=1)
            spread_val = ask_price - bid_price
            if steady_state:
                next_cum = cum_prices.gather(1, hist_col) + mid_price.unsqueeze(1)
                prices_out.scatter_(1, hist_col, mid_price.unsqueeze(1))
                cum_prices.scatter_(1, hist_col + 1, next_cum)
                exec_prices_out.scatter_(1, day_col, exec_price.unsqueeze(1))
                volumes_out.scatter_(1, day_col, exec_vol.unsqueeze(1))
                spreads_out.scatter_(1, day_col, spread_val.unsqueeze(1))
                depths_out.scatter_(1, day_col, book_depth.unsqueeze(1))
                if not learning_enabled:
                    strat_counts_out.scatter_(
                        1, hist_idx_t.view(1, 1, 1).expand(b, 1, 3), cur_strat_counts.unsqueeze(1)
                    )
                day_idx_t.add_(1)
                hist_idx_t.add_(1)
            else:
                day_py = day_index_py + 1
                prices_out[:, day_py] = mid_price
                cum_prices[:, day_py + 1] = cum_prices[:, day_py] + mid_price
                exec_prices_out[:, day_index_py] = exec_price
                volumes_out[:, day_index_py] = exec_vol
                spreads_out[:, day_index_py] = spread_val
                depths_out[:, day_index_py] = book_depth
                if not learning_enabled:
                    strat_counts_out[:, day_py, :] = cur_strat_counts

        def _apply_learning(day_py: int, obs_count: int) -> None:
            assert gross_ret_sum is not None and gross_ret_sq_sum is not None and cost_rate_sum is not None
            inv_obs = 1.0 / obs_count
            mean_r = gross_ret_sum * inv_obs
            var_r = torch.clamp(gross_ret_sq_sum * inv_obs - mean_r * mean_r, min=0.0)
            fitness = mean_r - config.risk_penalty * risk_aversion * torch.sqrt(var_r) - cost_rate_sum * inv_obs

            mean_fit = torch.full((b, 3), -1e30, device=device_obj, dtype=tensor_dtype)
            for code, mask in ((0, val_mask), (1, trd_mask), (2, noi_mask)):
                cnt = mask.sum(dim=1)
                safe_cnt = torch.where(cnt > 0, cnt, torch.ones_like(cnt)).to(tensor_dtype)
                f_sum = torch.where(mask, fitness, zeros_11).sum(dim=1)
                mean_fit[:, code] = torch.where(cnt > 0, f_sum / safe_cnt, mean_fit[:, code])

            max_fit = mean_fit.max(dim=1, keepdim=True).values
            populated = mean_fit > -1e29
            logits = torch.where(
                populated,
                torch.clamp((mean_fit - max_fit) / config.learning_temperature, min=-80.0, max=0.0),
                torch.full_like(mean_fit, -1e9),
            )
            weights = torch.where(populated, torch.exp(logits), torch.zeros_like(logits))
            probs = weights / weights.sum(dim=1, keepdim=True)

            upd_idx = torch.topk(_rand_bn(), k=upd_count, dim=1, largest=False).indices
            cdf0 = probs[:, 0:1]
            cdf01 = probs[:, 0:1] + probs[:, 1:2]
            u_choice = torch.rand((b, upd_count), generator=gen, device=gen_device, dtype=tensor_dtype)
            if gen_device != device_obj:
                u_choice = u_choice.to(device_obj)
            new_strats = torch.where(
                u_choice < cdf0,
                torch.zeros((1, 1), device=device_obj, dtype=torch.int8),
                torch.where(
                    u_choice < cdf01,
                    torch.ones((1, 1), device=device_obj, dtype=torch.int8),
                    torch.full((1, 1), 2, device=device_obj, dtype=torch.int8),
                ),
            )
            strategies.scatter_(1, upd_idx, new_strats)
            strategies_i64.copy_(strategies.to(torch.int64))
            val_mask.copy_(strategies == 0)
            trd_mask.copy_(strategies == 1)
            noi_mask.copy_(strategies == 2)
            adj_rates.copy_(torch.where(val_mask, val_adj_t, torch.where(trd_mask, trd_adj_t, noi_adj_t)))
            cur_strat_counts[:, 0] = val_mask.sum(dim=1)
            cur_strat_counts[:, 1] = trd_mask.sum(dim=1)
            cur_strat_counts[:, 2] = noi_mask.sum(dim=1)
            gross_ret_sum.zero_()
            gross_ret_sq_sum.zero_()
            cost_rate_sum.zero_()
            strat_counts_out[:, day_py, :] = cur_strat_counts

        # Phase 1: Warm-up lookback days (0 .. min(t, max_long_lb) - 1)
        warmup_end = min(t, max_long_lb)
        for day_index in range(warmup_end):
            _daily_step(steady_state=False, update_vol=(day_index > 0), day_index_py=day_index)
            if learning_enabled:
                perf_obs += 1
                day_py = day_index + 1
                if day_py % config.learning_interval == 0:
                    _apply_learning(day_py, perf_obs)
                    perf_obs = 0
                else:
                    strat_counts_out[:, day_py, :] = cur_strat_counts

        # Phase 2: Steady-state days (max_long_lb .. t - 1) — CUDA Graph accelerated on CUDA!
        if warmup_end < t:
            day_idx_t.fill_(warmup_end)
            hist_idx_t.fill_(warmup_end + 1)
            use_graph = is_cuda and (t - warmup_end) >= 8
            if use_graph:
                # Run 2 eager steady steps to ensure all steady kernels & caching allocations are warm
                eager_steady = min(2, t - warmup_end)
                for offset in range(eager_steady):
                    day_index = warmup_end + offset
                    _daily_step(steady_state=True, update_vol=True)
                    if learning_enabled:
                        perf_obs += 1
                        day_py = day_index + 1
                        if day_py % config.learning_interval == 0:
                            _apply_learning(day_py, perf_obs)
                            perf_obs = 0
                        else:
                            strat_counts_out[:, day_py, :] = cur_strat_counts

                start_graph = warmup_end + eager_steady
                if start_graph < t:
                    torch.cuda.synchronize(device_obj)
                    graph = torch.cuda.CUDAGraph()
                    graph.register_generator_state(gen)
                    with torch.cuda.graph(graph):
                        _daily_step(steady_state=True, update_vol=True)
                    for day_index in range(start_graph, t):
                        graph.replay()
                        if learning_enabled:
                            perf_obs += 1
                            day_py = day_index + 1
                            if day_py % config.learning_interval == 0:
                                _apply_learning(day_py, perf_obs)
                                perf_obs = 0
                            else:
                                strat_counts_out[:, day_py, :] = cur_strat_counts
            else:
                for day_index in range(warmup_end, t):
                    _daily_step(steady_state=True, update_vol=True)
                    if learning_enabled:
                        perf_obs += 1
                        day_py = day_index + 1
                        if day_py % config.learning_interval == 0:
                            _apply_learning(day_py, perf_obs)
                            perf_obs = 0
                        else:
                            strat_counts_out[:, day_py, :] = cur_strat_counts

        if is_cuda:
            torch.cuda.synchronize(device_obj)
        elif getattr(device_obj, "type", "cpu") == "mps":
            torch.mps.synchronize()

        return (
            prices_out.to(dtype=torch.float64, device="cpu").numpy(),
            exec_prices_out.to(dtype=torch.float64, device="cpu").numpy(),
            volumes_out.to(dtype=torch.float64, device="cpu").numpy(),
            spreads_out.to(dtype=torch.float64, device="cpu").numpy(),
            depths_out.to(dtype=torch.float64, device="cpu").numpy(),
            strat_counts_out.to(device="cpu").numpy(),
            max_cash_err.to(dtype=torch.float64, device="cpu").numpy(),
            max_share_err.to(dtype=torch.float64, device="cpu").numpy(),
        )


def run_stage1_batch_torch(
    config: Stage1Config,
    seeds: tuple[int, ...],
    *,
    backend_name: str,
    device: str,
    dtype: str = "float32",
    chunk_size: int | None = None,
) -> BatchSimulationResult:
    """Run a batch of Stage 1 trajectories on GPU (CUDA/MPS) or PyTorch CPU."""
    import torch

    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device!r} requested, but CUDA is unavailable")
    if device_obj.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError(f"MPS device {device!r} requested, but Apple MPS is unavailable")

    tensor_dtype = torch.float32 if dtype == "float32" else torch.float64
    ledger_dtype = torch.float64 if device_obj.type != "mps" else torch.float32
    itemsize = 4 if dtype == "float32" else 8

    b = len(seeds)
    t = config.trading_days
    effective_chunk = _auto_chunk_size(b, config.population_size, t, itemsize, device_obj, chunk_size)

    t0 = time.perf_counter()
    fundamentals = _build_fundamental_batch(config, seeds)

    prices = np.empty((b, t + 1), dtype=np.float64)
    exec_prices = np.empty((b, t), dtype=np.float64)
    volumes = np.empty((b, t), dtype=np.float64)
    spreads = np.empty((b, t), dtype=np.float64)
    depths = np.empty((b, t), dtype=np.float64)
    strat_counts = np.empty((b, t + 1, 3), dtype=np.int64)
    max_cash_err = np.empty(b, dtype=np.float64)
    max_share_err = np.empty(b, dtype=np.float64)

    for start in range(0, b, effective_chunk):
        end = min(b, start + effective_chunk)
        chunk = _run_chunk_torch(
            config,
            seeds[start:end],
            fundamentals[start:end],
            device_obj=device_obj,
            tensor_dtype=tensor_dtype,
            ledger_dtype=ledger_dtype,
        )
        prices[start:end] = chunk[0]
        exec_prices[start:end] = chunk[1]
        volumes[start:end] = chunk[2]
        spreads[start:end] = chunk[3]
        depths[start:end] = chunk[4]
        strat_counts[start:end] = chunk[5]
        max_cash_err[start:end] = chunk[6]
        max_share_err[start:end] = chunk[7]

    elapsed = time.perf_counter() - t0
    if device_obj.type == "cuda":
        dev_label = f"{torch.cuda.get_device_name(device_obj)} ({device_obj})"
    elif device_obj.type == "mps":
        dev_label = "Apple Silicon MPS (mps)"
    else:
        dev_label = f"PyTorch CPU ({torch.get_num_threads()} threads)"

    return BatchSimulationResult(
        backend=backend_name,
        device=dev_label,
        dtype=dtype,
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


__all__ = ["run_stage1_batch_torch"]
