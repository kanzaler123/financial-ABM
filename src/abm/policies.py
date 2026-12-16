"""Vectorized target-position policies with asynchronous order arrival."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .config import STRATEGY_NAMES, Stage1Config
from .population import (
    NOISE_STRATEGY,
    TREND_STRATEGY,
    VALUE_STRATEGY,
    TraderPopulation,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PolicyDiagnostics:
    value_information_updates: int = 0
    mean_subjective_value: float = 0.0
    mean_absolute_pending_information: float = 0.0


@dataclass(frozen=True, slots=True)
class PolicyOrderDiagnostics:
    value_signal: FloatArray
    before_constraint: FloatArray
    after_constraint: FloatArray
    after_risk: FloatArray
    forced_cover_orders: FloatArray
    after_budget: FloatArray | None = None
    budget_adjustment: FloatArray | None = None
    budget_limit: FloatArray | None = None
    maximum_rebalance: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class MarketObservation:
    price: float
    fundamental_value: float
    price_history: FloatArray
    public_news_return: float = 0.0
    realized_volatility: float = 0.0
    realized_volatility_reference: float = 0.0
    spread: float = 0.0
    depth: float = 0.0


class BatchPolicy(Protocol):
    def act(
        self,
        observation: MarketObservation,
        population: TraderPopulation,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Return one signed order quantity per trader."""


@dataclass(slots=True)
class RuleBasedPolicy:
    config: Stage1Config
    activity_state: float = 0.0
    common_signal_state: FloatArray | None = None
    diagnostics: PolicyDiagnostics = PolicyDiagnostics()
    instrument_orders: bool = False
    order_diagnostics: PolicyOrderDiagnostics | None = None
    _cache_risk: tuple[FloatArray, FloatArray] | None = field(default=None, init=False, repr=False)
    _cache_act: tuple[FloatArray, FloatArray] | None = field(default=None, init=False, repr=False)
    _cache_strat: tuple[NDArray[np.int8], NDArray[np.intp], NDArray[np.intp], NDArray[np.intp], FloatArray] | None = field(
        default=None, init=False, repr=False
    )
    _cache_trend: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], int, FloatArray] | None = field(
        default=None, init=False, repr=False
    )

    def _inv_risk_aversion(self, risk_aversion: FloatArray) -> FloatArray:
        if self._cache_risk is None or not np.array_equal(risk_aversion, self._cache_risk[0]):
            self._cache_risk = (risk_aversion.copy(), 1.0 / risk_aversion)
        return self._cache_risk[1]

    def _base_logits(self, base_activity: FloatArray) -> FloatArray:
        if self._cache_act is None or not np.array_equal(base_activity, self._cache_act[0]):
            self._cache_act = (base_activity.copy(), np.log(base_activity / (1.0 - base_activity)))
        return self._cache_act[1]

    def _strategy_partition(
        self,
        strategies: NDArray[np.int8],
        short_lb: NDArray[np.int64],
        long_lb: NDArray[np.int64],
    ) -> tuple[
        NDArray[np.intp],
        NDArray[np.intp],
        NDArray[np.intp],
        FloatArray,
        NDArray[np.int64],
        NDArray[np.int64],
        int,
        FloatArray,
    ]:
        strat_changed = self._cache_strat is None or not np.array_equal(strategies, self._cache_strat[0])
        if strat_changed:
            val_idx = np.flatnonzero(strategies == VALUE_STRATEGY)
            trd_idx = np.flatnonzero(strategies == TREND_STRATEGY)
            noi_idx = np.flatnonzero(strategies == NOISE_STRATEGY)
            adj = np.empty(strategies.size, dtype=np.float64)
            adj[val_idx] = self.config.value_target_adjustment
            adj[trd_idx] = self.config.trend_target_adjustment
            adj[noi_idx] = self.config.noise_target_adjustment
            self._cache_strat = (strategies.copy(), val_idx, trd_idx, noi_idx, adj)
        assert self._cache_strat is not None
        _, val_idx, trd_idx, noi_idx, adj = self._cache_strat
        if strat_changed or self._cache_trend is None or self._cache_trend[0] is not short_lb or self._cache_trend[1] is not long_lb:
            trd_short = short_lb[trd_idx]
            trd_long = long_lb[trd_idx]
            self._cache_trend = (
                short_lb,
                long_lb,
                trd_short,
                trd_long,
                int(trd_long.max()) if trd_long.size else 0,
                np.sqrt(np.maximum(trd_long, 1)),
            )
        _, _, trd_short, trd_long, max_long, sqrt_long = self._cache_trend
        return val_idx, trd_idx, noi_idx, adj, trd_short, trd_long, max_long, sqrt_long

    def act(
        self,
        observation: MarketObservation,
        population: TraderPopulation,
        rng: np.random.Generator,
        *,
        actions: NDArray[np.int64] | None = None,
        public_news_returns: FloatArray | None = None,
    ) -> FloatArray:
        if actions is not None and (
            actions.shape != (population.size,) or not np.all(np.isin(actions, (0, 1, 2, 3)))
        ):
            raise ValueError("trader actions must contain one valid action per trader")
        if public_news_returns is not None and (
            public_news_returns.shape != (population.size,) or not np.all(np.isfinite(public_news_returns))
        ):
            raise ValueError("public news must contain one finite return per trader")
        required = (
            population.subjective_values,
            population.information_response_multipliers,
            population.pending_information,
            population.value_update_probabilities,
            population.trend_short_lookbacks,
            population.trend_long_lookbacks,
            population.base_activity_rates,
            population.liquidity_needs,
            population.reference_positions,
            population.desired_positions,
            population.reference_wealth,
        )
        if any(arr is None for arr in required):
            raise RuntimeError("policy state arrays are missing from the trader population")

        cfg = self.config
        n = population.size
        price = observation.price
        wealth = population.wealth(price)
        reference_wealth = population.reference_wealth
        maximum_position = np.minimum(cfg.target_position_fraction * reference_wealth / price, cfg.position_cap)
        maximum_rebalance = cfg.max_order_fraction * reference_wealth / price
        inv_risk = self._inv_risk_aversion(population.risk_aversion)

        volatility_scale = max(observation.realized_volatility, cfg.signal_volatility_floor)
        volatility_reference = (
            observation.realized_volatility_reference
            if observation.realized_volatility_reference > 0
            else max(cfg.fundamental_volatility, cfg.signal_volatility_floor)
        )
        flow_volatility_ratio = observation.realized_volatility / volatility_reference
        flow_volatility_scale = flow_volatility_ratio ** cfg.demand_volatility_exponent

        history = observation.price_history
        history_size = history.size
        cumulative_prices = np.empty(history_size + 1, dtype=np.float64)
        cumulative_prices[0] = 0.0
        np.cumsum(history, dtype=np.float64, out=cumulative_prices[1:])
        cum_last = cumulative_prices[-1]

        fast_standard = actions is None and not self.instrument_orders
        update_draws = rng.random(n)
        if fast_standard:
            val_idx, trd_idx, noi_idx, adjustment_rates, trd_short, trd_long, trd_max_long, trd_sqrt_long = (
                self._strategy_partition(
                    population.strategies, population.trend_short_lookbacks, population.trend_long_lookbacks
                )
            )
            population.pending_information[val_idx] += (
                observation.public_news_return if public_news_returns is None else public_news_returns[val_idx]
            )
            upd_idx = val_idx[update_draws[val_idx] < population.value_update_probabilities[val_idx]]
            if upd_idx.size:
                population.subjective_values[upd_idx] *= np.exp(
                    population.information_response_multipliers[upd_idx] * population.pending_information[upd_idx]
                )
                population.pending_information[upd_idx] = 0.0
            val_subj = population.subjective_values[val_idx]
            val_pend = population.pending_information[val_idx]
            update_count = int(upd_idx.size)
            rel_mispricing_v = (val_subj - price) / price
            val_sig_v = cfg.value_sensitivity * inv_risk[val_idx] * rel_mispricing_v
            no_trade_v = np.abs(rel_mispricing_v) < cfg.value_no_trade_band
            val_sig_v[no_trade_v] = 0.0
            if trd_idx.size:
                if history_size >= trd_max_long:
                    short_lb, long_lb, sqrt_long = trd_short, trd_long, trd_sqrt_long
                else:
                    short_lb = np.minimum(trd_short, history_size)
                    long_lb = np.minimum(trd_long, history_size)
                    sqrt_long = np.sqrt(np.maximum(long_lb, 1))
                short_means = (cum_last - cumulative_prices[history_size - short_lb]) / short_lb
                long_means = (cum_last - cumulative_prices[history_size - long_lb]) / long_lb
                trend_sig_t = (
                    cfg.trend_sensitivity
                    * inv_risk[trd_idx]
                    * (np.log(short_means / long_means) / (volatility_scale * sqrt_long))
                )
            else:
                trend_sig_t = np.empty(0, dtype=np.float64)
            value_signal: FloatArray | None = None
        else:
            value_mask = population.strategies == VALUE_STRATEGY if actions is None else actions == 0
            info_mask = value_mask if actions is None else np.ones(n, dtype=bool)
            population.pending_information[info_mask] += (
                observation.public_news_return if public_news_returns is None else public_news_returns[info_mask]
            )
            value_updates = info_mask & (update_draws < population.value_update_probabilities)
            population.subjective_values[value_updates] *= np.exp(
                population.information_response_multipliers[value_updates]
                * population.pending_information[value_updates]
            )
            population.pending_information[value_updates] = 0.0
            val_subj = population.subjective_values[value_mask]
            val_pend = population.pending_information[value_mask]
            update_count = int(np.count_nonzero(value_updates))
            relative_mispricing = (population.subjective_values - price) / price
            value_signal = cfg.value_sensitivity * inv_risk * relative_mispricing
            value_signal[np.abs(relative_mispricing) < cfg.value_no_trade_band] = 0.0
            short_lb = np.minimum(population.trend_short_lookbacks, history_size)
            long_lb = np.minimum(population.trend_long_lookbacks, history_size)
            short_means = (cum_last - cumulative_prices[history_size - short_lb]) / short_lb
            long_means = (cum_last - cumulative_prices[history_size - long_lb]) / long_lb
            trend_signal = (
                cfg.trend_sensitivity
                * inv_risk
                * (np.log(short_means / long_means) / (volatility_scale * np.sqrt(np.maximum(long_lb, 1))))
            )

        self.diagnostics = PolicyDiagnostics(
            value_information_updates=update_count,
            mean_subjective_value=float(val_subj.mean()) if val_subj.size else 0.0,
            mean_absolute_pending_information=float(np.mean(np.abs(val_pend))) if val_pend.size else 0.0,
        )

        population.liquidity_needs[:] = (
            cfg.liquidity_need_persistence * population.liquidity_needs
            + cfg.liquidity_need_scale * flow_volatility_scale * rng.standard_normal(n)
        )
        # Draw for every trader so the random stream is independent of current strategy shares.
        independent_innovations = rng.standard_normal(n)
        if self.common_signal_state is None:
            self.common_signal_state = np.zeros(len(STRATEGY_NAMES), dtype=np.float64)
        persistence = cfg.common_signal_persistence
        self.common_signal_state = (
            persistence * self.common_signal_state
            + math.sqrt(1.0 - persistence**2) * rng.standard_normal(len(STRATEGY_NAMES))
        )
        correlation = cfg.common_signal_correlation
        innovations = (
            math.sqrt(1.0 - correlation) * independent_innovations
            + math.sqrt(correlation) * self.common_signal_state[population.strategies]
        )

        signals = np.zeros(n, dtype=np.float64)
        if fast_standard:
            signals[val_idx] = val_sig_v + cfg.idiosyncratic_signal_scale * innovations[val_idx] * flow_volatility_scale
            signals[trd_idx] = trend_sig_t + cfg.idiosyncratic_signal_scale * innovations[trd_idx] * flow_volatility_scale
            signals[noi_idx] = cfg.noise_scale * innovations[noi_idx] * flow_volatility_scale
        else:
            assert value_signal is not None
            noise_signal = cfg.noise_scale * innovations * flow_volatility_scale
            idiosyncratic_signal = cfg.idiosyncratic_signal_scale * innovations * flow_volatility_scale
            trend_mask = population.strategies == TREND_STRATEGY if actions is None else np.isin(actions, (1, 2))
            noise_mask = population.strategies == NOISE_STRATEGY if actions is None else np.zeros(n, dtype=bool)
            signals[value_mask] = value_signal[value_mask] + idiosyncratic_signal[value_mask]
            signals[trend_mask] = trend_signal[trend_mask] + idiosyncratic_signal[trend_mask]
            if actions is not None:
                signals[actions == 2] -= 2.0 * trend_signal[actions == 2]
            signals[noise_mask] = noise_signal[noise_mask]
            adjustment_rates = np.empty(n, dtype=np.float64)
            adjustment_rates[value_mask] = cfg.value_target_adjustment
            adjustment_rates[trend_mask] = cfg.trend_target_adjustment
            adjustment_rates[noise_mask] = cfg.noise_target_adjustment
            if actions is not None:
                adjustment_rates[actions == 3] = cfg.noise_target_adjustment
        signals += population.liquidity_needs

        reference_positions = population.reference_positions
        if cfg.reference_position_basis == "notional":
            reference_positions = reference_positions * (cfg.initial_price / price)
        tanh_signals = np.tanh(signals)
        raw_target_positions = np.clip(
            reference_positions + maximum_position * tanh_signals,
            -maximum_position,
            maximum_position,
        )
        if fast_standard:
            no_trade_idx = val_idx[no_trade_v]
            if no_trade_idx.size:
                raw_target_positions[no_trade_idx] = population.positions[no_trade_idx]
        else:
            no_trade_mask = value_mask & (np.abs(relative_mispricing) < cfg.value_no_trade_band)
            raw_target_positions[no_trade_mask] = population.positions[no_trade_mask]
            if actions is not None:
                raw_target_positions[actions == 3] = 0.0

        population.desired_positions += adjustment_rates * (raw_target_positions - population.desired_positions)
        if actions is not None:
            reduce_mask = actions == 3
            population.desired_positions[reduce_mask] = (
                population.positions[reduce_mask] * (1 - cfg.noise_target_adjustment)
            )
        submitted = np.clip(population.desired_positions - population.positions, -maximum_rebalance, maximum_rebalance)

        volatility_stress = min(flow_volatility_ratio, 3.0)
        self.activity_state = (
            cfg.activity_persistence * self.activity_state
            + cfg.activity_shock_scale * float(rng.standard_normal())
        )
        activity_logits = (
            self._base_logits(population.base_activity_rates)
            + self.activity_state
            + cfg.activity_signal_sensitivity * np.abs(tanh_signals)
            + cfg.activity_volatility_sensitivity * volatility_stress
            + np.abs(population.liquidity_needs)
        )
        submitted = np.where(rng.random(n) < 1.0 / (1.0 + np.exp(-activity_logits)), submitted, 0.0)

        if self.instrument_orders:
            before_constraint = submitted.copy()
        if cfg.value_order_constraint == "valuation_direction" and cfg.value_sensitivity != 0:
            if fast_standard:
                sub_v = submitted[val_idx]
                opposing = ((val_sig_v > 0) & (sub_v < 0)) | ((val_sig_v < 0) & (sub_v > 0))
                if np.any(opposing):
                    submitted[val_idx[opposing]] = 0.0
            else:
                assert value_signal is not None
                submitted[
                    value_mask & (((value_signal > 0) & (submitted < 0)) | ((value_signal < 0) & (submitted > 0)))
                ] = 0.0
        if self.instrument_orders:
            after_constraint = submitted.copy()
        if cfg.value_inventory_control == "budget_priority":
            sel = val_idx if fast_standard else value_mask
            pos_v, max_p_v, max_r_v = population.positions[sel], maximum_position[sel], maximum_rebalance[sel]
            lower_orders = np.maximum(-max_p_v - pos_v, -max_r_v)
            upper_orders = np.minimum(max_p_v - pos_v, max_r_v)
            reachable = lower_orders <= upper_orders
            budget_orders = -np.sign(pos_v) * max_r_v
            budget_orders[reachable] = np.clip(submitted[sel][reachable], lower_orders[reachable], upper_orders[reachable])
            submitted[sel] = budget_orders
        if self.instrument_orders:
            after_budget = submitted.copy()

        # The price cap is included in the affordability bound, so a permitted
        # buy remains affordable at the eventual execution price. The short
        # bound additionally carries a news cushion, matching the settlement margin floor.
        maximum_execution_price = price * math.exp(cfg.max_log_return)
        margin_floor_price = price * math.exp(cfg.max_log_return + 4.0 * cfg.fundamental_volatility)
        minimum_positions = np.maximum(-(cfg.max_short_leverage * wealth / margin_floor_price), -cfg.position_cap)
        available_sales = population.positions - minimum_positions
        buy_idx = np.flatnonzero(submitted > 0)
        if buy_idx.size:
            buy_denom = maximum_execution_price * (1.0 + cfg.transaction_cost_rate)
            submitted[buy_idx] = np.minimum(submitted[buy_idx], population.cash[buy_idx] / buy_denom)
        non_buy = submitted <= 0
        submitted[non_buy] = np.maximum(submitted[non_buy], -available_sales[non_buy])

        if self.instrument_orders:
            assert value_signal is not None
            snapshots = [
                value_signal.copy(),
                before_constraint,
                after_constraint,
                submitted.copy(),
                np.where((after_budget <= 0) & (available_sales < 0), -available_sales, 0.0),
                after_budget,
                after_budget - after_constraint,
                maximum_position.copy(),
                maximum_rebalance.copy(),
            ]
            for snapshot in snapshots:
                snapshot.flags.writeable = False
            self.order_diagnostics = PolicyOrderDiagnostics(*snapshots)
        return submitted.astype(np.float64, copy=False)
