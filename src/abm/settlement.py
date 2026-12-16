"""Single-entry settlement against a market-maker counterparty."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from .population import TraderPopulation

FloatArray = NDArray[np.float64]


def _all_finite(values: FloatArray) -> bool:
    return math.isfinite(float(values.sum())) or bool(np.all(np.isfinite(values)))


@dataclass(frozen=True, slots=True)
class SettlementResult:
    executed_orders: FloatArray
    transaction_costs: FloatArray
    market_maker_cash: float
    market_maker_inventory: float


@dataclass(frozen=True, slots=True)
class SettlementEngine:
    transaction_cost_rate: float

    def __post_init__(self) -> None:
        if not 0 <= self.transaction_cost_rate < 1:
            raise ValueError("transaction_cost_rate must be in [0, 1)")

    def settle(
        self,
        *,
        population: TraderPopulation,
        submitted_orders: FloatArray,
        execution_price: float,
        market_maker_cash: float,
        market_maker_inventory: float,
        minimum_positions: FloatArray | None = None,
    ) -> SettlementResult:
        if population.cash.ndim != 1 or population.positions.shape != population.cash.shape:
            raise ValueError("population cash and positions must be matching vectors")
        if not _all_finite(population.cash):
            raise ValueError("cash must be finite")
        if not _all_finite(population.positions):
            raise ValueError("positions must be finite")
        if not _all_finite(submitted_orders):
            raise ValueError("submitted_orders must be finite")
        if population.cash.size and float(population.cash.min()) < 0.0:
            raise ValueError("population cash must be nonnegative")
        if submitted_orders.shape != population.cash.shape:
            raise ValueError("submitted_orders shape must match the population")
        if execution_price <= 0 or not math.isfinite(execution_price):
            raise ValueError("execution_price must be finite and positive")
        if market_maker_cash < 0 or not math.isfinite(market_maker_cash):
            raise ValueError("market-maker cash must be finite and nonnegative")
        if not math.isfinite(market_maker_inventory):
            raise ValueError("market-maker inventory must be finite")

        if minimum_positions is None:
            minimum_positions = np.zeros_like(population.positions)
        if minimum_positions.shape != population.positions.shape:
            raise ValueError("minimum_positions shape must match the population")
        if not _all_finite(minimum_positions):
            raise ValueError("minimum_positions must be finite")

        # Margin call: whatever the submitted direction, no position may end
        # the day below the leverage floor. This also clips sales that would
        # push a position through the floor.
        deficit = minimum_positions - population.positions
        executed = np.maximum(
            submitted_orders.astype(np.float64, copy=False),
            deficit,
        )
        buy_idx = np.flatnonzero(executed > 0.0)
        if buy_idx.size:
            unit_buy_cost = execution_price * (1.0 + self.transaction_cost_rate)
            executed[buy_idx] = np.minimum(executed[buy_idx], population.cash[buy_idx] / unit_buy_cost)
        if executed.size and float((population.positions + executed - minimum_positions).min()) < -1e-9:
            raise RuntimeError("margin call exceeds available trader cash")

        # If the counterparty runs out of cash for net purchases, scale the
        # voluntary part of the batch pro rata. Margin covers are excluded:
        # solvency enforcement takes precedence over counterparty rationing.
        has_covers = deficit.size > 0 and float(deficit.max()) > 0.0
        cost_mult = execution_price * self.transaction_cost_rate
        if not has_covers:
            transaction_costs = np.abs(executed) * execution_price * self.transaction_cost_rate
            discretionary_cash_delta = float((executed * execution_price + transaction_costs).sum())
            if discretionary_cash_delta < -market_maker_cash:
                scale = market_maker_cash / -discretionary_cash_delta
                executed = scale * executed
                transaction_costs = np.abs(executed) * execution_price * self.transaction_cost_rate
        else:
            mandatory_covers = np.maximum(deficit, 0.0)
            discretionary = executed - mandatory_covers
            discretionary_cash_delta = float(
                (discretionary * execution_price + np.abs(discretionary) * cost_mult).sum()
            )
            available_counterparty_cash = market_maker_cash + float(
                mandatory_covers.sum() * execution_price * (1.0 + self.transaction_cost_rate)
            )
            if discretionary_cash_delta < -available_counterparty_cash:
                scale = available_counterparty_cash / -discretionary_cash_delta
                executed = mandatory_covers + scale * discretionary
            transaction_costs = np.abs(executed) * execution_price * self.transaction_cost_rate

        trader_cash_delta = -executed * execution_price - transaction_costs
        cash_after = population.cash + trader_cash_delta
        positions_after = population.positions + executed
        cash_delta_sum = float(trader_cash_delta.sum())
        executed_sum = float(executed.sum())
        market_maker_cash_after = market_maker_cash - cash_delta_sum
        market_maker_inventory_after = market_maker_inventory - executed_sum
        # Compute and validate both sides before committing either account.
        if not (
            _all_finite(cash_after)
            and _all_finite(positions_after)
            and _all_finite(transaction_costs)
            and math.isfinite(market_maker_cash_after)
            and math.isfinite(market_maker_inventory_after)
        ):
            raise ValueError("settlement produced non-finite balances")
        min_cash_after = float(cash_after.min()) if cash_after.size else 0.0
        if min_cash_after < -1e-9 or market_maker_cash_after < -1e-9:
            raise RuntimeError("settlement would create negative cash")
        population.cash[:] = cash_after
        population.positions[:] = positions_after

        # Remove harmless floating-point crumbs before invariant checks.
        # Any negative dust within the [-1e-9, 0) acceptance window above must
        # also be clamped to 0.0 so the next day's nonnegativity guard holds.
        if min_cash_after < 1e-12:
            population.cash[(np.abs(population.cash) < 1e-12) | (population.cash < 0.0)] = 0.0
        population.positions[np.abs(population.positions) < 1e-12] = 0.0
        if abs(market_maker_cash_after) < 1e-9:
            market_maker_cash_after = 0.0
        if abs(market_maker_inventory_after) < 1e-9:
            market_maker_inventory_after = 0.0

        return SettlementResult(
            executed_orders=executed,
            transaction_costs=transaction_costs,
            market_maker_cash=market_maker_cash_after,
            market_maker_inventory=market_maker_inventory_after,
        )
