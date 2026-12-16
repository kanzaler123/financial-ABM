"""Cross-seed mechanism attribution for the Stage 1 artificial market."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .config import Stage1Config, load_stage1_config
from .harness import SimulationResult, run_stage1
from .manifest import canonical_json_bytes, sha256_file
from .platform_tuning import disable_power_throttling
from .runner import resolve_code_revision
from .stage1_freeze import verify_freeze_manifest

FloatArray = NDArray[np.float64]

PROTOCOL_KEYS = {
    "version", "stage", "purpose", "seeds", "excluded_development_seeds",
    "criteria", "minimum_burn_in_days", "minimum_evaluation_days",
}
CRITERION_NAMES = {
    "maximum_conservation_relative_error", "minimum_daily_volatility", "maximum_daily_volatility",
    "maximum_absolute_return_acf_1", "maximum_absolute_return_acf_1_20",
    "minimum_absolute_return_acf_1", "minimum_absolute_return_acf_5",
    "minimum_excess_kurtosis", "minimum_volume_absolute_return_correlation",
    "maximum_mean_absolute_log_price_gap", "minimum_value_only_volatility",
    "minimum_trend_only_volatility", "minimum_noise_only_volatility",
    "maximum_ablation_absolute_return_acf_1", "minimum_order_flow_imbalance_acf_1",
    "minimum_mean_spread_bps", "maximum_mean_spread_bps",
    "minimum_seed_pass_rate", "minimum_paired_seed_pass_rate",
    "minimum_news_channel_price_response_ratio", "minimum_agent_channel_price_response_ratio",
    "minimum_endogenous_tail_excess", "minimum_logit_strategy_turnover",
    "minimum_logit_fitness_alignment", "maximum_logit_daily_volatility",
}
SCENARIO_NAMES = (
    "full", "no_direct_news", "no_agent_information", "no_information_channels",
    "value_only", "trend_only", "noise_only", "no_logit",
    "no_activity_persistence", "independent_signals", "fixed_participation",
    "fixed_liquidity", "liquidity_stress", "concentrated_wealth",
    "garch_t_control", "logit_learning",
)
METRIC_NAMES = (
    "mean_return", "daily_volatility", "return_acf_1",
    "maximum_absolute_return_acf_1_20", "mean_absolute_return_acf_1_20",
    "absolute_return_acf_1", "absolute_return_acf_5", "absolute_return_acf_20", "absolute_return_acf_50",
    "excess_kurtosis", "volume_absolute_return_correlation", "volume_acf_1",
    "order_flow_imbalance_acf_1", "order_flow_imbalance_return_correlation",
    "mean_spread_bps", "mean_depth", "three_sigma_tail_fraction",
    "mean_absolute_log_price_gap", "maximum_drawdown", "bubble_day_fraction",
    "crash_day_fraction", "strategy_turnover", "final_wealth_gini",
    "price_cap_hits", "maximum_cash_relative_error", "maximum_share_relative_error",
    "return_skewness", "leverage_correlation", "learning_fitness_alignment",
)
_FULL_STRUCTURAL_ROWS: tuple[tuple[str, str], ...] = (
    ("Maximum absolute return ACF, lags 1–20", "maximum_absolute_return_acf_1_20"),
    ("Absolute-return ACF(5)", "absolute_return_acf_5"),
    ("Absolute-return ACF(20)", "absolute_return_acf_20"),
    ("Absolute-return ACF(50)", "absolute_return_acf_50"),
    ("Volume ACF(1)", "volume_acf_1"),
    ("OFI ACF(1)", "order_flow_imbalance_acf_1"),
    ("OFI-return correlation", "order_flow_imbalance_return_correlation"),
    ("Mean spread (bps)", "mean_spread_bps"),
    ("Three-sigma tail fraction", "three_sigma_tail_fraction"),
    ("Return skewness", "return_skewness"),
    ("Leverage correlation, r(t) vs |r|(t+1)", "leverage_correlation"),
    ("Crash-day fraction, r < -5%", "crash_day_fraction"),
    ("Bubble-day fraction, log gap > 10%", "bubble_day_fraction"),
    ("Maximum drawdown", "maximum_drawdown"),
    ("Final wealth Gini", "final_wealth_gini"),
)


@dataclass(frozen=True, slots=True)
class MechanismProtocol:
    version: str
    purpose: str
    seeds: tuple[int, ...]
    excluded_development_seeds: tuple[int, ...]
    criteria: Mapping[str, float]
    stage: str = "development"
    minimum_burn_in_days: int = 0
    minimum_evaluation_days: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "stage": self.stage,
            "purpose": self.purpose,
            "seeds": list(self.seeds),
            "excluded_development_seeds": list(self.excluded_development_seeds),
            "criteria": dict(self.criteria),
            "minimum_burn_in_days": self.minimum_burn_in_days,
            "minimum_evaluation_days": self.minimum_evaluation_days,
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "MechanismProtocol":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("mechanism protocol root must be a JSON object")
        missing = {"version", "purpose", "seeds", "excluded_development_seeds", "criteria"} - set(payload)
        unknown = set(payload) - PROTOCOL_KEYS
        if missing or unknown:
            raise ValueError(f"invalid mechanism protocol keys; missing={sorted(missing)}, unknown={sorted(unknown)}")
        if not isinstance(payload["criteria"], dict):
            raise TypeError("protocol criteria must be a JSON object")
        unknown_criteria = set(payload["criteria"]) - CRITERION_NAMES
        if unknown_criteria:
            raise ValueError(f"unknown mechanism criteria: {sorted(unknown_criteria)}")
        criteria = {str(name): float(value) for name, value in payload["criteria"].items()}
        if any(not np.isfinite(value) or value < 0.0 for value in criteria.values()):
            raise ValueError("protocol criteria must be finite and nonnegative")
        for rate_name in ("minimum_seed_pass_rate", "minimum_paired_seed_pass_rate"):
            if criteria.get(rate_name, 1.0) > 1.0:
                raise ValueError(f"{rate_name} must not exceed one")
        for name in ("seeds", "excluded_development_seeds"):
            values = payload[name]
            if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values):
                raise ValueError(f"protocol {name} must be an array of nonnegative integers")
        seeds = tuple(payload["seeds"])
        excluded = tuple(payload["excluded_development_seeds"])
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("protocol seeds must be nonempty and unique")
        if set(seeds) & set(excluded):
            raise ValueError("formal seeds must be disjoint from development seeds")
        for name in ("minimum_burn_in_days", "minimum_evaluation_days"):
            value = payload.get(name, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"protocol {name} must be a nonnegative integer")
        stage = str(payload.get("stage", "development"))
        if stage not in ("development", "formal"):
            raise ValueError("protocol stage must be development or formal")
        return cls(
            version=str(payload["version"]),
            purpose=str(payload["purpose"]),
            seeds=seeds,
            excluded_development_seeds=excluded,
            criteria=criteria,
            stage=stage,
            minimum_burn_in_days=payload.get("minimum_burn_in_days", 0),
            minimum_evaluation_days=payload.get("minimum_evaluation_days", 0),
        )


def _correlation(left: FloatArray, right: FloatArray) -> float:
    centered_left = left - float(left.mean())
    centered_right = right - float(right.mean())
    denominator = float(np.sqrt(np.dot(centered_left, centered_left) * np.dot(centered_right, centered_right)))
    return 0.0 if denominator <= 0 else float(np.dot(centered_left, centered_right) / denominator)


def _autocorrelation(values: FloatArray, lag: int) -> float:
    if lag < 1:
        raise ValueError("autocorrelation lag must be positive")
    return 0.0 if values.size <= lag + 1 else _correlation(values[:-lag], values[lag:])


def _lag_one_autocorrelation(values: FloatArray) -> float:
    return _autocorrelation(values, 1)


def _gini(values: FloatArray) -> float:
    if values.size == 0:
        raise ValueError("gini values must be nonempty")
    if np.any(values < -1e-6):
        raise ValueError("gini values contain material negative wealth")
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    if total <= 0:
        return 0.0
    ordered = np.sort(values)
    ranks = np.arange(1, ordered.size + 1, dtype=np.float64)
    return float(2.0 * np.dot(ranks, ordered) / (ordered.size * total) - (ordered.size + 1.0) / ordered.size)


def result_metrics(result: SimulationResult, burn_in_days: int = 0) -> dict[str, float]:
    if burn_in_days < 0 or burn_in_days >= result.volumes.size:
        raise ValueError("burn_in_days must be in [0, trading_days)")
    eval_slice = slice(burn_in_days, result.volumes.size)
    boundary_prices = result.prices[burn_in_days:]
    boundary_fundamentals = result.fundamentals[burn_in_days:]
    returns = np.diff(np.log(boundary_prices))
    volumes = result.volumes[eval_slice]
    ofi = result.order_flow_imbalance[eval_slice]
    spreads = result.spreads[eval_slice]
    depths = result.depths[eval_slice]
    closing_prices = boundary_prices[1:]
    closing_fundamentals = boundary_fundamentals[1:]
    expected_length = result.volumes.size - burn_in_days
    if any(arr.size != expected_length for arr in (returns, volumes, ofi, spreads, depths, closing_prices, closing_fundamentals)):
        raise ValueError("evaluation arrays are not aligned by trading day")
    volatility = float(np.std(returns, ddof=0))
    mean_ret = float(returns.mean())
    if volatility > 0:
        standardized = (returns - mean_ret) / volatility
        excess_kurtosis = float(np.mean(standardized**4) - 3.0)
        return_skewness = float(np.mean(standardized**3))
        three_sigma = float(np.mean(np.abs(returns - mean_ret) > 3.0 * volatility))
    else:
        excess_kurtosis = return_skewness = three_sigma = 0.0
    abs_returns = np.abs(returns)
    leverage_correlation = _correlation(returns[:-1], abs_returns[1:]) if returns.size > 1 and volatility > 0 else 0.0
    drawdowns = boundary_prices / np.maximum.accumulate(boundary_prices) - 1.0
    log_gap = np.log(closing_prices / closing_fundamentals)
    post_audits = [a for a in result.learning_audits if a.day > burn_in_days]
    final_wealth = result.final_agent_cash + result.final_agent_positions * result.prices[-1]
    initial_cash, initial_shares = float(result.total_cash[0]), float(result.total_shares[0])
    return_acf_values = np.array([_autocorrelation(returns, lag) for lag in range(1, 21)], dtype=np.float64)
    return {
        "mean_return": mean_ret,
        "daily_volatility": volatility,
        "return_acf_1": float(return_acf_values[0]),
        "maximum_absolute_return_acf_1_20": float(np.max(np.abs(return_acf_values))),
        "mean_absolute_return_acf_1_20": float(np.mean(np.abs(return_acf_values))),
        "absolute_return_acf_1": _autocorrelation(abs_returns, 1),
        "absolute_return_acf_5": _autocorrelation(abs_returns, 5),
        "absolute_return_acf_20": _autocorrelation(abs_returns, 20),
        "absolute_return_acf_50": _autocorrelation(abs_returns, 50),
        "excess_kurtosis": excess_kurtosis,
        "return_skewness": return_skewness,
        "leverage_correlation": leverage_correlation,
        "volume_absolute_return_correlation": _correlation(volumes, abs_returns),
        "volume_acf_1": _lag_one_autocorrelation(volumes),
        "order_flow_imbalance_acf_1": _lag_one_autocorrelation(ofi),
        "order_flow_imbalance_return_correlation": _correlation(ofi, returns),
        "mean_spread_bps": float(np.mean(spreads / closing_prices) * 1e4),
        "mean_depth": float(np.mean(depths)),
        "three_sigma_tail_fraction": three_sigma,
        "mean_absolute_log_price_gap": float(np.mean(np.abs(log_gap))),
        "maximum_drawdown": float(-np.min(drawdowns)),
        "bubble_day_fraction": float(np.mean(log_gap > 0.10)),
        "crash_day_fraction": float(np.mean(returns < -0.05)),
        "strategy_turnover": float(sum(a.updated_agents for a in post_audits)),
        "final_wealth_gini": _gini(final_wealth),
        "learning_fitness_alignment": (
            float(np.mean([
                int(int(np.argmax(a.choice_probabilities)) == int(np.argmax(a.mean_fitness_by_strategy)))
                for a in post_audits
            ]))
            if post_audits
            else 1.0
        ),
        "price_cap_hits": float(sum(int(a.price_cap_hit) for a in result.daily_audits)),
        "maximum_cash_relative_error": float(np.max(np.abs(result.total_cash - initial_cash)) / initial_cash),
        "maximum_share_relative_error": float(np.max(np.abs(result.total_shares - initial_shares)) / initial_shares),
    }


def build_scenarios(config: Stage1Config) -> dict[str, Stage1Config]:
    """Create one-variable or clearly labelled mechanism controls."""
    no_agent_info = {
        "value_sensitivity": 0.0,
        "value_update_rate": 0.0,
        "initial_subjective_value_dispersion": 0.0,
        "information_response_dispersion": 0.0,
    }
    return {
        "full": config,
        "no_direct_news": replace(config, public_news_price_pass_through=0.0),
        "no_agent_information": replace(config, **no_agent_info),
        "no_information_channels": replace(config, public_news_price_pass_through=0.0, **no_agent_info),
        "value_only": replace(config, strategy_shares={"value": 1.0, "trend": 0.0, "noise": 0.0}, learning_enabled=False),
        "trend_only": replace(config, strategy_shares={"value": 0.0, "trend": 1.0, "noise": 0.0}, learning_enabled=False),
        "noise_only": replace(config, strategy_shares={"value": 0.0, "trend": 0.0, "noise": 1.0}, learning_enabled=False),
        "no_logit": replace(config, learning_enabled=False),
        "no_activity_persistence": replace(config, activity_persistence=0.0, activity_shock_scale=0.0),
        "independent_signals": replace(config, common_signal_correlation=0.0),
        "fixed_participation": replace(
            config, base_activity_rate=1.0, activity_rate_dispersion=0.0,
            activity_volatility_sensitivity=0.0, activity_signal_sensitivity=0.0,
            activity_persistence=0.0, activity_shock_scale=0.0,
        ),
        "fixed_liquidity": replace(config, liquidity_volatility_sensitivity=0.0, minimum_liquidity_fraction=1.0),
        "liquidity_stress": replace(
            config, liquidity_volatility_sensitivity=2.0, liquidity_stress_threshold=0.0,
            minimum_liquidity_fraction=0.25, depth_resilience=0.08,
        ),
        "concentrated_wealth": replace(config, initial_wealth_dispersion=1.0),
        "garch_t_control": replace(
            config, fundamental_process="garch_t", fundamental_shock_df=5.5,
            fundamental_arch=0.11, fundamental_garch=0.88,
        ),
        "logit_learning": replace(config, learning_enabled=True),
    }


def _summarize(rows: Sequence[Mapping[str, float | int | str]]) -> dict[str, dict[str, dict[str, float]]]:
    scenario_names = tuple(dict.fromkeys(str(row["scenario"]) for row in rows))
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for scenario in scenario_names:
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        summary[scenario] = {}
        for metric in METRIC_NAMES:
            values = np.array([float(row[metric]) for row in scenario_rows], dtype=np.float64)
            summary[scenario][metric] = {
                "median": float(np.median(values)),
                "q10": float(np.quantile(values, 0.10)),
                "q90": float(np.quantile(values, 0.90)),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            }
    return summary


def evaluate_gate(
    summary: Mapping[str, Mapping[str, Mapping[str, float]]],
    criteria: Mapping[str, float],
    rows: Sequence[Mapping[str, float | int | str]] | None = None,
    scenario_configs: Mapping[str, Stage1Config] | None = None,
) -> dict[str, object]:
    missing_scenarios = set(SCENARIO_NAMES) - set(summary)
    if missing_scenarios:
        raise ValueError(f"mechanism summary is missing scenarios: {sorted(missing_scenarios)}")
    if rows is None or not rows:
        raise ValueError("mechanism gate requires nonempty per-seed evidence")
    seeds = tuple(sorted({row.get("seed") for row in rows}, key=str))
    _validate_checkpoint_rows(rows, seeds)
    if len(rows) != len(SCENARIO_NAMES) * len(seeds):
        raise ValueError("mechanism per-seed evidence must contain the complete scenario matrix")
    if summary != _summarize(rows):
        raise ValueError("mechanism summary disagrees with per-seed evidence")

    full = summary["full"]
    median = lambda scenario, metric: float(summary[scenario][metric]["median"])  # noqa: E731
    crit = lambda name, default: float(criteria.get(name, default))  # noqa: E731
    min_pass = crit("minimum_seed_pass_rate", 0.8)
    min_paired = crit("minimum_paired_seed_pass_rate", 0.8)
    rows_by_scenario = {s: [r for r in rows if r["scenario"] == s] for s in SCENARIO_NAMES}
    evidence: dict[str, dict[str, object]] = {}

    def scenario_ev(
        name: str, scenario: str, predicate: Callable[[Mapping[str, float | int | str]], bool],
        *, observed: float, threshold: object,
    ) -> bool:
        scenario_rows = rows_by_scenario[scenario]
        if not scenario_rows:
            raise ValueError(f"mechanism rows are missing scenario {scenario}")
        outcomes = {int(r["seed"]): bool(predicate(r)) for r in scenario_rows}
        pass_rate = float(np.mean(tuple(outcomes.values())))
        evidence[name] = {
            "kind": "scenario", "scenario": scenario, "observed": observed, "threshold": threshold,
            "pass_rate": pass_rate, "required_pass_rate": min_pass,
            "passed_seeds": [s for s, ok in outcomes.items() if ok],
            "failed_seeds": [s for s, ok in outcomes.items() if not ok],
        }
        return pass_rate >= min_pass

    def paired_ev(kind: str, name: str, left_s: str, right_s: str, metric: str, threshold: float) -> bool:
        left = {int(r["seed"]): float(r[metric]) for r in rows_by_scenario[left_s]}
        right = {int(r["seed"]): float(r[metric]) for r in rows_by_scenario[right_s]}
        if not left or set(left) != set(right):
            raise ValueError(f"paired scenarios {left_s} and {right_s} must use identical seeds")
        if kind == "ratio":
            vals = {s: right[s] / max(abs(left[s]), 1e-12) for s in sorted(left)}
            keys = ("paired_ratio", "baseline_scenario", "ablated_scenario", "median_ratio")
        else:
            vals = {s: left[s] - right[s] for s in sorted(left)}
            keys = ("paired_difference", "stronger_scenario", "weaker_scenario", "median_difference")
        outcomes = {s: v >= threshold for s, v in vals.items()}
        pass_rate = float(np.mean(tuple(outcomes.values())))
        med_val = float(np.median(tuple(vals.values())))
        evidence[name] = {
            "kind": keys[0], keys[1]: left_s, keys[2]: right_s, "metric": metric,
            keys[3]: med_val, "threshold": threshold, "pass_rate": pass_rate,
            "required_pass_rate": min_paired, "per_seed": {str(s): v for s, v in vals.items()},
            "passed_seeds": [s for s, ok in outcomes.items() if ok],
            "failed_seeds": [s for s, ok in outcomes.items() if not ok],
        }
        return pass_rate >= min_paired and med_val >= threshold

    min_vol, max_vol = crit("minimum_daily_volatility", 0.005), crit("maximum_daily_volatility", 0.04)
    max_acf1, max_acf20 = crit("maximum_absolute_return_acf_1", 0.15), crit("maximum_absolute_return_acf_1_20", 0.20)
    min_abs1, min_abs5 = crit("minimum_absolute_return_acf_1", 0.03), crit("minimum_absolute_return_acf_5", 0.01)
    min_kurt = crit("minimum_excess_kurtosis", 0.10)
    min_vcorr = crit("minimum_volume_absolute_return_correlation", 0.10)
    max_gap = crit("maximum_mean_absolute_log_price_gap", 0.10)
    news_thr = crit("minimum_news_channel_price_response_ratio", 1.0)
    agent_thr = crit("minimum_agent_channel_price_response_ratio", 1.0)
    ablation_acf = crit("maximum_ablation_absolute_return_acf_1", 0.35)
    min_sp, max_sp = crit("minimum_mean_spread_bps", 1.0), crit("maximum_mean_spread_bps", 25.0)
    min_turn, min_align = crit("minimum_logit_strategy_turnover", 1.0), crit("minimum_logit_fitness_alignment", 0.99)
    max_logit_vol = crit("maximum_logit_daily_volatility", 0.04)
    min_ofi = crit("minimum_order_flow_imbalance_acf_1", 0.05)
    max_cons = crit("maximum_conservation_relative_error", 1e-8)

    bounded = ("value_only", "trend_only", "noise_only", "independent_signals",
               "fixed_participation", "fixed_liquidity", "liquidity_stress")
    strat_min = {
        "value_only": crit("minimum_value_only_volatility", 0.001),
        "trend_only": crit("minimum_trend_only_volatility", 0.002),
        "noise_only": crit("minimum_noise_only_volatility", 0.003),
    }

    vol_ok = scenario_ev(
        "full_volatility_in_daily_range", "full",
        lambda r: min_vol <= float(r["daily_volatility"]) <= max_vol,
        observed=median("full", "daily_volatility"), threshold={"minimum": min_vol, "maximum": max_vol},
    )
    acf_ok = scenario_ev(
        "full_return_autocorrelation_near_zero_across_lags", "full",
        lambda r: abs(float(r["return_acf_1"])) <= max_acf1 and float(r["maximum_absolute_return_acf_1_20"]) <= max_acf20,
        observed=median("full", "maximum_absolute_return_acf_1_20"), threshold=max_acf20,
    )
    clust_ok = scenario_ev(
        "full_volatility_clustering_has_decay", "full",
        lambda r: float(r["absolute_return_acf_1"]) >= min_abs1 and float(r["absolute_return_acf_5"]) >= min_abs5
        and float(r["absolute_return_acf_20"]) < float(r["absolute_return_acf_1"]),
        observed=median("full", "absolute_return_acf_1"), threshold=min_abs1,
    )
    tail_ok = scenario_ev(
        "full_heavier_than_gaussian", "full",
        lambda r: float(r["excess_kurtosis"]) >= min_kurt,
        observed=median("full", "excess_kurtosis"), threshold=min_kurt,
    )
    vcorr_ok = scenario_ev(
        "full_volume_volatility_relation_positive", "full",
        lambda r: float(r["volume_absolute_return_correlation"]) >= min_vcorr,
        observed=median("full", "volume_absolute_return_correlation"), threshold=min_vcorr,
    )
    gap_ok = scenario_ev(
        "full_price_discovery_bounded", "full",
        lambda r: float(r["mean_absolute_log_price_gap"]) <= max_gap,
        observed=median("full", "mean_absolute_log_price_gap"), threshold=max_gap,
    )
    endo_tail_ok = paired_ev(
        "diff", "endogenous_liquidity_feedback_increases_tail_weight", "full", "fixed_liquidity",
        "excess_kurtosis", crit("minimum_endogenous_tail_excess", 0.0),
    )
    pub_marg = paired_ev("ratio", "public_news_marginal_response", "full", "no_direct_news", "mean_absolute_log_price_gap", news_thr)
    pub_ind = paired_ev("ratio", "public_news_independent_response", "no_agent_information", "no_information_channels", "mean_absolute_log_price_gap", news_thr)
    ag_marg = paired_ev("ratio", "agent_information_marginal_response", "full", "no_agent_information", "mean_absolute_log_price_gap", agent_thr)
    ag_ind = paired_ev("ratio", "agent_information_independent_response", "no_direct_news", "no_information_channels", "mean_absolute_log_price_gap", agent_thr)
    empty_ok = paired_ev("ratio", "empty_information_baseline_is_weakest_discovery", "full", "no_information_channels", "mean_absolute_log_price_gap", 1.0)
    single_ok = all([
        scenario_ev(
            f"{s}_remains_active", s, lambda r, m=m: float(r["daily_volatility"]) >= m,
            observed=median(s, "daily_volatility"), threshold=m,
        )
        for s, m in strat_min.items()
    ])
    ablation_ok = all([
        scenario_ev(
            f"{s}_avoids_pathological_return_predictability", s, lambda r: abs(float(r["return_acf_1"])) <= ablation_acf,
            observed=abs(median(s, "return_acf_1")), threshold=ablation_acf,
        )
        for s in bounded
    ])
    spread_ok = scenario_ev(
        "spread_and_depth_are_finite", "full",
        lambda r: min_sp <= float(r["mean_spread_bps"]) <= max_sp and float(r["mean_depth"]) > 0.0,
        observed=median("full", "mean_spread_bps"), threshold={"minimum": min_sp, "maximum": max_sp},
    )
    stress_ok = paired_ev("diff", "liquidity_stress_increases_clustering", "liquidity_stress", "full", "absolute_return_acf_1", 0.0)
    logit_ok = scenario_ev(
        "logit_imitation_fires_and_tracks_fitness", "logit_learning",
        lambda r: float(r["strategy_turnover"]) >= min_turn and float(r["learning_fitness_alignment"]) >= min_align,
        observed=median("logit_learning", "strategy_turnover"), threshold=min_turn,
    )
    ofi_ok = scenario_ev(
        "persistent_order_flow_is_observable", "full",
        lambda r: float(r["order_flow_imbalance_acf_1"]) >= min_ofi,
        observed=median("full", "order_flow_imbalance_acf_1"), threshold=min_ofi,
    )
    logit_active_ok = scenario_ev(
        "logit_market_remains_active_and_bounded", "logit_learning",
        lambda r: min_vol <= float(r["daily_volatility"]) <= max_logit_vol and float(r["price_cap_hits"]) == 0.0,
        observed=median("logit_learning", "daily_volatility"), threshold={"minimum": min_vol, "maximum": max_logit_vol},
    )

    checks = {
        "full_runs_without_price_cap": float(full["price_cap_hits"]["maximum"]) == 0.0,
        "cash_conservation": all(float(m["maximum_cash_relative_error"]["maximum"]) <= max_cons for m in summary.values()),
        "share_conservation": all(float(m["maximum_share_relative_error"]["maximum"]) <= max_cons for m in summary.values()),
        "full_volatility_in_daily_range": min_vol <= median("full", "daily_volatility") <= max_vol and vol_ok,
        "full_return_autocorrelation_near_zero_across_lags": (
            abs(median("full", "return_acf_1")) <= max_acf1
            and median("full", "maximum_absolute_return_acf_1_20") <= max_acf20 and acf_ok
        ),
        "full_volatility_clustering_has_decay": (
            median("full", "absolute_return_acf_1") >= min_abs1
            and median("full", "absolute_return_acf_5") >= min_abs5
            and median("full", "absolute_return_acf_20") < median("full", "absolute_return_acf_1") and clust_ok
        ),
        "full_heavier_than_gaussian": median("full", "excess_kurtosis") >= min_kurt and tail_ok,
        "endogenous_liquidity_feedback_increases_tail_weight": endo_tail_ok,
        "full_volume_volatility_relation_positive": median("full", "volume_absolute_return_correlation") >= min_vcorr and vcorr_ok,
        "full_price_discovery_bounded": median("full", "mean_absolute_log_price_gap") <= max_gap and gap_ok,
        "public_news_channel_has_paired_price_response": pub_marg and pub_ind,
        "agent_information_channel_has_paired_price_response": ag_marg and ag_ind,
        "empty_information_baseline_is_weakest_discovery": empty_ok,
        "single_strategy_markets_remain_active": all(median(s, "daily_volatility") >= m for s, m in strat_min.items()) and single_ok,
        "ablations_avoid_pathological_return_predictability": all(abs(median(s, "return_acf_1")) <= ablation_acf for s in bounded) and ablation_ok,
        "fixed_population_has_no_strategy_turnover": median("full", "strategy_turnover") == 0.0 and median("no_logit", "strategy_turnover") == 0.0,
        "logit_imitation_fires_and_tracks_fitness": (
            median("logit_learning", "strategy_turnover") >= min_turn
            and median("logit_learning", "learning_fitness_alignment") >= min_align and logit_ok
        ),
        "logit_market_remains_active_and_bounded": logit_active_ok,
        "persistent_order_flow_is_observable": median("full", "order_flow_imbalance_acf_1") >= min_ofi and ofi_ok,
        "spread_and_depth_are_finite": min_sp <= median("full", "mean_spread_bps") <= max_sp and float(full["mean_depth"]["minimum"]) > 0.0 and spread_ok,
        "liquidity_stress_increases_clustering": median("liquidity_stress", "absolute_return_acf_1") > median("full", "absolute_return_acf_1") and stress_ok,
        "garch_control_is_labelled_exogenous": (
            scenario_configs is not None
            and scenario_configs["full"].fundamental_process != "garch_t"
            and scenario_configs["garch_t_control"].fundamental_process == "garch_t"
        ),
    }
    return {
        "checks": checks,
        "evidence": evidence,
        "minimum_seed_pass_rate": min_pass,
        "minimum_paired_seed_pass_rate": min_paired,
        "passed_checks": sum(bool(v) for v in checks.values()),
        "total_checks": len(checks),
        "passed": all(checks.values()),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, float | int | str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=("scenario", "seed", *METRIC_NAMES))
        writer.writeheader()
        writer.writerows(rows)


def _write_gate_evidence_csv(path: Path, evidence: Mapping[str, Mapping[str, object]]) -> None:
    fieldnames = ("check", "kind", "comparison", "observed", "threshold", "pass_rate", "required_pass_rate", "failed_seeds")
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        for name, item in evidence.items():
            if item.get("scenario") is not None:
                comparison = str(item["scenario"])
            elif item.get("baseline_scenario") is not None:
                comparison = f"{item.get('baseline_scenario')} -> {item.get('ablated_scenario')}"
            else:
                comparison = f"{item.get('stronger_scenario')} - {item.get('weaker_scenario')}"
            observed = item.get("observed", item.get("median_ratio", item.get("median_difference")))
            writer.writerow({
                "check": name,
                "kind": item.get("kind"),
                "comparison": comparison,
                "observed": json.dumps(observed, sort_keys=True),
                "threshold": json.dumps(item.get("threshold"), sort_keys=True),
                "pass_rate": item.get("pass_rate"),
                "required_pass_rate": item.get("required_pass_rate"),
                "failed_seeds": ";".join(str(seed) for seed in item.get("failed_seeds", [])),
            })


def _write_figure(path: Path, rows: Sequence[Mapping[str, float | int | str]]) -> None:
    import matplotlib.pyplot as plt

    scenarios = tuple(dict.fromkeys(str(row["scenario"]) for row in rows))
    displayed = tuple(
        name for name in (
            "full", "no_direct_news", "no_agent_information", "no_information_channels",
            "value_only", "trend_only", "noise_only", "independent_signals",
            "fixed_participation", "fixed_liquidity", "liquidity_stress", "garch_t_control",
        )
        if name in scenarios
    )
    panels = (
        ("daily_volatility", "Daily volatility"),
        ("maximum_absolute_return_acf_1_20", "Maximum |return ACF|, lags 1–20"),
        ("absolute_return_acf_1", "|Return| ACF(1)"),
        ("absolute_return_acf_20", "|Return| ACF(20)"),
        ("excess_kurtosis", "Excess kurtosis"),
        ("mean_spread_bps", "Mean spread (bps)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    for axis, (metric, title) in zip(axes.flat, panels, strict=True):
        values = [[float(row[metric]) for row in rows if row["scenario"] == s] for s in displayed]
        axis.boxplot(values, tick_labels=displayed, showfliers=False)
        axis.axhline(0.0, color="#888888", linewidth=0.8)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=28)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Stage 1 mechanism attribution across frozen seeds", fontsize=15)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_markdown(
    path: Path,
    *,
    protocol: MechanismProtocol,
    summary: Mapping[str, Mapping[str, Mapping[str, float]]],
    gate: Mapping[str, object],
) -> None:
    lines = [
        "# Stage 1 mechanism validation", "",
        f"- Protocol: `{protocol.version}`",
        f"- Frozen seeds: `{len(protocol.seeds)}`",
        f"- Decision: `{'PASS' if gate['passed'] else 'FAIL'}`", "",
        "## Gate checks", "",
        *(f"- [{'x' if passed else ' '}] `{name}`" for name, passed in gate["checks"].items()),
        "", "## Gate evidence", "",
        "| Check | Observed | Threshold | Pass rate | Failed seeds |",
        "|---|---:|---:|---:|---|",
    ]
    for name, item in gate.get("evidence", {}).items():
        observed = item.get("observed", item.get("median_ratio", item.get("median_difference")))
        failed = ", ".join(str(seed) for seed in item.get("failed_seeds", [])) or "none"
        lines.append(
            f"| `{name}` | `{json.dumps(observed, sort_keys=True)}` "
            f"| `{json.dumps(item.get('threshold'), sort_keys=True)}` "
            f"| {float(item.get('pass_rate', 1.0)):.1%} | {failed} |"
        )
    lines.extend([
        "", "## Scenario medians", "",
        "| Scenario | Volatility | Return ACF | |Return| ACF | Excess kurtosis | Volume-|return| corr | Price gap |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {scenario} | {m['daily_volatility']['median']:.6f} | {m['return_acf_1']['median']:.6f} "
            f"| {m['absolute_return_acf_1']['median']:.6f} | {m['excess_kurtosis']['median']:.6f} "
            f"| {m['volume_absolute_return_correlation']['median']:.6f} | {m['mean_absolute_log_price_gap']['median']:.6f} |"
            for scenario, m in summary.items()
        ),
        "", "## Full-market structural metrics", "",
        "| Metric | Median |", "|---|---:|",
        *(f"| {label} | {summary['full'][key]['median']:.6f} |" for label, key in _FULL_STRUCTURAL_ROWS),
        "",
        "The GARCH-t scenario is an explicitly exogenous stress control. "
        "It is not counted as evidence that Agent interaction generated fat tails or volatility clustering.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _run_metric_task(task: tuple[str, dict[str, object], int]) -> dict[str, float | int | str]:
    scenario_name, config_payload, seed = task
    seeded_config = replace(Stage1Config.from_dict(config_payload), seed=seed)
    result = run_stage1(seeded_config)
    return {"scenario": scenario_name, "seed": seed, **result_metrics(result, burn_in_days=seeded_config.burn_in_days)}


def _protocol_identity(config: Stage1Config, protocol: MechanismProtocol) -> str:
    package_root = Path(__file__).resolve().parent
    payload = {
        "config": config.to_dict(),
        "protocol": protocol.to_dict(),
        "scenarios": list(SCENARIO_NAMES),
        "implementation_sha256": {
            path.relative_to(package_root).as_posix(): sha256_file(path)
            for path in sorted(package_root.rglob("*.py"))
        },
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _load_checkpoint(path: Path, expected_identity: str) -> list[dict[str, float | int | str]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0.0":
        raise ValueError("unsupported checkpoint schema")
    if payload.get("identity") != expected_identity:
        raise ValueError("checkpoint identity does not match config and protocol")
    rows = payload.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("checkpoint rows must be a JSON array of objects")
    return [dict(row) for row in rows]


def _validate_checkpoint_rows(rows: Sequence[Mapping[str, float | int | str]], seeds: Sequence[int]) -> None:
    seen: set[tuple[str, int]] = set()
    for row in rows:
        scenario, seed = row.get("scenario"), row.get("seed")
        if scenario not in SCENARIO_NAMES or type(seed) is not int or seed not in seeds:
            raise ValueError("checkpoint contains an unknown scenario or seed")
        key = (str(scenario), seed)
        if key in seen:
            raise ValueError("checkpoint contains duplicate scenario/seed rows")
        seen.add(key)
        for name in METRIC_NAMES:
            value = row.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"checkpoint metric {name} must be present and finite")


def _write_checkpoint(path: Path, identity: str, rows: Sequence[Mapping[str, float | int | str]]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps({"schema_version": "1.0.0", "identity": identity, "rows": list(rows)},
                   indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def run_protocol(
    config: Stage1Config,
    protocol: MechanismProtocol,
    *,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    workers: int = 1,
) -> tuple[list[dict[str, float | int | str]], dict[str, dict[str, dict[str, float]]], dict[str, object]]:
    if config.burn_in_days < protocol.minimum_burn_in_days:
        raise ValueError("config burn_in_days is below the protocol minimum")
    if config.trading_days - config.burn_in_days < protocol.minimum_evaluation_days:
        raise ValueError("config evaluation period is below the protocol minimum")
    if workers < 1:
        raise ValueError("workers must be positive")
    scenario_configs = build_scenarios(config)
    if tuple(scenario_configs) != SCENARIO_NAMES:
        raise ValueError("mechanism scenario set does not match the protocol")
    identity = _protocol_identity(config, protocol)
    if resume and checkpoint_path is None:
        raise ValueError("resume requires a checkpoint path")
    rows = _load_checkpoint(checkpoint_path, identity) if resume and checkpoint_path is not None else []
    _validate_checkpoint_rows(rows, protocol.seeds)
    completed = {(str(row["scenario"]), int(row["seed"])) for row in rows}
    tasks = [
        (name, cfg.to_dict(), seed)
        for name, cfg in scenario_configs.items()
        for seed in protocol.seeds
        if (name, seed) not in completed
    ]

    def record(row: dict[str, float | int | str]) -> None:
        rows.append(row)
        rows.sort(key=lambda item: (SCENARIO_NAMES.index(str(item["scenario"])), int(item["seed"])))
        if checkpoint_path is not None:
            _write_checkpoint(checkpoint_path, identity, rows)

    if workers == 1:
        for task in tasks:
            record(_run_metric_task(task))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=disable_power_throttling) as executor:
            futures = {executor.submit(_run_metric_task, task): task for task in tasks}
            for future in as_completed(futures):
                record(future.result())

    expected_tasks = len(SCENARIO_NAMES) * len(protocol.seeds)
    if len(rows) != expected_tasks or len(completed | {(str(r["scenario"]), int(r["seed"])) for r in rows}) != expected_tasks:
        raise RuntimeError("mechanism task matrix is incomplete or duplicated")
    summary = _summarize(rows)
    gate = evaluate_gate(summary, protocol.criteria, rows, scenario_configs)
    return rows, summary, gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="independent simulation processes (default: 1)")
    parser.add_argument("--resume", action="store_true", help="resume an output directory containing a matching checkpoint")
    parser.add_argument("--freeze-manifest", type=Path, help="required matching SHA-256 manifest for a formal protocol")
    parser.add_argument("--unseal-formal", action="store_true", help="explicitly authorize execution of reserved formal seeds")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    disable_power_throttling()
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    if args.resume and not args.output.is_dir():
        raise FileNotFoundError(args.output)
    config = load_stage1_config(args.config)
    protocol = MechanismProtocol.from_json(args.protocol)
    freeze_verification: dict[str, object] | None = None
    if protocol.stage == "formal":
        if not args.unseal_formal:
            raise PermissionError("formal protocol requires explicit --unseal-formal")
        if args.freeze_manifest is None:
            raise ValueError("formal protocol requires --freeze-manifest")
        freeze_verification = verify_freeze_manifest(
            args.freeze_manifest, project_root=Path.cwd(),
            formal_config=args.config, formal_protocol=args.protocol,
        )
    elif args.unseal_formal or args.freeze_manifest is not None:
        raise ValueError("formal unseal options cannot be used with a development protocol")
    try:
        import matplotlib.pyplot as _pyplot
        del _pyplot
    except ImportError as exc:
        raise ImportError(
            "Stage 1 validation requires plotting dependencies; install auditable-market-abm[plot] before running validation"
        ) from exc
    args.output.mkdir(parents=True, exist_ok=args.resume)
    rows, summary, gate = run_protocol(
        config, protocol, checkpoint_path=args.output / "checkpoint.json", resume=args.resume, workers=args.workers,
    )
    report = {
        "schema_version": "1.0.0",
        "protocol": protocol.to_dict(),
        "config": config.to_dict(),
        "code_revision": resolve_code_revision(),
        "freeze_verification": freeze_verification,
        "summary": summary,
        "gate": gate,
    }
    (args.output / "mechanism_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    _write_csv(args.output / "per_seed_metrics.csv", rows)
    _write_gate_evidence_csv(args.output / "gate_evidence.csv", gate.get("evidence", {}))
    _write_figure(args.output / "mechanism_attribution.png", rows)
    _write_markdown(args.output / "mechanism_report.md", protocol=protocol, summary=summary, gate=gate)
    final_pass = bool(
        protocol.stage == "formal" and freeze_verification is not None
        and freeze_verification.get("verified") and gate["passed"]
    )
    final_decision = {
        "schema_version": "1.0.0",
        "decision": (
            "PASS_STAGE1_FORMAL_ACCEPTANCE" if final_pass
            else ("FAIL_STAGE1_FORMAL_ACCEPTANCE" if protocol.stage == "formal" else "DEVELOPMENT_EVIDENCE_ONLY")
        ),
        "protocol": protocol.version,
        "protocol_stage": protocol.stage,
        "stage1_complete": final_pass,
        "may_enter_stage2": final_pass,
        "passed_checks": gate["passed_checks"],
        "total_checks": gate["total_checks"],
        "formal_seeds": len(protocol.seeds) if protocol.stage == "formal" else 0,
        "scenarios_per_seed": len(SCENARIO_NAMES),
        "simulations": len(rows),
        "freeze_verification": freeze_verification,
        "formal_report": str(args.output / "mechanism_report.json"),
    }
    (args.output / "final_decision.json").write_text(
        json.dumps(final_decision, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "passed": gate["passed"],
        "passed_checks": gate["passed_checks"],
        "total_checks": gate["total_checks"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
