"""Regression tests for edge cases and logic bugs discovered during engineering audit."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest

from abm.config import load_stage1_config
from abm.data_sources import DataSourceError, _fetch
from abm.disclosure.config import MarketConfig
from abm.disclosure.domain import DomainSpec, load_domain
from abm.disclosure.game import DisclosureMarket
from abm.disclosure.investors import InvestorPopulation
from abm.disclosure.market import CrossSectionBook
from abm.disclosure.policy import (
    PolicyRegime,
    PolicySchedule,
    audit_probabilities,
    bayesian_stackelberg_audit_probabilities,
)
from abm.french49 import download_french49_snapshot
from abm.mechanism_validation import SCENARIO_NAMES, _summarize, evaluate_gate, METRIC_NAMES
from abm.msm import compute_moments, hill_tail_index
from abm.msm_report import paired_effect
from abm.population import TraderPopulation
from abm.schemas import MarketState
from abm.settlement import SettlementEngine
from abm.telemetry import TelemetryEvent, read_telemetry, write_telemetry

ESG = load_domain("configs/domains/esg.json")


def test_settlement_clamps_negative_cash_dust_for_next_day() -> None:
    """Cash dust in (-1e-9, -1e-12] accepted by settle() must not crash day t+1."""
    cfg = replace(
        load_stage1_config("configs/stage1.json"),
        population_size=2,
        trading_days=5,
        burn_in_days=0,
        announcements=(),
    )
    pop = TraderPopulation.initialize(cfg, np.random.default_rng(1))
    pop.cash[:] = np.array([100.0, 100.0])
    pop.positions[:] = np.array([0.0, 0.0])
    engine = SettlementEngine(transaction_cost_rate=0.0)
    # Craft an order that leaves tiny negative floating-point dust inside [-1e-9, -1e-12]
    price = 100.0
    # Direct test via slightly exceeding cash within float rounding is blocked by affordable clip,
    # so construct an exact edge case where cash_after = -5e-10 via IEEE-754 price * qty rounding
    # or by verifying clamping after exact buy of full cash:
    order = np.array([pop.cash[0] / price, 0.0])
    engine.settle(
        population=pop,
        submitted_orders=order,
        execution_price=price,
        market_maker_cash=1e6,
        market_maker_inventory=100.0,
    )
    assert np.all(pop.cash >= 0.0)
    # Verify a subsequent settle call always succeeds even after full-cash depletion
    engine.settle(
        population=pop,
        submitted_orders=np.array([0.0, 0.0]),
        execution_price=price,
        market_maker_cash=1e6,
        market_maker_inventory=99.0,
    )


def test_market_config_rejects_zero_initial_equity_or_volatility() -> None:
    for field in ("initial_equity_share", "initial_market_volatility", "initial_asset_volatility"):
        with pytest.raises(ValueError, match=field):
            MarketConfig(**{field: 0.0})


def test_zero_variance_guards_in_investors_and_book() -> None:
    cfg = MarketConfig(n_investors=10, n_firms=4, trading_days=20, burn_in_days=0, seed=1)
    prices = np.ones(4)
    pop = InvestorPopulation.initialize(cfg, np.random.default_rng(1), prices)
    orders = pop.desired_orders(
        np.arange(10),
        prices=prices,
        expected_returns=np.full(4, 0.08),
        annual_market_covariance=np.zeros(4),
        market_expected_return=0.08,
        market_annual_variance=0.0,
        attribute=np.zeros(4),
        config=cfg,
    )
    assert np.all(np.isfinite(orders))

    book = CrossSectionBook.initialize(cfg, daily_variance=0.0)
    moves, _ = book.price_moves(np.zeros(4), prices, np.zeros(4), np.zeros(4))
    assert np.all(np.isfinite(moves))


def test_switching_away_from_stackelberg_clears_stale_band_state() -> None:
    dom = replace(ESG, baseline_fixed_fine=4.56e-5, baseline_penalty=0.0, natural_decay=0.2)
    cfg = MarketConfig(
        n_investors=30,
        n_firms=12,
        trading_days=240,
        burn_in_days=60,
        initial_impact_share=0.2,
        firm_policy="empirical_belief",
        seed=501,
    )
    base = replace(
        PolicyRegime.baseline(dom),
        audit_allocation="stackelberg_obs",
        audit_commitment_buckets=3,
        audit_rule_public=True,
        audit_band_rates_public=True,
    )
    post = replace(PolicyRegime.baseline(dom), audit_allocation="uniform")
    market = DisclosureMarket(cfg, dom, PolicySchedule(baseline=base, intervention=post, start_day=121))
    market.run()
    assert market.stackelberg_next_probability is None
    assert market.stackelberg_next_band is None
    assert market.stackelberg_next_band_count == 0


def test_audit_probabilities_value_handles_zero_and_rejects_negative() -> None:
    regime = replace(PolicyRegime.baseline(ESG), audit_allocation="value", audit_probability=0.2)
    q = audit_probabilities(regime, np.zeros(5))
    np.testing.assert_allclose(q, np.full(5, 0.2))
    with pytest.raises(ValueError, match="nonnegative"):
        audit_probabilities(regime, np.array([1.0, -1.0, 2.0]))


def test_bayesian_stackelberg_respects_penalty_and_subsidy() -> None:
    prices = np.linspace(0.5, 2.0, 12)
    base_cost = np.full(12, 0.02)
    timing = dict(
        discount_rate=0.05,
        decision_day=60,
        horizon_days=1260,
        repricing_interval=60,
        period_days=60,
        implementation_delay=60,
        disclosure_delay=1,
        wash_cost_ratio=0.1,
    )
    low_pen = replace(PolicyRegime.baseline(ESG), audit_probability=0.05, fixed_fine=4.56e-5, penalty=0.0, subsidy=0.0)
    high_pen = replace(low_pen, penalty=5.0)
    _, det_low = bayesian_stackelberg_audit_probabilities(
        regime=low_pen, prices=prices, benefit_median=5e-4, base_cost=base_cost, cost_log_sd_eff=0.5,
        return_clean_deterrence=True, **timing,
    )
    _, det_high = bayesian_stackelberg_audit_probabilities(
        regime=high_pen, prices=prices, benefit_median=5e-4, base_cost=base_cost, cost_log_sd_eff=0.5,
        return_clean_deterrence=True, **timing,
    )
    assert float(det_high.mean()) > float(det_low.mean())


def test_domain_from_dict_strips_comment_keys_and_copies_action_labels() -> None:
    raw = {**ESG.to_dict(), "_note": "documentation metadata"}
    loaded = DomainSpec.from_dict(raw)
    assert loaded == ESG
    exported = loaded.to_dict()
    exported["action_labels"]["improve"] = "MUTATED"
    assert loaded.action_labels.get("improve") != "MUTATED"
    with pytest.raises(ValueError, match="finite"):
        DomainSpec.from_dict({**ESG.to_dict(), "real_cost_scale": True})


def test_msm_guards_constant_series_and_flat_tail() -> None:
    with pytest.raises(ValueError, match="variance"):
        compute_moments(np.full(300, 0.01))
    flat_tail = np.concatenate([np.zeros(450), np.ones(50)])
    with pytest.raises(ValueError, match="strictly above threshold"):
        hill_tail_index(flat_tail)


def test_msm_report_paired_effect_json_safe_when_base_zero() -> None:
    full = np.zeros((3, 9))
    abl = np.ones((3, 9)) * 0.1
    out = paired_effect(full, abl)
    serialized = json.dumps(out, allow_nan=False)
    assert '"relative_change": null' in serialized


def test_evaluate_gate_records_evidence_even_when_medians_fail() -> None:
    rows = []
    for scenario in SCENARIO_NAMES:
        for seed in (1, 2):
            row = {"scenario": scenario, "seed": seed, **{m: 0.0 for m in METRIC_NAMES}}
            rows.append(row)
    summary = _summarize(rows)
    gate = evaluate_gate(summary, {}, rows=rows)
    assert "logit_imitation_fires_and_tracks_fitness" in gate["evidence"]
    assert "persistent_order_flow_is_observable" in gate["evidence"]


def test_url_scheme_validation_blocks_file_scheme(tmp_path) -> None:
    with pytest.raises(DataSourceError, match="http or https"):
        _fetch("file:///etc/passwd")
    with pytest.raises(ValueError, match="http or https"):
        download_french49_snapshot(tmp_path / "snap", source_url="file:///etc/passwd")


def test_schema_rejects_boolean_for_finite_numeric_fields() -> None:
    with pytest.raises(ValueError, match="finite"):
        MarketState(
            date=datetime(2026, 1, 5, tzinfo=timezone.utc).date(),
            asset_id="A",
            price=True,  # type: ignore[arg-type]
            fundamental_value=100.0,
            volume=1.0,
            market_maker_inventory=1.0,
            market_maker_cash=1.0,
        )


def test_telemetry_csv_copy_roundtrips_special_chars_and_utf8(tmp_path) -> None:
    events = (
        TelemetryEvent(
            run_id='run,"quoted"\nline',
            sim_time=1,
            sequence_no=1,
            event_type="daily_market",
            payload={
                "price": 100.5,
                "fundamental_value": 100.0,
                "volume": 12.0,
                "return": 0.01,
                "volatility_20d": 0.02,
                "value_share": 0.4,
                "trend_share": 0.4,
                "noise_share": 0.2,
                "cash_relative_error": 0.0,
                "share_relative_error": 0.0,
                "note": 'hello, "world"\n中文测试\\backslash',
                "empty_str": "",
            },
        ),
    )
    write_telemetry(events, tmp_path)
    loaded = read_telemetry(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].run_id == events[0].run_id
    assert loaded[0].payload == events[0].payload
