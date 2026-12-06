"""Unit tests for domain models, client generator, ledger accounting, and macro agent."""

from __future__ import annotations

import pytest

from src.agents.macro_agent import MacroRegimeAgent
from src.execution.ledger import LedgerInvariantError, PortfolioLedger
from src.models import (
    AssetClass,
    ClientMandate,
    ComplianceDecision,
    ComplianceStatus,
    CreditRating,
    MarketRegime,
    MarketTick,
    OrderSide,
    RiskTier,
)
from src.simulator.assets import build_asset_universe
from src.simulator.clients import generate_client_universe


def _make_tick(day: int = 0, spread_bps: float = 110.0, ba_bps: float = 10.0) -> MarketTick:
    assets = build_asset_universe()
    return MarketTick(
        day=day,
        regime=MarketRegime.NORMAL,
        policy_rate=0.065,
        credit_spread_bps=spread_bps,
        prices={t: s.base_price for t, s in assets.items()},
        yields={t: s.base_yield for t, s in assets.items()},
        ratings={t: s.initial_rating for t, s in assets.items()},
        bid_ask_bps={t: ba_bps for t in assets},
        adv_notional={t: s.base_adv_notional for t, s in assets.items()},
        halted=frozenset(),
    )


def test_client_universe_generates_50_distinct_mandates() -> None:
    clients = generate_client_universe(num_clients=50, seed=42)
    assert len(clients) == 50
    assert len({c.client_id for c in clients}) == 50
    assert len({c.risk_tier for c in clients}) == len(RiskTier)
    for c in clients:
        assert c.initial_capital > 0
        assert 0.0 < c.min_cash_buffer_pct < 1.0


def test_mandate_rejects_inconsistent_asset_vs_issuer_cap() -> None:
    with pytest.raises(ValueError, match="max_single_asset_pct"):
        ClientMandate(
            client_id="BAD_1",
            name="Invalid",
            risk_tier=RiskTier.CONSERVATIVE,
            initial_capital=100_000.0,
            max_risk_level=2,
            min_bond_rating=CreditRating.AA,
            allowed_asset_classes=frozenset({AssetClass.TREASURY_BILL}),
            max_single_asset_pct=0.50,
            max_single_issuer_pct=0.30,
            max_sector_pct=0.60,
            max_portfolio_duration=3.0,
            min_cash_buffer_pct=0.05,
            max_drawdown_pct=0.05,
            max_daily_turnover_pct=0.20,
            rebalance_threshold_pct=0.02,
        )


def test_ledger_accounting_parity_and_idempotency() -> None:
    mandates = generate_client_universe(num_clients=2, seed=11)
    ledger = PortfolioLedger(mandates, tx_fee_bps=5.0, strict_invariants=True)
    tick = _make_tick(day=1, ba_bps=20.0)
    cid = mandates[0].client_id
    initial_cash = ledger.accounts[cid].cash

    decision = ComplianceDecision(
        order_id="ORD_1",
        client_id=cid,
        ticker="TBILL_91D",
        side=OrderSide.BUY,
        status=ComplianceStatus.APPROVED,
        requested_qty=100.0,
        approved_qty=100.0,
    )
    rec = ledger.execute(decision, tick)
    acct = ledger.accounts[cid]

    # Exact debit = notional * (1 + half_spread + fee_rate) = 10000 * (1 + 0.001 + 0.0005)
    expected_cost = 100.0 * 100.0 * (1.0 + 0.0010 + 0.0005)
    assert acct.cash == pytest.approx(initial_cash - expected_cost, rel=1e-9)
    assert acct.holdings["TBILL_91D"] == pytest.approx(100.0)
    assert rec.post_nav == pytest.approx(initial_cash - (100.0 * 100.0 * 0.0015), abs=1e-3)

    # Second account must remain completely untouched
    other_cid = mandates[1].client_id
    assert ledger.accounts[other_cid].cash == mandates[1].initial_capital
    assert ledger.accounts[other_cid].holdings == {}

    # Re-executing the exact same order_id must fail loudly
    with pytest.raises(LedgerInvariantError, match="Duplicate order"):
        ledger.execute(decision, tick)


def test_macro_agent_detects_liquidity_crunch_from_observables() -> None:
    assets = build_asset_universe()
    agent = MacroRegimeAgent(assets, lookback=10)
    for d in range(5):
        view = agent.observe(_make_tick(day=d, spread_bps=110.0, ba_bps=10.0))
    assert view.detected_regime == MarketRegime.NORMAL

    stress_view = agent.observe(_make_tick(day=5, spread_bps=290.0, ba_bps=55.0))
    assert stress_view.detected_regime == MarketRegime.LIQUIDITY_CRUNCH
    assert stress_view.risk_budget_multiplier < 0.60


def test_macro_agent_detects_rate_hike_and_credit_stress_regimes() -> None:
    assets = build_asset_universe()
    rate_agent = MacroRegimeAgent(assets, lookback=10)
    for d in range(5):
        t = _make_tick(day=d, spread_bps=115.0, ba_bps=12.0).model_copy(
            update={"policy_rate": 0.060 + 0.0012 * d}
        )
        view = rate_agent.observe(t)
    assert view.detected_regime == MarketRegime.RATE_HIKE
    assert view.duration_tilt < 0.0

    credit_agent = MacroRegimeAgent(assets, lookback=10)
    for d in range(4):
        credit_agent.observe(_make_tick(day=d, spread_bps=115.0, ba_bps=12.0))
    credit_view = credit_agent.observe(_make_tick(day=4, spread_bps=215.0, ba_bps=22.0))
    assert credit_view.detected_regime == MarketRegime.CREDIT_STRESS
    assert credit_view.risk_budget_multiplier < 0.70


def test_strategist_water_filling_respects_caps_and_orders_sells_before_buys() -> None:
    from src.agents.risk_agent import RiskMonitorAgent
    from src.agents.strategist_agent import PortfolioStrategistAgent
    from src.models import MacroView

    assets = build_asset_universe()
    mandate = generate_client_universe(num_clients=5, seed=7)[2]
    tick = _make_tick(day=10)
    strategist = PortfolioStrategistAgent(assets, lookback=10)
    risk_agent = RiskMonitorAgent(assets)
    macro_view = MacroView(
        day=10,
        detected_regime=MarketRegime.NORMAL,
        stress_score=0.1,
        risk_budget_multiplier=1.0,
        duration_tilt=0.0,
        rationale="Neutral",
    )

    from src.models import AccountState

    acct = AccountState(
        client_id=mandate.client_id,
        cash=mandate.initial_capital * 0.6,
        holdings={"TBILL_91D": (mandate.initial_capital * 0.4) / tick.prices["TBILL_91D"]},
        peak_nav=mandate.initial_capital,
    )
    directive, _ = risk_agent.evaluate(acct, mandate, tick)
    weights = strategist.compute_target_weights(mandate, tick, macro_view, directive)
    assert sum(weights.values()) <= 1.0 - mandate.min_cash_buffer_pct + 1e-6
    for t, w in weights.items():
        assert w <= mandate.max_single_asset_pct + 1e-6

    orders = strategist.propose_orders(acct, mandate, tick, macro_view, directive)
    seen_buy = False
    for o in orders:
        if o.side == OrderSide.BUY:
            seen_buy = True
        else:
            assert not seen_buy, "SELL orders must strictly precede BUY orders."
