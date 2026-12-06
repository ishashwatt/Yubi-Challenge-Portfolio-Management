"""End-to-end 2-year invariant verification and Hypothesis property-based fuzz tests."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.agents.orchestrator import PortfolioOrchestrator
from src.compliance.gatekeeper import ComplianceGatekeeper, check_account_compliance
from src.config import SimulationConfig
from src.execution.ledger import PortfolioLedger
from src.models import CreditRating, MarketRegime, MarketTick, OrderSide, ProposedOrder
from src.simulator.assets import build_asset_universe
from src.simulator.clients import generate_client_universe


def test_full_two_year_50_accounts_zero_breaches_and_deterministic() -> None:
    cfg = SimulationConfig(num_clients=50, num_days=504, seed=42, enable_adversarial_shocks=True)
    res1 = PortfolioOrchestrator(cfg).run()
    res2 = PortfolioOrchestrator(cfg).run()

    assert res1.eod_compliance_breaches == []
    assert len(res1.ledger.accounts) == 50
    assert res1.total_orders_evaluated > 0
    assert res1.total_wall_seconds < 45.0

    # Verify deterministic reproducibility across runs
    for m in res1.mandates:
        cid = m.client_id
        assert res1.nav_history[cid][-1] == pytest.approx(res2.nav_history[cid][-1], rel=1e-12)
        assert res1.ledger.accounts[cid].cash >= 0.0
        for qty in res1.ledger.accounts[cid].holdings.values():
            assert qty >= 0.0


@pytest.mark.parametrize("seed", [7, 99, 777])
def test_unseen_out_of_sample_seeds_zero_breaches(seed: int) -> None:
    cfg = SimulationConfig(num_clients=50, num_days=252, seed=seed, enable_adversarial_shocks=True)
    res = PortfolioOrchestrator(cfg).run()
    assert res.eod_compliance_breaches == []


@settings(max_examples=40, deadline=None)
@given(
    price_mult=st.floats(min_value=0.55, max_value=1.60),
    spread_bps=st.floats(min_value=1.0, max_value=250.0),
    order_qty=st.floats(min_value=0.001, max_value=500_000.0),
    ticker_idx=st.integers(min_value=0, max_value=13),
    side=st.sampled_from([OrderSide.BUY, OrderSide.SELL]),
)
def test_hypothesis_gatekeeper_never_violates_invariants(
    price_mult: float,
    spread_bps: float,
    order_qty: float,
    ticker_idx: int,
    side: OrderSide,
) -> None:
    """Fuzz market prices, spreads, and arbitrary order sizes across all 5 mandate tiers."""
    assets = build_asset_universe()
    tickers = sorted(assets.keys())
    ticker = tickers[ticker_idx]

    mandates = generate_client_universe(num_clients=5, seed=123)
    gatekeeper = ComplianceGatekeeper(assets, tx_fee_bps=5.0)
    ledger = PortfolioLedger(mandates, tx_fee_bps=5.0, strict_invariants=True)

    tick = MarketTick(
        day=1,
        regime=MarketRegime.LIQUIDITY_CRUNCH,
        policy_rate=0.075,
        credit_spread_bps=220.0,
        prices={t: round(s.base_price * price_mult, 4) for t, s in assets.items()},
        yields={t: s.base_yield for t, s in assets.items()},
        ratings={t: s.initial_rating for t, s in assets.items()},
        bid_ask_bps={t: spread_bps for t in assets},
        adv_notional={t: s.base_adv_notional for t, s in assets.items()},
        halted=frozenset(),
    )

    for mandate in mandates:
        acct = ledger.accounts[mandate.client_id]
        pre_nav = acct.nav(tick.prices)
        order = ProposedOrder(
            order_id=f"FUZZ_{mandate.client_id}_{ticker}_{side.value}",
            client_id=mandate.client_id,
            ticker=ticker,
            side=side,
            quantity=order_qty,
            reason="Hypothesis fuzz probe",
            agent_source="ExternalTest",
        )
        decision = gatekeeper.evaluate(order, acct, mandate, tick)
        rec = ledger.execute(decision, tick)

        # Hard invariants post-execution
        assert acct.cash >= 0.0
        assert acct.holdings.get(ticker, 0.0) >= 0.0
        assert rec.post_nav <= pre_nav + 1e-3  # Friction cannot create free money
        assert check_account_compliance(acct, mandate, tick, assets) == []


def test_ten_x_client_scale_500_accounts_zero_breaches() -> None:
    """Verify scaling to 500 distinct client accounts preserves zero breaches and isolation."""
    cfg = SimulationConfig(num_clients=500, num_days=30, seed=314, enable_adversarial_shocks=True)
    res = PortfolioOrchestrator(cfg).run()
    assert len(res.ledger.accounts) == 500
    assert res.eod_compliance_breaches == []


@settings(max_examples=25, deadline=None)
@given(
    price_seq=st.lists(st.floats(min_value=0.70, max_value=1.40), min_size=4, max_size=4),
    spread_bps=st.floats(min_value=2.0, max_value=300.0),
    tx_fee_bps=st.floats(min_value=0.0, max_value=25.0),
)
def test_hypothesis_multiday_shock_sequence_invariant(
    price_seq: list[float],
    spread_bps: float,
    tx_fee_bps: float,
) -> None:
    """Multi-day stateful Hypothesis test combining RiskMonitorAgent, Gatekeeper, and Ledger."""
    from src.agents.macro_agent import MacroRegimeAgent
    from src.agents.risk_agent import RiskMonitorAgent
    from src.agents.strategist_agent import PortfolioStrategistAgent

    assets = build_asset_universe()
    mandates = generate_client_universe(num_clients=5, seed=88)
    macro_agent = MacroRegimeAgent(assets, lookback=10)
    risk_agent = RiskMonitorAgent(assets)
    strategist = PortfolioStrategistAgent(assets, lookback=10)
    gatekeeper = ComplianceGatekeeper(assets, tx_fee_bps=tx_fee_bps)
    ledger = PortfolioLedger(mandates, tx_fee_bps=tx_fee_bps, strict_invariants=True)

    for day_idx, mult in enumerate(price_seq):
        ratings = {
            t: (CreditRating.HIGH_YIELD if (day_idx >= 2 and t == "CORP_A_MFG") else s.initial_rating)
            for t, s in assets.items()
        }
        halted = frozenset({"EQ_MIDCAP"}) if day_idx == 2 else frozenset()
        tick = MarketTick(
            day=day_idx,
            regime=MarketRegime.CREDIT_STRESS if day_idx >= 2 else MarketRegime.NORMAL,
            policy_rate=0.068,
            credit_spread_bps=220.0 if day_idx >= 2 else 110.0,
            prices={t: round(s.base_price * mult, 4) for t, s in assets.items()},
            yields={t: s.base_yield for t, s in assets.items()},
            ratings=ratings,
            bid_ask_bps={t: spread_bps for t in assets},
            adv_notional={t: s.base_adv_notional for t, s in assets.items()},
            halted=halted,
        )
        strategist.update_history(tick)
        macro_view = macro_agent.observe(tick)
        for mandate in mandates:
            acct = ledger.accounts[mandate.client_id]
            traded = 0.0
            directive, corr = risk_agent.evaluate(acct, mandate, tick)
            for o in corr:
                dec = gatekeeper.evaluate(o, acct, mandate, tick, traded)
                rec = ledger.execute(dec, tick)
                traded += rec.executed_qty * tick.prices.get(o.ticker, 0.0)
            for o in strategist.propose_orders(acct, mandate, tick, macro_view, directive):
                dec = gatekeeper.evaluate(o, acct, mandate, tick, traded)
                rec = ledger.execute(dec, tick)
                traded += rec.executed_qty * tick.prices.get(o.ticker, 0.0)
            assert check_account_compliance(acct, mandate, tick, assets) == []
