"""Deep end-to-end tests for Yubi Wealth domain features: lot sizes, watchlist, and lifecycle."""

from __future__ import annotations

import pytest

from src.agents.orchestrator import PortfolioOrchestrator
from src.agents.risk_agent import RiskMonitorAgent
from src.compliance.gatekeeper import ComplianceGatekeeper, check_account_compliance
from src.config import SimulationConfig
from src.execution.ledger import PortfolioLedger
from src.models import (
    AssetClass,
    ClientMandate,
    ComplianceStatus,
    CreditOutlook,
    CreditRating,
    MarketRegime,
    MarketTick,
    OrderSide,
    ProposedOrder,
    RiskTier,
)
from src.reporting.metrics import build_client_certificates
from src.simulator.assets import build_asset_universe


def _mandate(min_rating: CreditRating = CreditRating.A) -> ClientMandate:
    return ClientMandate(
        client_id="YUBI_CLI_01",
        name="Yubi HNI Client",
        risk_tier=RiskTier.MODERATE,
        initial_capital=1_000_000.0,
        max_risk_level=3,
        min_bond_rating=min_rating,
        allowed_asset_classes=frozenset(
            {AssetClass.TREASURY_BILL, AssetClass.GOVT_BOND, AssetClass.CORP_BOND}
        ),
        max_single_asset_pct=0.25,
        max_single_issuer_pct=0.40,
        max_sector_pct=0.60,
        max_portfolio_duration=4.5,
        min_cash_buffer_pct=0.05,
        max_drawdown_pct=0.10,
        max_daily_turnover_pct=0.50,
        rebalance_threshold_pct=0.02,
    )


def _tick(day: int = 1) -> MarketTick:
    assets = build_asset_universe()
    return MarketTick(
        day=day,
        regime=MarketRegime.NORMAL,
        policy_rate=0.065,
        credit_spread_bps=110.0,
        prices={t: s.base_price for t, s in assets.items()},
        yields={t: s.base_yield for t, s in assets.items()},
        ratings={t: s.initial_rating for t, s in assets.items()},
        outlooks={t: CreditOutlook.STABLE for t in assets},
        bid_ask_bps={t: s.base_spread_bps for t, s in assets.items()},
        adv_notional={t: s.base_adv_notional for t, s in assets.items()},
        halted=frozenset(),
    )


def test_discrete_corporate_bond_lot_size_enforcement() -> None:
    """Corporate bonds (min_lot_size=10) must never execute fractional or odd-lot quantities."""
    assets = build_asset_universe()
    mandate = _mandate()
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    tick = _tick(day=1)
    acct = ledger.accounts[mandate.client_id]

    # 1. Below min lot size (5 < 10) -> REJECTED
    sub_lot = ProposedOrder(
        order_id="SUB_LOT",
        client_id=mandate.client_id,
        ticker="CORP_AAA_BANK",
        side=OrderSide.BUY,
        quantity=5.0,
        reason="Below lot size",
    )
    dec_sub = gatekeeper.evaluate(sub_lot, acct, mandate, tick)
    assert dec_sub.status == ComplianceStatus.REJECTED
    assert "BELOW_MIN_LOT_SIZE" in dec_sub.violated_rules

    # 2. Odd lot (27.4) -> CLIPPED down to 20.0 (2 lots of 10)
    odd_buy = ProposedOrder(
        order_id="ODD_LOT",
        client_id=mandate.client_id,
        ticker="CORP_AAA_BANK",
        side=OrderSide.BUY,
        quantity=27.4,
        reason="Odd lot buy",
    )
    dec_odd = gatekeeper.evaluate(odd_buy, acct, mandate, tick)
    assert dec_odd.status == ComplianceStatus.CLIPPED
    assert dec_odd.approved_qty == pytest.approx(20.0)
    ledger.execute(dec_odd, tick)
    assert acct.holdings["CORP_AAA_BANK"] == pytest.approx(20.0)
    assert check_account_compliance(acct, mandate, tick, assets) == []

    # 3. Direct odd-lot tampering in account state is detected by check_account_compliance
    acct.holdings["CORP_AAA_BANK"] = 15.0
    violations = check_account_compliance(acct, mandate, tick, assets)
    assert any("LOT_SIZE_VIOLATION:CORP_AAA_BANK" in v for v in violations)


def test_watchlist_protection_exits_before_downgrade_and_beats_reactive_baseline() -> None:
    """Proactive NEGATIVE_WATCH protection avoids Day 220 -9% downgrade loss on cliff bonds."""
    assets = build_asset_universe()
    mandate = _mandate(min_rating=CreditRating.A)
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    risk_agent = RiskMonitorAgent(assets, enable_watchlist_protection=True)
    tick1 = _tick(day=1)

    dec_buy = gatekeeper.evaluate(
        ProposedOrder(
            order_id="BUY_CORP_A",
            client_id=mandate.client_id,
            ticker="CORP_A_MFG",
            side=OrderSide.BUY,
            quantity=1000.0,
            reason="Initial A-rated bond",
        ),
        ledger.accounts[mandate.client_id],
        mandate,
        tick1,
    )
    ledger.execute(dec_buy, tick1)

    # Day 208: NEGATIVE_WATCH issued while still rated A (before Day 220 downgrade!)
    outlooks = dict(tick1.outlooks)
    outlooks["CORP_A_MFG"] = CreditOutlook.NEGATIVE_WATCH
    tick208 = tick1.model_copy(update={"day": 208, "outlooks": outlooks})

    directive, corr = risk_agent.evaluate(ledger.accounts[mandate.client_id], mandate, tick208)
    assert any("CREDIT_WATCHLIST:CORP_A_MFG:NEGATIVE_WATCH" in w for w in directive.breach_warnings)
    assert len(corr) == 1
    for o in corr:
        ledger.execute(
            gatekeeper.evaluate(o, ledger.accounts[mandate.client_id], mandate, tick208), tick208
        )
    assert "CORP_A_MFG" not in ledger.accounts[mandate.client_id].holdings

    # Full multi-account A/B check across Days 0..225: watchlist ON vs OFF
    cfg_on = SimulationConfig(
        num_clients=20, num_days=225, seed=42, enable_watchlist_protection=True
    )
    cfg_off = SimulationConfig(
        num_clients=20, num_days=225, seed=42, enable_watchlist_protection=False
    )
    res_on = PortfolioOrchestrator(cfg_on).run()
    res_off = PortfolioOrchestrator(cfg_off).run()
    assert res_on.eod_compliance_breaches == []
    assert res_off.eod_compliance_breaches == []

    # On Day 220, accounts with min_bond_rating <= A that held CORP_A_MFG face -9% hit when watchlist is OFF
    aum_on = sum(res_on.nav_history[m.client_id][-1] for m in res_on.mandates)
    aum_off = sum(res_off.nav_history[m.client_id][-1] for m in res_off.mandates)
    assert aum_on >= aum_off


def test_coupon_payouts_maturity_redemptions_and_ips_certificates_e2e() -> None:
    """Verify full 2-year simulation credits coupons, redeems matured T-Bills, and certifies 50 clients."""
    cfg = SimulationConfig(num_clients=50, num_days=504, seed=42, enable_adversarial_shocks=True)
    res = PortfolioOrchestrator(cfg).run()
    assert res.eod_compliance_breaches == []

    total_coupons = sum(a.total_coupons_received for a in res.ledger.accounts.values())
    total_maturities = sum(a.total_maturities_received for a in res.ledger.accounts.values())
    assert total_coupons > 0.0
    assert total_maturities > 0.0

    # Verify all corporate bond holdings at end of 2-year run are exact integer multiples of min_lot_size
    for acct in res.ledger.accounts.values():
        for ticker, qty in acct.holdings.items():
            lot = res.assets[ticker].min_lot_size
            if lot > 1.0:
                assert abs(qty - round(qty / lot) * lot) < 1e-6

    certs = build_client_certificates(res)
    assert len(certs) == 50
    for cert in certs:
        assert cert["compliance_status"] == "CERTIFIED_ZERO_BREACHES"
        assert cert["eod_breaches_count"] == 0
        assert cert["final_nav"] > 0.0
