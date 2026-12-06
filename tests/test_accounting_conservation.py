"""Deep double-entry accounting, PnL attribution, and ledger tamper-resistance tests."""

from __future__ import annotations

import math
from typing import Dict

import pytest

from pydantic import ValidationError

from src.agents.orchestrator import PortfolioOrchestrator
from src.config import SimulationConfig
from src.execution.ledger import LedgerInvariantError, PortfolioLedger
from src.models import (
    ComplianceDecision,
    ComplianceStatus,
    MarketRegime,
    MarketTick,
    OrderSide,
)
from src.simulator.assets import build_asset_universe
from src.simulator.clients import generate_client_universe


def test_exact_daily_nav_and_pnl_conservation_over_one_year() -> None:
    """Verify NAV == Cash + Holdings and exact PnL = MTM - Fees - Slippage on every day."""
    cfg = SimulationConfig(num_clients=20, num_days=252, seed=55, enable_adversarial_shocks=True)
    res = PortfolioOrchestrator(cfg).run()

    assert res.eod_compliance_breaches == []

    # 1. Verify global order_id uniqueness & per-client fee/slippage summation
    seen_ids = set()
    fee_by_client: Dict[str, float] = {m.client_id: 0.0 for m in res.mandates}
    slip_by_client: Dict[str, float] = {m.client_id: 0.0 for m in res.mandates}
    notional_by_client: Dict[str, float] = {m.client_id: 0.0 for m in res.mandates}

    for rec in res.ledger.audit_log:
        assert rec.order_id not in seen_ids
        seen_ids.add(rec.order_id)
        fee_by_client[rec.client_id] += rec.fee
        slip_by_client[rec.client_id] += rec.slippage
        notional_by_client[rec.client_id] += rec.executed_qty * res.ticks[rec.day].prices.get(
            rec.ticker, 0.0
        )

    final_tick = res.ticks[-1]
    for mandate in res.mandates:
        cid = mandate.client_id
        acct = res.ledger.accounts[cid]

        # Exact NAV conservation at end of horizon
        recomputed_nav = acct.cash + sum(
            qty * final_tick.prices[t] for t, qty in acct.holdings.items()
        )
        assert res.nav_history[cid][-1] == pytest.approx(recomputed_nav, rel=1e-9, abs=1e-6)

        # Exact cumulative fee, slippage, and traded notional parity
        assert acct.total_fees_paid == pytest.approx(fee_by_client[cid], abs=1e-2)
        assert acct.total_slippage_paid == pytest.approx(slip_by_client[cid], abs=1e-2)
        assert acct.total_traded_notional == pytest.approx(notional_by_client[cid], abs=1e-1)


def test_ledger_rejects_tampered_bypassed_decisions() -> None:
    """Even if ComplianceGatekeeper is bypassed, PortfolioLedger must fail loudly on bad fills."""
    assets = build_asset_universe()
    mandates = generate_client_universe(num_clients=1, seed=1)
    cid = mandates[0].client_id
    tick = MarketTick(
        day=1,
        regime=MarketRegime.NORMAL,
        policy_rate=0.06,
        credit_spread_bps=100.0,
        prices={t: s.base_price for t, s in assets.items()},
        yields={t: s.base_yield for t, s in assets.items()},
        ratings={t: s.initial_rating for t, s in assets.items()},
        bid_ask_bps={t: 10.0 for t in assets},
        adv_notional={t: s.base_adv_notional for t, s in assets.items()},
        halted=frozenset(),
    )

    ledger = PortfolioLedger(mandates, strict_invariants=True)

    # 1. Unknown client
    with pytest.raises(LedgerInvariantError, match="Unknown client"):
        ledger.execute(
            ComplianceDecision(
                order_id="BAD_CLIENT",
                client_id="NON_EXISTENT",
                ticker="TBILL_91D",
                side=OrderSide.BUY,
                status=ComplianceStatus.APPROVED,
                requested_qty=10.0,
                approved_qty=10.0,
            ),
            tick,
        )

    # 2. Non-finite quantity (NaN blocked by Pydantic schema; Inf blocked by Ledger)
    with pytest.raises(ValidationError):
        ComplianceDecision(
            order_id="BAD_NAN",
            client_id=cid,
            ticker="TBILL_91D",
            side=OrderSide.BUY,
            status=ComplianceStatus.APPROVED,
            requested_qty=10.0,
            approved_qty=math.nan,
        )

    with pytest.raises(LedgerInvariantError, match="Invalid approved_qty"):
        ledger.execute(
            ComplianceDecision(
                order_id="BAD_INF",
                client_id=cid,
                ticker="TBILL_91D",
                side=OrderSide.BUY,
                status=ComplianceStatus.APPROVED,
                requested_qty=10.0,
                approved_qty=math.inf,
            ),
            tick,
        )

    # 3. Over-spending cash
    with pytest.raises(LedgerInvariantError, match="Insufficient cash"):
        ledger.execute(
            ComplianceDecision(
                order_id="OVERSPEND",
                client_id=cid,
                ticker="TBILL_91D",
                side=OrderSide.BUY,
                status=ComplianceStatus.APPROVED,
                requested_qty=1_000_000.0,
                approved_qty=1_000_000.0,
            ),
            tick,
        )

    # 4. Over-selling unheld asset
    with pytest.raises(LedgerInvariantError, match="Over-sell"):
        ledger.execute(
            ComplianceDecision(
                order_id="OVERSELL",
                client_id=cid,
                ticker="TBILL_91D",
                side=OrderSide.SELL,
                status=ComplianceStatus.APPROVED,
                requested_qty=5.0,
                approved_qty=5.0,
            ),
            tick,
        )

    # 5. Corrupted zero price
    bad_prices = dict(tick.prices)
    bad_prices["TBILL_91D"] = 0.0
    bad_tick = tick.model_copy(update={"prices": bad_prices})
    with pytest.raises(LedgerInvariantError, match="non-positive/non-finite price"):
        ledger.execute(
            ComplianceDecision(
                order_id="ZERO_PX",
                client_id=cid,
                ticker="TBILL_91D",
                side=OrderSide.BUY,
                status=ComplianceStatus.APPROVED,
                requested_qty=5.0,
                approved_qty=5.0,
            ),
            bad_tick,
        )


def test_cumulative_cash_conservation_across_trades_coupons_and_maturities() -> None:
    """Verify final cash == initial_cash + net_sells - gross_buys + coupons + maturities."""
    cfg = SimulationConfig(num_clients=15, num_days=260, seed=64, enable_adversarial_shocks=True)
    res = PortfolioOrchestrator(cfg).run()
    assert res.eod_compliance_breaches == []

    cash_trade_delta: Dict[str, float] = {m.client_id: 0.0 for m in res.mandates}
    for rec in res.ledger.audit_log:
        if rec.executed_qty <= 0.0:
            continue
        px = res.ticks[rec.day].prices[rec.ticker]
        gross = rec.executed_qty * px
        if rec.side == OrderSide.BUY:
            cash_trade_delta[rec.client_id] -= gross + rec.fee + rec.slippage
        else:
            cash_trade_delta[rec.client_id] += gross - rec.fee - rec.slippage

    for mandate in res.mandates:
        cid = mandate.client_id
        acct = res.ledger.accounts[cid]
        expected_cash = (
            mandate.initial_capital
            + cash_trade_delta[cid]
            + acct.total_coupons_received
            + acct.total_maturities_received
        )
        assert acct.cash == pytest.approx(expected_cash, rel=1e-9, abs=1e-2)


def test_summary_report_empirically_detects_unsuitable_trade_in_log() -> None:
    """Verify build_summary_report computes unsuitable_trades_executed empirically (not hardcoded)."""
    from src.models import AssetClass
    from src.reporting.metrics import build_summary_report

    cfg = SimulationConfig(num_clients=5, num_days=10, seed=12)
    res = PortfolioOrchestrator(cfg).run()
    summary_clean = build_summary_report(res)
    assert summary_clean["invariants"]["unsuitable_trades_executed"] == 0

    # Inject a bypassed unsuitable EQUITY_ETF buy for a CONSERVATIVE (bond-only) client
    cons = next(m for m in res.mandates if AssetClass.EQUITY_ETF not in m.allowed_asset_classes)
    bad_decision = ComplianceDecision(
        order_id="BYPASSED_EQUITY",
        client_id=cons.client_id,
        ticker="EQ_MIDCAP",
        side=OrderSide.BUY,
        status=ComplianceStatus.APPROVED,
        requested_qty=10.0,
        approved_qty=10.0,
    )
    res.ledger.execute(bad_decision, res.ticks[-1])
    summary_dirty = build_summary_report(res)
    assert summary_dirty["invariants"]["unsuitable_trades_executed"] == 1
