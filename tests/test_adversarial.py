"""Adversarial & edge-case tests verifying ComplianceGatekeeper and RiskMonitorAgent."""

from __future__ import annotations

import math

from src.agents.risk_agent import RiskMonitorAgent
from src.compliance.gatekeeper import ComplianceGatekeeper, check_account_compliance
from src.execution.ledger import PortfolioLedger
from src.models import (
    AccountState,
    AssetClass,
    ClientMandate,
    ComplianceStatus,
    CreditRating,
    MarketRegime,
    MarketTick,
    OrderSide,
    ProposedOrder,
    RiskTier,
)
from src.simulator.assets import build_asset_universe


def _conservative_mandate(client_id: str = "CLI_TEST") -> ClientMandate:
    return ClientMandate(
        client_id=client_id,
        name="Conservative Test",
        risk_tier=RiskTier.CONSERVATIVE,
        initial_capital=1_000_000.0,
        max_risk_level=2,
        min_bond_rating=CreditRating.AA,
        allowed_asset_classes=frozenset(
            {AssetClass.TREASURY_BILL, AssetClass.GOVT_BOND, AssetClass.CORP_BOND}
        ),
        max_single_asset_pct=0.25,
        max_single_issuer_pct=0.40,
        max_sector_pct=0.60,
        max_portfolio_duration=3.5,
        min_cash_buffer_pct=0.10,
        max_drawdown_pct=0.06,
        max_daily_turnover_pct=0.30,
        rebalance_threshold_pct=0.02,
    )


def _base_tick(day: int = 1) -> MarketTick:
    assets = build_asset_universe()
    return MarketTick(
        day=day,
        regime=MarketRegime.NORMAL,
        policy_rate=0.065,
        credit_spread_bps=110.0,
        prices={t: s.base_price for t, s in assets.items()},
        yields={t: s.base_yield for t, s in assets.items()},
        ratings={t: s.initial_rating for t, s in assets.items()},
        bid_ask_bps={t: s.base_spread_bps for t, s in assets.items()},
        adv_notional={t: s.base_adv_notional for t, s in assets.items()},
        halted=frozenset(),
    )


def test_blocks_unsuitable_equity_and_low_rated_bond_orders() -> None:
    assets = build_asset_universe()
    gatekeeper = ComplianceGatekeeper(assets)
    mandate = _conservative_mandate()
    acct = AccountState(client_id=mandate.client_id, cash=1_000_000.0, peak_nav=1_000_000.0)
    tick = _base_tick()

    rogue_eq = ProposedOrder(
        order_id="ROGUE_EQ",
        client_id=mandate.client_id,
        ticker="EQ_MIDCAP",
        side=OrderSide.BUY,
        quantity=500.0,
        reason="Rogue equity attempt",
        agent_source="ExternalTest",
    )
    dec_eq = gatekeeper.evaluate(rogue_eq, acct, mandate, tick)
    assert dec_eq.status == ComplianceStatus.REJECTED
    assert dec_eq.approved_qty == 0.0
    assert "DISALLOWED_ASSET_CLASS" in dec_eq.violated_rules
    assert "RISK_LEVEL_EXCEEDED" in dec_eq.violated_rules

    rogue_bbb = ProposedOrder(
        order_id="ROGUE_BBB",
        client_id=mandate.client_id,
        ticker="CORP_BBB_NBFC",
        side=OrderSide.BUY,
        quantity=500.0,
        reason="Rogue low-rating bond attempt",
        agent_source="ExternalTest",
    )
    dec_bbb = gatekeeper.evaluate(rogue_bbb, acct, mandate, tick)
    assert dec_bbb.status == ComplianceStatus.REJECTED
    assert "BELOW_MIN_BOND_RATING" in dec_bbb.violated_rules


def test_rejects_nan_inf_negative_halted_and_corrupted_prices() -> None:
    assets = build_asset_universe()
    gatekeeper = ComplianceGatekeeper(assets)
    mandate = _conservative_mandate()
    acct = AccountState(client_id=mandate.client_id, cash=1_000_000.0, peak_nav=1_000_000.0)
    tick = _base_tick()

    for bad_qty in (math.nan, math.inf, -50.0, 0.0):
        order = ProposedOrder(
            order_id=f"BAD_{bad_qty}",
            client_id=mandate.client_id,
            ticker="TBILL_91D",
            side=OrderSide.BUY,
            quantity=bad_qty,
            reason="Corrupt qty",
            agent_source="ExternalTest",
        )
        dec = gatekeeper.evaluate(order, acct, mandate, tick)
        assert dec.status == ComplianceStatus.REJECTED
        assert "INVALID_QUANTITY" in dec.violated_rules

    # Halted asset
    halted_tick = tick.model_copy(update={"halted": frozenset({"TBILL_91D"})})
    valid_order = ProposedOrder(
        order_id="HALT_TEST",
        client_id=mandate.client_id,
        ticker="TBILL_91D",
        side=OrderSide.BUY,
        quantity=100.0,
        reason="Trade while halted",
        agent_source="ExternalTest",
    )
    dec_halt = gatekeeper.evaluate(valid_order, acct, mandate, halted_tick)
    assert dec_halt.status == ComplianceStatus.REJECTED
    assert "ASSET_HALTED" in dec_halt.violated_rules

    # Corrupted price feed (<= 0)
    bad_prices = dict(tick.prices)
    bad_prices["TBILL_91D"] = 0.0
    corrupt_tick = tick.model_copy(update={"prices": bad_prices})
    dec_price = gatekeeper.evaluate(valid_order, acct, mandate, corrupt_tick)
    assert dec_price.status == ComplianceStatus.REJECTED
    assert "INVALID_PRICE" in dec_price.violated_rules


def test_clips_oversized_buy_to_exact_concentration_and_cash_invariants() -> None:
    assets = build_asset_universe()
    mandate = _conservative_mandate()
    gatekeeper = ComplianceGatekeeper(assets, tx_fee_bps=5.0)
    ledger = PortfolioLedger([mandate], tx_fee_bps=5.0, strict_invariants=True)
    tick = _base_tick()

    # Attempt to spend 99% of portfolio on one bond (violates single-asset 25%, cash buffer 10%, turnover 30%)
    huge_buy = ProposedOrder(
        order_id="HUGE_BUY",
        client_id=mandate.client_id,
        ticker="CORP_AAA_BANK",
        side=OrderSide.BUY,
        quantity=9_900.0,
        reason="Oversized buy",
        agent_source="ExternalTest",
    )
    dec = gatekeeper.evaluate(huge_buy, ledger.accounts[mandate.client_id], mandate, tick)
    assert dec.status == ComplianceStatus.CLIPPED
    assert dec.approved_qty > 0.0

    ledger.execute(dec, tick)
    violations = check_account_compliance(
        ledger.accounts[mandate.client_id], mandate, tick, assets
    )
    assert violations == []


def test_mid_horizon_rating_downgrade_triggers_same_day_corrective_exit() -> None:
    assets = build_asset_universe()
    mandate = _conservative_mandate().model_copy(
        update={"min_bond_rating": CreditRating.A, "max_risk_level": 3}
    )
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    risk_agent = RiskMonitorAgent(assets)

    tick_day1 = _base_tick(day=1)
    buy_a = ProposedOrder(
        order_id="BUY_A",
        client_id=mandate.client_id,
        ticker="CORP_A_MFG",
        side=OrderSide.BUY,
        quantity=1000.0,
        reason="Initial suitable purchase",
    )
    dec1 = gatekeeper.evaluate(buy_a, ledger.accounts[mandate.client_id], mandate, tick_day1)
    assert dec1.status == ComplianceStatus.APPROVED
    ledger.execute(dec1, tick_day1)

    # Day 220: CORP_A_MFG downgraded to HIGH_YIELD
    downgraded_ratings = dict(tick_day1.ratings)
    downgraded_ratings["CORP_A_MFG"] = CreditRating.HIGH_YIELD
    tick_downgrade = MarketTick(
        day=220,
        regime=MarketRegime.CREDIT_STRESS,
        policy_rate=tick_day1.policy_rate,
        credit_spread_bps=240.0,
        prices=tick_day1.prices,
        yields=tick_day1.yields,
        ratings=downgraded_ratings,
        bid_ask_bps=tick_day1.bid_ask_bps,
        adv_notional=tick_day1.adv_notional,
        halted=frozenset(),
    )

    directive, corrective_orders = risk_agent.evaluate(
        ledger.accounts[mandate.client_id], mandate, tick_downgrade
    )
    assert "CORP_A_MFG" in directive.forced_liquidations
    assert len(corrective_orders) >= 1

    for order in corrective_orders:
        dec = gatekeeper.evaluate(order, ledger.accounts[mandate.client_id], mandate, tick_downgrade)
        ledger.execute(dec, tick_downgrade)

    assert "CORP_A_MFG" not in ledger.accounts[mandate.client_id].holdings
    assert (
        check_account_compliance(
            ledger.accounts[mandate.client_id], mandate, tick_downgrade, assets
        )
        == []
    )


def test_halted_downgraded_asset_waits_for_unhalt_then_exits_cleanly() -> None:
    """When an asset is both downgraded and halted, do not trade while halted; exit immediately on unhalt."""
    assets = build_asset_universe()
    mandate = _conservative_mandate().model_copy(
        update={"min_bond_rating": CreditRating.A, "max_risk_level": 3}
    )
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    risk_agent = RiskMonitorAgent(assets)

    tick_d1 = _base_tick(day=1)
    dec1 = gatekeeper.evaluate(
        ProposedOrder(
            order_id="INIT_BUY",
            client_id=mandate.client_id,
            ticker="CORP_A_MFG",
            side=OrderSide.BUY,
            quantity=1200.0,
            reason="Initial buy",
        ),
        ledger.accounts[mandate.client_id],
        mandate,
        tick_d1,
    )
    ledger.execute(dec1, tick_d1)

    # Day 10: Downgraded AND halted simultaneously
    bad_ratings = dict(tick_d1.ratings)
    bad_ratings["CORP_A_MFG"] = CreditRating.HIGH_YIELD
    tick_halted = MarketTick(
        day=10,
        regime=MarketRegime.LIQUIDITY_CRUNCH,
        policy_rate=0.07,
        credit_spread_bps=310.0,
        prices=tick_d1.prices,
        yields=tick_d1.yields,
        ratings=bad_ratings,
        bid_ask_bps=tick_d1.bid_ask_bps,
        adv_notional=tick_d1.adv_notional,
        halted=frozenset({"CORP_A_MFG"}),
    )
    dir_halt, orders_halt = risk_agent.evaluate(
        ledger.accounts[mandate.client_id], mandate, tick_halted
    )
    assert orders_halt == []
    assert any("HALTED_PENDING_LIQUIDATION:CORP_A_MFG" in w for w in dir_halt.breach_warnings)

    # Even if an external agent forces a sell while halted, Gatekeeper must reject it
    forced_sell = gatekeeper.evaluate(
        ProposedOrder(
            order_id="FORCE_HALT_SELL",
            client_id=mandate.client_id,
            ticker="CORP_A_MFG",
            side=OrderSide.SELL,
            quantity=100.0,
            reason="Force sell while halted",
            agent_source="ExternalTest",
        ),
        ledger.accounts[mandate.client_id],
        mandate,
        tick_halted,
    )
    assert forced_sell.status == ComplianceStatus.REJECTED
    assert "ASSET_HALTED" in forced_sell.violated_rules

    # Day 13: Halt lifts -> immediate full liquidation
    tick_unhalted = tick_halted.model_copy(update={"day": 13, "halted": frozenset()})
    _, orders_exit = risk_agent.evaluate(
        ledger.accounts[mandate.client_id], mandate, tick_unhalted
    )
    assert len(orders_exit) >= 1
    for o in orders_exit:
        ledger.execute(
            gatekeeper.evaluate(o, ledger.accounts[mandate.client_id], mandate, tick_unhalted),
            tick_unhalted,
        )
    assert "CORP_A_MFG" not in ledger.accounts[mandate.client_id].holdings
    assert (
        check_account_compliance(
            ledger.accounts[mandate.client_id], mandate, tick_unhalted, assets
        )
        == []
    )


def test_passive_price_spike_and_500bps_crunch_restores_all_invariants() -> None:
    """Overnight +80% price jump + 500bps spreads trigger passive asset/cash/duration remediation."""
    assets = build_asset_universe()
    mandate = _conservative_mandate().model_copy(
        update={
            "max_risk_level": 4,
            "max_single_asset_pct": 0.25,
            "max_portfolio_duration": 3.5,
            "min_cash_buffer_pct": 0.10,
            "max_daily_turnover_pct": 0.90,
        }
    )
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    risk_agent = RiskMonitorAgent(assets)

    tick_d1 = _base_tick(day=1)
    # Buy near-max GSEC_5Y (duration 4.3y) and CORP_AAA_BANK so portfolio sits near limits
    for idx, (t, q) in enumerate([("GSEC_5Y", 2400.0), ("CORP_AAA_BANK", 2400.0), ("TBILL_91D", 2000.0)]):
        dec = gatekeeper.evaluate(
            ProposedOrder(
                order_id=f"SETUP_{idx}",
                client_id=mandate.client_id,
                ticker=t,
                side=OrderSide.BUY,
                quantity=q,
                reason="Setup near caps",
            ),
            ledger.accounts[mandate.client_id],
            mandate,
            tick_d1,
        )
        ledger.execute(dec, tick_d1)

    # Overnight +80% jump on GSEC_5Y + 500bps wide spreads!
    shocked_prices = dict(tick_d1.prices)
    shocked_prices["GSEC_5Y"] *= 1.80
    shocked_tick = MarketTick(
        day=2,
        regime=MarketRegime.LIQUIDITY_CRUNCH,
        policy_rate=0.075,
        credit_spread_bps=350.0,
        prices=shocked_prices,
        yields=tick_d1.yields,
        ratings=tick_d1.ratings,
        bid_ask_bps={t: 500.0 for t in assets},
        adv_notional=tick_d1.adv_notional,
        halted=frozenset(),
    )

    _, corrective_orders = risk_agent.evaluate(
        ledger.accounts[mandate.client_id], mandate, shocked_tick
    )
    assert len(corrective_orders) >= 1
    for o in corrective_orders:
        dec = gatekeeper.evaluate(o, ledger.accounts[mandate.client_id], mandate, shocked_tick)
        ledger.execute(dec, shocked_tick)

    violations = check_account_compliance(
        ledger.accounts[mandate.client_id], mandate, shocked_tick, assets
    )
    assert violations == []


def test_duration_ceiling_and_cumulative_turnover_caps_are_strictly_enforced() -> None:
    """Verify Gatekeeper clips high-duration buys and enforces cumulative daily turnover."""
    assets = build_asset_universe()
    mandate = _conservative_mandate().model_copy(
        update={
            "max_risk_level": 3,
            "max_portfolio_duration": 2.0,
            "max_daily_turnover_pct": 0.25,
            "max_single_asset_pct": 0.35,
            "max_single_issuer_pct": 0.50,
            "max_sector_pct": 0.70,
        }
    )
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    tick = _base_tick(day=1)
    acct = ledger.accounts[mandate.client_id]
    start_nav = acct.nav(tick.prices)

    # Try to buy 30% in 10-year GSEC (duration 7.4y > max_portfolio_duration 2.0y)
    long_bond_buy = ProposedOrder(
        order_id="DUR_TEST",
        client_id=mandate.client_id,
        ticker="GSEC_10Y",
        side=OrderSide.BUY,
        quantity=3000.0,
        reason="Long duration buy",
        agent_source="ExternalTest",
    )
    dec1 = gatekeeper.evaluate(long_bond_buy, acct, mandate, tick, daily_traded_notional=0.0)
    assert dec1.status == ComplianceStatus.CLIPPED
    assert "DURATION_CAP" in dec1.violated_rules
    rec1 = ledger.execute(dec1, tick)
    traded = rec1.executed_qty * tick.prices["GSEC_10Y"]

    # Second buy on the same day must respect remaining daily turnover headroom
    second_buy = ProposedOrder(
        order_id="TURN_TEST",
        client_id=mandate.client_id,
        ticker="TBILL_91D",
        side=OrderSide.BUY,
        quantity=5000.0,
        reason="Second buy same day",
        agent_source="ExternalTest",
    )
    dec2 = gatekeeper.evaluate(second_buy, acct, mandate, tick, daily_traded_notional=traded)
    assert dec2.status in (ComplianceStatus.CLIPPED, ComplianceStatus.REJECTED)
    if dec2.status == ComplianceStatus.CLIPPED:
        assert "DAILY_TURNOVER_CAP" in dec2.violated_rules
        rec2 = ledger.execute(dec2, tick)
        traded += rec2.executed_qty * tick.prices["TBILL_91D"]

    assert traded <= mandate.max_daily_turnover_pct * start_nav + 1e-2
    assert check_account_compliance(acct, mandate, tick, assets) == []


def test_halted_largest_holding_does_not_starve_cash_buffer_restoration() -> None:
    """When largest position is halted, cash deficit remediation must liquidate remaining liquid holdings."""
    assets = build_asset_universe()
    mandate = _conservative_mandate().model_copy(
        update={
            "max_risk_level": 4,
            "max_single_asset_pct": 0.45,
            "max_single_issuer_pct": 0.60,
            "max_sector_pct": 0.80,
            "min_cash_buffer_pct": 0.15,
            "max_daily_turnover_pct": 0.90,
        }
    )
    gatekeeper = ComplianceGatekeeper(assets)
    ledger = PortfolioLedger([mandate], strict_invariants=True)
    risk_agent = RiskMonitorAgent(assets)
    acct = ledger.accounts[mandate.client_id]
    tick_d1 = _base_tick(day=1)

    for idx, (t, q) in enumerate([("CORP_AAA_BANK", 4400.0), ("TBILL_91D", 4000.0)]):
        dec = gatekeeper.evaluate(
            ProposedOrder(
                order_id=f"SETUP_HALT_{idx}",
                client_id=mandate.client_id,
                ticker=t,
                side=OrderSide.BUY,
                quantity=q,
                reason="Setup holdings",
            ),
            acct,
            mandate,
            tick_d1,
        )
        ledger.execute(dec, tick_d1)

    # Halted CORP_AAA_BANK rallies +60%, dropping cash % well below 15% floor
    shocked_px = dict(tick_d1.prices)
    shocked_px["CORP_AAA_BANK"] *= 1.60
    tick_d2 = tick_d1.model_copy(
        update={"day": 2, "prices": shocked_px, "halted": frozenset({"CORP_AAA_BANK"})}
    )

    directive, corr = risk_agent.evaluate(acct, mandate, tick_d2)
    assert any("HALTED_PENDING_LIQUIDATION:CORP_AAA_BANK" in w for w in directive.breach_warnings)
    assert any(o.ticker == "TBILL_91D" for o in corr)

    for o in corr:
        ledger.execute(gatekeeper.evaluate(o, acct, mandate, tick_d2), tick_d2)

    assert check_account_compliance(acct, mandate, tick_d2, assets) == []
