"""Atomic double-entry ledger with strict client isolation and idempotency."""

from __future__ import annotations

import math
from typing import Dict, List, Set

from src.models import (
    AccountState,
    AuditRecord,
    ClientMandate,
    ComplianceDecision,
    ComplianceStatus,
    MarketTick,
    OrderSide,
)


class LedgerInvariantError(RuntimeError):
    """Raised if an atomic accounting invariant is ever violated."""


class PortfolioLedger:
    """Maintains isolated AccountState objects and immutable AuditRecords."""

    def __init__(
        self,
        mandates: List[ClientMandate],
        tx_fee_bps: float = 5.0,
        strict_invariants: bool = True,
    ) -> None:
        self.tx_fee_bps = tx_fee_bps
        self.strict_invariants = strict_invariants
        self.accounts: Dict[str, AccountState] = {
            m.client_id: AccountState(
                client_id=m.client_id,
                cash=m.initial_capital,
                holdings={},
                peak_nav=m.initial_capital,
            )
            for m in mandates
        }
        self._processed_order_ids: Set[str] = set()
        self.audit_log: List[AuditRecord] = []

    def execute(
        self,
        decision: ComplianceDecision,
        tick: MarketTick,
    ) -> AuditRecord:
        """Execute an approved/clipped decision atomically with idempotency protection."""
        if decision.order_id in self._processed_order_ids:
            raise LedgerInvariantError(f"Duplicate order execution attempted: {decision.order_id}")
        if decision.client_id not in self.accounts:
            raise LedgerInvariantError(f"Unknown client account: {decision.client_id}")
        if not math.isfinite(decision.approved_qty) or decision.approved_qty < 0.0:
            raise LedgerInvariantError(f"Invalid approved_qty: {decision.approved_qty}")

        account = self.accounts[decision.client_id]
        price = tick.prices.get(decision.ticker, 0.0)
        executed_qty = 0.0
        exec_price = price
        fee = 0.0
        slippage = 0.0

        if decision.status != ComplianceStatus.REJECTED and decision.approved_qty > 0.0:
            if not math.isfinite(price) or price <= 0.0:
                raise LedgerInvariantError(
                    f"Cannot execute non-positive/non-finite price {price} for {decision.ticker}"
                )
            half_spread = max(0.0, tick.bid_ask_bps.get(decision.ticker, 10.0)) / 20_000.0
            fee_rate = self.tx_fee_bps / 10_000.0
            qty = decision.approved_qty
            gross_notional = qty * price
            slippage = gross_notional * half_spread
            fee = gross_notional * fee_rate

            if decision.side == OrderSide.BUY:
                exec_price = price * (1.0 + half_spread)
                total_debit = gross_notional + slippage + fee
                if self.strict_invariants and account.cash + 1e-6 < total_debit:
                    raise LedgerInvariantError(
                        f"Insufficient cash for {decision.client_id}: {account.cash:.4f} < {total_debit:.4f}"
                    )
                account.cash = max(0.0, account.cash - total_debit)
                account.holdings[decision.ticker] = account.holdings.get(decision.ticker, 0.0) + qty
            else:
                exec_price = price * (1.0 - half_spread)
                held = account.holdings.get(decision.ticker, 0.0)
                if self.strict_invariants and held + 1e-6 < qty:
                    raise LedgerInvariantError(
                        f"Over-sell attempted for {decision.client_id} {decision.ticker}: {qty} > {held}"
                    )
                new_held = max(0.0, held - qty)
                if new_held <= 1e-9:
                    account.holdings.pop(decision.ticker, None)
                else:
                    account.holdings[decision.ticker] = new_held
                net_credit = max(0.0, gross_notional - slippage - fee)
                account.cash += net_credit

            executed_qty = qty
            account.total_fees_paid += fee
            account.total_slippage_paid += slippage
            account.total_traded_notional += gross_notional

        self._processed_order_ids.add(decision.order_id)
        post_nav = account.nav(tick.prices)
        if post_nav > account.peak_nav:
            account.peak_nav = post_nav

        record = AuditRecord(
            day=tick.day,
            order_id=decision.order_id,
            client_id=decision.client_id,
            ticker=decision.ticker,
            side=decision.side,
            status=decision.status,
            requested_qty=decision.requested_qty,
            approved_qty=decision.approved_qty,
            executed_qty=executed_qty,
            exec_price=round(exec_price, 6),
            fee=round(fee, 6),
            slippage=round(slippage, 6),
            violated_rules=list(decision.violated_rules),
            post_nav=round(post_nav, 4),
        )
        self.audit_log.append(record)
        return record

    def apply_lifecycle_events(self, tick: MarketTick) -> None:
        """Credit periodic bond coupons and redeem matured instruments at par."""
        if not tick.coupons_per_unit and not tick.matured_tickers:
            return

        for account in self.accounts.values():
            for ticker, coupon_per_unit in tick.coupons_per_unit.items():
                qty = account.holdings.get(ticker, 0.0)
                if qty > 1e-9 and coupon_per_unit > 0.0:
                    payout = qty * coupon_per_unit
                    account.cash += payout
                    account.total_coupons_received += payout

            for ticker in tick.matured_tickers:
                qty = account.holdings.pop(ticker, 0.0)
                if qty > 1e-9:
                    redemption = qty * tick.prices[ticker]
                    account.cash += redemption
                    account.total_maturities_received += redemption

            nav = account.nav(tick.prices)
            if nav > account.peak_nav:
                account.peak_nav = nav

    def update_peaks(self, tick: MarketTick) -> None:
        """Refresh peak NAV watermarks at end of day."""
        for account in self.accounts.values():
            nav = account.nav(tick.prices)
            if nav > account.peak_nav:
                account.peak_nav = nav
