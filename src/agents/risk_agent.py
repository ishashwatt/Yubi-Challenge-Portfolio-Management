"""RiskMonitorAgent: Tracks drawdowns, passive drift, and triggers corrective de-risking."""

from __future__ import annotations

import math
from typing import Callable, Dict, List

from src.compliance.gatekeeper import compute_portfolio_duration, is_asset_suitable
from src.models import (
    AccountState,
    AssetSpec,
    ClientMandate,
    CreditOutlook,
    MarketTick,
    OrderSide,
    ProposedOrder,
    RiskDirective,
)


class _OrderPlanner:
    """Mutable per-evaluation accumulator ensuring no double-selling across remediation rules."""

    def __init__(self, account: AccountState, mandate: ClientMandate, tick: MarketTick) -> None:
        self.account = account
        self.mandate = mandate
        self.tick = tick
        self.planned: Dict[str, float] = {}
        self.orders: List[ProposedOrder] = []
        self.warnings: List[str] = []
        self.forced_liquidations: Dict[str, str] = {}

    def available_qty(self, ticker: str) -> float:
        """Return unallocated held quantity for `ticker`."""
        return max(0.0, self.account.holdings.get(ticker, 0.0) - self.planned.get(ticker, 0.0))

    def schedule_sell(self, ticker: str, qty: float, reason: str) -> bool:
        """Queue a corrective sell if unhalted and available; return True if scheduled."""
        if ticker in self.tick.halted:
            self.warnings.append(f"HALTED_PENDING_LIQUIDATION:{ticker}:{reason}")
            return False
        avail = self.available_qty(ticker)
        sell_qty = min(avail, qty)
        if sell_qty <= 1e-6:
            return False
        self.planned[ticker] = self.planned.get(ticker, 0.0) + sell_qty
        seq = len(self.orders) + 1
        self.orders.append(
            ProposedOrder(
                order_id=f"D{self.tick.day:04d}_{self.mandate.client_id}_RISK_{seq:02d}_{ticker}",
                client_id=self.mandate.client_id,
                ticker=ticker,
                side=OrderSide.SELL,
                quantity=sell_qty,
                reason=reason,
                is_corrective=True,
                agent_source="RiskMonitorAgent",
            )
        )
        return True


class RiskMonitorAgent:
    """Monitors client risk limits and emits mandatory corrective SELL orders on drift."""

    def __init__(
        self,
        assets: Dict[str, AssetSpec],
        enable_watchlist_protection: bool = True,
        tx_fee_bps: float = 5.0,
    ) -> None:
        self.assets = assets
        self.enable_watchlist_protection = enable_watchlist_protection
        self.tx_fee_bps = tx_fee_bps

    @staticmethod
    def _compute_risk_scale(drawdown_pct: float, max_drawdown_pct: float) -> float:
        dd_ratio = drawdown_pct / max(max_drawdown_pct, 1e-4)
        if dd_ratio >= 0.85:
            return 0.20
        if dd_ratio >= 0.60:
            return 0.50
        if dd_ratio >= 0.40:
            return 0.75
        return 1.0

    def _net_proceeds_factor(self, tick: MarketTick, ticker: str) -> float:
        half_sp = max(0.0, tick.bid_ask_bps.get(ticker, 10.0)) / 20_000.0
        fee_rate = self.tx_fee_bps / 10_000.0
        # 5bps safety buffer guarantees fee/rounding never leaves cash short of target floor
        return max(0.5, 1.0 - half_sp - fee_rate - 0.0005)

    def _collect_suitability_and_watchlist_exits(
        self,
        planner: _OrderPlanner,
        nav: float,
    ) -> None:
        account, mandate, tick = planner.account, planner.mandate, planner.tick

        # 1. Hard suitability remediation (e.g., mid-horizon rating downgrade)
        for ticker, qty in list(account.holdings.items()):
            if qty <= 1e-9:
                continue
            suit_errors = is_asset_suitable(self.assets[ticker], mandate, tick.ratings[ticker])
            if suit_errors:
                reason = f"SUITABILITY_REMEDIATION:{'+'.join(suit_errors)}"
                planner.forced_liquidations[ticker] = reason
                planner.schedule_sell(ticker, qty, reason)

        if not self.enable_watchlist_protection:
            return

        # 1b. Early-warning credit watchlist protection (Yubi Accumn / PoleStar signal)
        for ticker in list(account.holdings.keys()):
            avail = planner.available_qty(ticker)
            if avail <= 1e-9:
                continue
            spec = self.assets[ticker]
            outlook = tick.outlooks.get(ticker, CreditOutlook.STABLE)
            if not spec.is_fixed_income or outlook not in (
                CreditOutlook.NEGATIVE_WATCH,
                CreditOutlook.DEFAULT_WATCH,
            ):
                continue
            planner.warnings.append(f"CREDIT_WATCHLIST:{ticker}:{outlook.value}")
            if (
                outlook == CreditOutlook.DEFAULT_WATCH
                or tick.ratings[ticker] <= mandate.min_bond_rating
            ):
                planner.schedule_sell(ticker, avail, f"WATCHLIST_CLIFF_EXIT:{outlook.value}")
            else:
                cap_val = 0.5 * mandate.max_single_asset_pct * nav
                cur_val = avail * tick.prices[ticker]
                if cur_val > cap_val:
                    trim_qty = (cur_val - cap_val) / tick.prices[ticker]
                    planner.schedule_sell(ticker, trim_qty, "WATCHLIST_HALF_TRIM")

    def _trim_single_asset_drift(self, planner: _OrderPlanner, nav: float) -> None:
        max_val = planner.mandate.max_single_asset_pct * nav * 0.995
        for ticker in list(planner.account.holdings.keys()):
            avail = planner.available_qty(ticker)
            if avail <= 1e-9:
                continue
            price = planner.tick.prices[ticker]
            val = avail * price
            if val > max_val:
                planner.schedule_sell(ticker, (val - max_val) / price, "PASSIVE_SINGLE_ASSET_TRIM")

    def _trim_group_drift(
        self,
        planner: _OrderPlanner,
        nav: float,
        group_key_fn: Callable[[AssetSpec], str],
        cap_pct: float,
        reason_prefix: str,
    ) -> None:
        grouped: Dict[str, List[str]] = {}
        for ticker in planner.account.holdings:
            if planner.available_qty(ticker) > 1e-9:
                grouped.setdefault(group_key_fn(self.assets[ticker]), []).append(ticker)

        max_val = cap_pct * nav * 0.995
        tick = planner.tick
        for group_name, tickers in grouped.items():
            total_val = sum(planner.available_qty(t) * tick.prices[t] for t in tickers)
            if total_val <= max_val:
                continue
            excess_val = total_val - max_val
            for t in sorted(
                tickers,
                key=lambda x: planner.available_qty(x) * tick.prices[x],
                reverse=True,
            ):
                if excess_val <= 1e-4:
                    break
                if t in tick.halted:
                    planner.warnings.append(f"HALTED_PENDING_LIQUIDATION:{t}:{reason_prefix}")
                    continue
                t_val = planner.available_qty(t) * tick.prices[t]
                trim_val = min(t_val, excess_val)
                if planner.schedule_sell(t, trim_val / tick.prices[t], f"{reason_prefix}:{group_name}"):
                    excess_val -= trim_val

    def _trim_duration_drift(self, planner: _OrderPlanner, nav: float) -> None:
        tick = planner.tick
        rem_dur_dollars = sum(
            planner.available_qty(t) * tick.prices[t] * self.assets[t].duration_years
            for t in planner.account.holdings
        )
        target_dur_dollars = planner.mandate.max_portfolio_duration * nav * 0.995
        if rem_dur_dollars <= target_dur_dollars:
            return

        excess_dur_dollars = rem_dur_dollars - target_dur_dollars
        for t in sorted(
            planner.account.holdings.keys(),
            key=lambda x: self.assets[x].duration_years,
            reverse=True,
        ):
            dur = self.assets[t].duration_years
            if dur <= 0.0 or excess_dur_dollars <= 1e-4:
                continue
            if t in tick.halted:
                planner.warnings.append(f"HALTED_PENDING_LIQUIDATION:{t}:PASSIVE_DURATION_TRIM")
                continue
            avail = planner.available_qty(t)
            if avail <= 1e-9:
                continue
            max_dur_contrib = avail * tick.prices[t] * dur
            trim_dur = min(max_dur_contrib, excess_dur_dollars)
            trim_qty = math.ceil((trim_dur / (tick.prices[t] * dur)) * 1e6) / 1e6
            if planner.schedule_sell(t, min(avail, trim_qty), "PASSIVE_DURATION_TRIM"):
                excess_dur_dollars -= trim_dur

    def _restore_cash_buffer(self, planner: _OrderPlanner, nav: float) -> None:
        tick = planner.tick
        projected_cash = planner.account.cash + sum(
            q * tick.prices[t] * self._net_proceeds_factor(tick, t)
            for t, q in planner.planned.items()
        )
        min_req_cash = planner.mandate.min_cash_buffer_pct * nav * 1.005
        if projected_cash >= min_req_cash:
            return

        cash_deficit = min_req_cash - projected_cash
        for t in sorted(
            planner.account.holdings.keys(),
            key=lambda x: planner.available_qty(x) * tick.prices[x],
            reverse=True,
        ):
            if cash_deficit <= 1e-4:
                break
            if t in tick.halted:
                planner.warnings.append(f"HALTED_PENDING_LIQUIDATION:{t}:CASH_BUFFER_RESTORE")
                continue
            avail = planner.available_qty(t)
            if avail <= 1e-9:
                continue
            net_factor = self._net_proceeds_factor(tick, t)
            t_val = avail * tick.prices[t]
            trim_val = min(t_val, cash_deficit / net_factor)
            if planner.schedule_sell(t, trim_val / tick.prices[t], "CASH_BUFFER_RESTORE"):
                cash_deficit -= trim_val * net_factor

    def evaluate(
        self,
        account: AccountState,
        mandate: ClientMandate,
        tick: MarketTick,
    ) -> tuple[RiskDirective, List[ProposedOrder]]:
        """Evaluate risk metrics and emit corrective orders for any passive breaches."""
        nav = account.nav(tick.prices)
        peak = max(account.peak_nav, nav, 1e-6)
        drawdown_pct = max(0.0, (peak - nav) / peak)
        port_dur = compute_portfolio_duration(account, tick.prices, self.assets)
        cash_ratio = account.cash / nav if nav > 0.0 else 1.0
        risk_scale = self._compute_risk_scale(drawdown_pct, mandate.max_drawdown_pct)

        planner = _OrderPlanner(account=account, mandate=mandate, tick=tick)
        self._collect_suitability_and_watchlist_exits(planner, nav)
        self._trim_single_asset_drift(planner, nav)
        self._trim_group_drift(
            planner, nav, lambda s: s.issuer, mandate.max_single_issuer_pct, "PASSIVE_ISSUER_TRIM"
        )
        self._trim_group_drift(
            planner, nav, lambda s: s.sector, mandate.max_sector_pct, "PASSIVE_SECTOR_TRIM"
        )
        self._trim_duration_drift(planner, nav)
        self._restore_cash_buffer(planner, nav)

        if drawdown_pct / max(mandate.max_drawdown_pct, 1e-4) >= 0.75:
            planner.warnings.append(
                f"HIGH_DRAWDOWN:{drawdown_pct:.2%}/{mandate.max_drawdown_pct:.2%}"
            )

        directive = RiskDirective(
            client_id=mandate.client_id,
            current_nav=round(nav, 4),
            drawdown_pct=round(drawdown_pct, 6),
            portfolio_duration=round(port_dur, 4),
            cash_ratio=round(cash_ratio, 4),
            risk_scale_factor=risk_scale,
            forced_liquidations=planner.forced_liquidations,
            breach_warnings=planner.warnings,
        )
        return directive, planner.orders
