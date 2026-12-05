"""Deterministic pre-trade and post-trade compliance gatekeeper."""

from __future__ import annotations

import math
from typing import Callable, Dict, List

from src.models import (
    AccountState,
    AssetSpec,
    ClientMandate,
    ComplianceDecision,
    ComplianceStatus,
    CreditRating,
    MarketTick,
    OrderSide,
    ProposedOrder,
)


def is_asset_suitable(
    spec: AssetSpec,
    mandate: ClientMandate,
    current_rating: CreditRating,
) -> List[str]:
    """Return list of suitability violation codes for an asset under a client mandate."""
    violations: List[str] = []
    if spec.asset_class not in mandate.allowed_asset_classes:
        violations.append("DISALLOWED_ASSET_CLASS")
    if spec.risk_level > mandate.max_risk_level:
        violations.append("RISK_LEVEL_EXCEEDED")
    if spec.is_fixed_income and current_rating < mandate.min_bond_rating:
        violations.append("BELOW_MIN_BOND_RATING")
    return violations


def compute_portfolio_duration(
    account: AccountState,
    prices: Dict[str, float],
    assets: Dict[str, AssetSpec],
) -> float:
    """Compute NAV-weighted portfolio modified duration in years (cash has duration 0)."""
    nav = account.nav(prices)
    if nav <= 0.0:
        return 0.0
    weighted_dur = sum(
        qty * prices[t] * assets[t].duration_years
        for t, qty in account.holdings.items()
        if qty > 0.0 and t in prices and t in assets
    )
    return weighted_dur / nav


def check_account_compliance(
    account: AccountState,
    mandate: ClientMandate,
    tick: MarketTick,
    assets: Dict[str, AssetSpec],
    tol: float = 1e-4,
) -> List[str]:
    """Audit post-trade account state against every hard mandate invariant."""
    violations: List[str] = []
    nav = account.nav(tick.prices)
    if account.cash < -tol:
        violations.append(f"NEGATIVE_CASH:{account.cash:.4f}")
    if nav <= 0.0:
        violations.append("NON_POSITIVE_NAV")
        return violations

    if account.cash / nav < mandate.min_cash_buffer_pct - tol:
        violations.append(
            f"CASH_BUFFER_BREACH:{account.cash / nav:.4f}<{mandate.min_cash_buffer_pct:.4f}"
        )

    issuer_vals: Dict[str, float] = {}
    sector_vals: Dict[str, float] = {}

    for ticker, qty in account.holdings.items():
        if qty < -tol:
            violations.append(f"NEGATIVE_HOLDING:{ticker}:{qty:.6f}")
        if qty <= 1e-9:
            continue
        if ticker not in assets or ticker not in tick.prices:
            violations.append(f"UNKNOWN_HOLDING:{ticker}")
            continue
        spec = assets[ticker]
        val = qty * tick.prices[ticker]
        weight = val / nav

        # Only flag active suitability/concentration if not halted (halted assets cannot be sold)
        if ticker not in tick.halted:
            suit = is_asset_suitable(spec, mandate, tick.ratings[ticker])
            for code in suit:
                violations.append(f"SUITABILITY:{ticker}:{code}")
            if weight > mandate.max_single_asset_pct + tol:
                violations.append(f"SINGLE_ASSET_CAP:{ticker}:{weight:.4f}")
            if spec.min_lot_size > 1.0:
                nearest_lot = round(qty / spec.min_lot_size) * spec.min_lot_size
                if abs(qty - nearest_lot) > 1e-5:
                    violations.append(f"LOT_SIZE_VIOLATION:{ticker}:{qty:.4f}")

        issuer_vals[spec.issuer] = issuer_vals.get(spec.issuer, 0.0) + val
        sector_vals[spec.sector] = sector_vals.get(spec.sector, 0.0) + val

    for issuer, val in issuer_vals.items():
        if val / nav > mandate.max_single_issuer_pct + tol:
            violations.append(f"ISSUER_CAP:{issuer}:{val / nav:.4f}")

    for sector, val in sector_vals.items():
        if val / nav > mandate.max_sector_pct + tol:
            violations.append(f"SECTOR_CAP:{sector}:{val / nav:.4f}")

    port_dur = compute_portfolio_duration(account, tick.prices, assets)
    if port_dur > mandate.max_portfolio_duration + tol:
        violations.append(f"DURATION_CAP:{port_dur:.4f}>{mandate.max_portfolio_duration:.4f}")

    return violations


class ComplianceGatekeeper:
    """Non-bypassable deterministic pre-trade firewall enforcing all client mandates."""

    def __init__(
        self,
        assets: Dict[str, AssetSpec],
        tx_fee_bps: float = 5.0,
        max_adv_participation: float = 0.10,
        epsilon: float = 1e-6,
    ) -> None:
        self.assets = assets
        self.tx_fee_bps = tx_fee_bps
        self.max_adv_participation = max_adv_participation
        self.epsilon = epsilon

    def _cost_rates(self, tick: MarketTick, ticker: str) -> tuple[float, float]:
        half_spread = max(0.0, tick.bid_ask_bps.get(ticker, 10.0)) / 20_000.0
        fee_rate = self.tx_fee_bps / 10_000.0
        return half_spread, fee_rate

    @staticmethod
    def _floor_qty(qty: float) -> float:
        if not math.isfinite(qty) or qty <= 0.0:
            return 0.0
        return math.floor(qty * 1_000_000.0) / 1_000_000.0

    def evaluate(
        self,
        order: ProposedOrder,
        account: AccountState,
        mandate: ClientMandate,
        tick: MarketTick,
        daily_traded_notional: float = 0.0,
    ) -> ComplianceDecision:
        """Evaluate and clip/reject a ProposedOrder against hard invariants."""
        ticker = order.ticker

        if not math.isfinite(order.quantity) or order.quantity <= self.epsilon:
            return self._reject(order, "INVALID_QUANTITY", "Quantity must be finite and positive.")

        if ticker not in self.assets or ticker not in tick.prices:
            return self._reject(order, "UNKNOWN_TICKER", f"Ticker {ticker} not in universe.")

        price = tick.prices[ticker]
        if not math.isfinite(price) or price <= 0.0:
            return self._reject(order, "INVALID_PRICE", f"Invalid price {price} for {ticker}.")

        if ticker in tick.halted:
            return self._reject(order, "ASSET_HALTED", f"{ticker} is halted on day {tick.day}.")

        nav = account.nav(tick.prices)
        if not math.isfinite(nav) or nav <= 0.0:
            return self._reject(order, "NON_POSITIVE_NAV", "Account NAV must be positive.")

        spec = self.assets[ticker]
        rating = tick.ratings[ticker]
        violated_rules: List[str] = []

        if order.side == OrderSide.SELL:
            return self._evaluate_sell(
                order, account, mandate, tick, price, nav, daily_traded_notional, violated_rules
            )

        # BUY: Strict suitability gate
        suitability_errors = is_asset_suitable(spec, mandate, rating)
        if suitability_errors:
            return ComplianceDecision(
                order_id=order.order_id,
                client_id=order.client_id,
                ticker=ticker,
                side=order.side,
                status=ComplianceStatus.REJECTED,
                requested_qty=order.quantity,
                approved_qty=0.0,
                violated_rules=suitability_errors,
                notes="Suitability gate blocked purchase.",
            )

        return self._evaluate_buy(
            order, account, mandate, tick, spec, price, nav, daily_traded_notional, violated_rules
        )

    def _evaluate_sell(
        self,
        order: ProposedOrder,
        account: AccountState,
        mandate: ClientMandate,
        tick: MarketTick,
        price: float,
        nav: float,
        daily_traded_notional: float,
        violated_rules: List[str],
    ) -> ComplianceDecision:
        held_qty = account.holdings.get(order.ticker, 0.0)
        if held_qty <= self.epsilon:
            return self._reject(order, "NO_SHORT_SELLING", "Cannot sell unheld quantity.")

        max_qty = held_qty
        if order.quantity > held_qty + self.epsilon:
            violated_rules.append("NO_SHORT_SELLING")

        if not order.is_corrective:
            adv_cap_qty = (self.max_adv_participation * tick.adv_notional[order.ticker]) / price
            if order.quantity > adv_cap_qty:
                violated_rules.append("ADV_PARTICIPATION_CAP")
            max_qty = min(max_qty, adv_cap_qty)

            rem_turnover = max(0.0, mandate.max_daily_turnover_pct * nav - daily_traded_notional)
            turnover_cap_qty = rem_turnover / price
            if order.quantity > turnover_cap_qty:
                violated_rules.append("DAILY_TURNOVER_CAP")
            max_qty = min(max_qty, turnover_cap_qty)

        raw_target = min(order.quantity, max_qty)
        lot = self.assets[order.ticker].min_lot_size

        if raw_target >= held_qty - self.epsilon and max_qty >= held_qty - 1e-12:
            # Full liquidation: preserve exact held quantity so IEEE-754 floor dust never remains
            approved_qty = held_qty
        elif lot > 1.0:
            if order.is_corrective:
                snapped = math.ceil(max(0.0, raw_target - 1e-12) / lot) * lot
                approved_qty = held_qty if snapped >= held_qty - self.epsilon else min(max_qty, snapped)
            else:
                snapped = math.floor((raw_target + 1e-12) / lot) * lot
                if snapped <= self.epsilon:
                    violated_rules.append("BELOW_MIN_LOT_SIZE")
                    approved_qty = 0.0
                elif held_qty - snapped < lot - self.epsilon and max_qty >= held_qty - 1e-12:
                    approved_qty = held_qty
                else:
                    approved_qty = snapped
        else:
            approved_qty = self._floor_qty(raw_target)
            if held_qty - approved_qty <= self.epsilon and max_qty >= held_qty - 1e-12:
                approved_qty = held_qty

        if approved_qty <= self.epsilon:
            return ComplianceDecision(
                order_id=order.order_id,
                client_id=order.client_id,
                ticker=order.ticker,
                side=order.side,
                status=ComplianceStatus.REJECTED,
                requested_qty=order.quantity,
                approved_qty=0.0,
                violated_rules=violated_rules or ["ZERO_APPROVED_QTY"],
                notes="Sell order reduced to zero by constraints.",
            )

        status = (
            ComplianceStatus.CLIPPED
            if approved_qty + self.epsilon < order.quantity
            else ComplianceStatus.APPROVED
        )
        return ComplianceDecision(
            order_id=order.order_id,
            client_id=order.client_id,
            ticker=order.ticker,
            side=order.side,
            status=status,
            requested_qty=order.quantity,
            approved_qty=approved_qty,
            violated_rules=violated_rules,
            notes="Sell evaluated deterministically.",
        )

    def _evaluate_buy(
        self,
        order: ProposedOrder,
        account: AccountState,
        mandate: ClientMandate,
        tick: MarketTick,
        spec: AssetSpec,
        price: float,
        nav: float,
        daily_traded_notional: float,
        violated_rules: List[str],
    ) -> ComplianceDecision:
        half_spread, fee_rate = self._cost_rates(tick, order.ticker)
        frictional_rate = half_spread + fee_rate
        cost_mult = 1.0 + frictional_rate

        max_notional = order.quantity * price

        # 1. Minimum cash buffer invariant (accounting for fees & slippage)
        buf = mandate.min_cash_buffer_pct
        denom_cash = cost_mult - buf * frictional_rate
        cash_headroom = max(0.0, (account.cash - buf * nav) / denom_cash) * (1.0 - 1e-7)
        if max_notional > cash_headroom + 1e-4:
            violated_rules.append("MIN_CASH_BUFFER")
            max_notional = min(max_notional, cash_headroom)

        # 2. Single-asset concentration cap
        cur_asset_val = account.holdings.get(order.ticker, 0.0) * price
        asset_headroom = self._cap_headroom(
            cur_asset_val, mandate.max_single_asset_pct, nav, frictional_rate
        )
        if max_notional > asset_headroom + 1e-4:
            violated_rules.append("SINGLE_ASSET_CAP")
            max_notional = min(max_notional, asset_headroom)

        # 3. Single-issuer & 4. Sector concentration caps
        cur_issuer_val = self._group_holding_value(account, tick, lambda s: s.issuer == spec.issuer)
        issuer_headroom = self._cap_headroom(
            cur_issuer_val, mandate.max_single_issuer_pct, nav, frictional_rate
        )
        if max_notional > issuer_headroom + 1e-4:
            violated_rules.append("ISSUER_CAP")
            max_notional = min(max_notional, issuer_headroom)

        cur_sector_val = self._group_holding_value(account, tick, lambda s: s.sector == spec.sector)
        sector_headroom = self._cap_headroom(
            cur_sector_val, mandate.max_sector_pct, nav, frictional_rate
        )
        if max_notional > sector_headroom + 1e-4:
            violated_rules.append("SECTOR_CAP")
            max_notional = min(max_notional, sector_headroom)

        # 5. Portfolio duration ceiling (cash has duration 0, so ANY bond buy adds duration)
        cur_dur_dollars = sum(
            qty * tick.prices[t] * self.assets[t].duration_years
            for t, qty in account.holdings.items()
            if qty > 0.0
        )
        max_dur = mandate.max_portfolio_duration
        asset_dur = spec.duration_years
        if asset_dur > 0.0:
            dur_headroom = max(
                0.0, (max_dur * nav - cur_dur_dollars) / (asset_dur + max_dur * frictional_rate)
            ) * (1.0 - 1e-7)
            if max_notional > dur_headroom + 1e-4:
                violated_rules.append("DURATION_CAP")
                max_notional = min(max_notional, dur_headroom)

        # 6. ADV liquidity participation limit
        adv_headroom = self.max_adv_participation * tick.adv_notional[order.ticker]
        if max_notional > adv_headroom + 1e-4:
            violated_rules.append("ADV_PARTICIPATION_CAP")
            max_notional = min(max_notional, adv_headroom)

        # 7. Daily turnover cap
        turnover_headroom = max(0.0, mandate.max_daily_turnover_pct * nav - daily_traded_notional)
        if max_notional > turnover_headroom + 1e-4:
            violated_rules.append("DAILY_TURNOVER_CAP")
            max_notional = min(max_notional, turnover_headroom)

        raw_qty = max_notional / price
        if spec.min_lot_size > 1.0:
            lot = spec.min_lot_size
            approved_qty = math.floor((raw_qty + 1e-12) / lot) * lot
            if approved_qty < lot - self.epsilon:
                violated_rules.append("BELOW_MIN_LOT_SIZE")
                approved_qty = 0.0
        else:
            approved_qty = self._floor_qty(raw_qty)

        if approved_qty <= self.epsilon:
            return ComplianceDecision(
                order_id=order.order_id,
                client_id=order.client_id,
                ticker=order.ticker,
                side=order.side,
                status=ComplianceStatus.REJECTED,
                requested_qty=order.quantity,
                approved_qty=0.0,
                violated_rules=violated_rules or ["ZERO_HEADROOM"],
                notes="Buy order rejected: zero available compliance headroom.",
            )

        status = (
            ComplianceStatus.CLIPPED
            if approved_qty + self.epsilon < order.quantity
            else ComplianceStatus.APPROVED
        )
        return ComplianceDecision(
            order_id=order.order_id,
            client_id=order.client_id,
            ticker=order.ticker,
            side=order.side,
            status=status,
            requested_qty=order.quantity,
            approved_qty=approved_qty,
            violated_rules=violated_rules,
            notes="Buy evaluated deterministically.",
        )

    def _group_holding_value(
        self,
        account: AccountState,
        tick: MarketTick,
        predicate: Callable[[AssetSpec], bool],
    ) -> float:
        return sum(
            qty * tick.prices[t]
            for t, qty in account.holdings.items()
            if qty > 0.0 and predicate(self.assets[t])
        )

    @staticmethod
    def _cap_headroom(
        current_val: float,
        cap_pct: float,
        nav: float,
        frictional_rate: float,
    ) -> float:
        numerator = cap_pct * nav - current_val
        if numerator <= 0.0:
            return 0.0
        return (numerator / (1.0 + cap_pct * frictional_rate)) * (1.0 - 1e-7)

    @staticmethod
    def _reject(order: ProposedOrder, code: str, notes: str) -> ComplianceDecision:
        return ComplianceDecision(
            order_id=order.order_id,
            client_id=order.client_id,
            ticker=order.ticker,
            side=order.side,
            status=ComplianceStatus.REJECTED,
            requested_qty=order.quantity,
            approved_qty=0.0,
            violated_rules=[code],
            notes=notes,
        )
