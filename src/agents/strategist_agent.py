"""PortfolioStrategistAgent: Computes dynamic risk-adjusted weights and rebalance orders."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, List

import numpy as np

from src.compliance.gatekeeper import is_asset_suitable
from src.models import (
    AccountState,
    AssetClass,
    AssetSpec,
    ClientMandate,
    CreditOutlook,
    MacroView,
    MarketTick,
    OrderSide,
    ProposedOrder,
    RiskDirective,
)


class PortfolioStrategistAgent:
    """Computes constrained inverse-vol + macro-tilted target weights per client."""

    def __init__(
        self,
        assets: Dict[str, AssetSpec],
        lookback: int = 20,
        enable_watchlist_protection: bool = True,
    ) -> None:
        self.assets = assets
        self.lookback = lookback
        self.enable_watchlist_protection = enable_watchlist_protection
        self._price_history: Deque[Dict[str, float]] = deque(maxlen=lookback + 1)
        self._vol_cache: Dict[str, float] = {}
        self._issuer_by_ticker: Dict[str, str] = {t: s.issuer for t, s in assets.items()}
        self._sector_by_ticker: Dict[str, str] = {t: s.sector for t, s in assets.items()}

    def update_history(self, tick: MarketTick) -> None:
        """Record market tick prices for rolling volatility estimation."""
        self._price_history.append(dict(tick.prices))
        self._vol_cache.clear()

    def _estimate_vols(self, tickers: List[str]) -> Dict[str, float]:
        missing = [t for t in tickers if t not in self._vol_cache]
        if missing:
            hist = list(self._price_history)
            for t in missing:
                spec_vol = self.assets[t].base_annual_vol
                pts = [h[t] for h in hist if t in h]
                if len(pts) >= 5:
                    series = np.array(pts, dtype=float)
                    rets = np.diff(np.log(np.maximum(series, 1e-6)))
                    realized = float(np.std(rets) * np.sqrt(252.0))
                    self._vol_cache[t] = max(0.005, 0.5 * spec_vol + 0.5 * realized)
                else:
                    self._vol_cache[t] = spec_vol
        return {t: self._vol_cache[t] for t in tickers}

    def compute_target_weights(
        self,
        mandate: ClientMandate,
        tick: MarketTick,
        macro_view: MacroView,
        risk_directive: RiskDirective,
    ) -> Dict[str, float]:
        """Compute feasible target portfolio weights respecting mandate limits."""
        eligible = [
            t
            for t, spec in self.assets.items()
            if t not in tick.halted
            and not is_asset_suitable(spec, mandate, tick.ratings[t])
            and not (
                self.enable_watchlist_protection
                and spec.is_fixed_income
                and tick.outlooks.get(t, CreditOutlook.STABLE)
                in (CreditOutlook.NEGATIVE_WATCH, CreditOutlook.DEFAULT_WATCH)
            )
        ]
        if not eligible:
            return {}

        vols = self._estimate_vols(eligible)
        investable_budget = max(0.0, 1.0 - max(mandate.min_cash_buffer_pct, 0.02) - 0.015)

        # Effective risk scaling blends macro view & client drawdown throttle
        active_risk_mult = macro_view.risk_budget_multiplier * risk_directive.risk_scale_factor
        tier_norm = (mandate.risk_tier.value - 1) / 4.0

        raw_scores: Dict[str, float] = {}
        for t in eligible:
            spec = self.assets[t]
            vol = max(vols[t], 0.015)

            # Expected return proxy: bond YTM or equity risk-premium over policy rate
            if spec.asset_class == AssetClass.EQUITY_ETF:
                exp_ret = tick.policy_rate + 0.025 + 0.015 * (spec.risk_level - 3)
                macro_tilt = (0.45 + 0.75 * tier_norm) * active_risk_mult
            elif spec.asset_class == AssetClass.TREASURY_BILL:
                exp_ret = tick.yields[t]
                macro_tilt = (1.35 - 0.55 * tier_norm) * (1.4 - 0.4 * active_risk_mult)
            else:
                exp_ret = tick.yields[t]
                dur_penalty = max(
                    0.35, 1.0 + macro_view.duration_tilt * (spec.duration_years / 8.0)
                )
                macro_tilt = dur_penalty * (0.75 + 0.25 * active_risk_mult)

            # Mild risk-adjusted utility (sqrt-vol dampening avoids 100% T-Bill collapse)
            risk_affinity = 1.0 + 0.60 * tier_norm * ((spec.risk_level - 1) / 4.0)
            raw_scores[t] = max(1e-4, (exp_ret / (vol**0.65)) * risk_affinity * macro_tilt)

        return self._water_fill_weights(eligible, raw_scores, mandate, investable_budget)

    def _group_totals(
        self,
        eligible: List[str],
        weights: Dict[str, float],
        group_map: Dict[str, str],
    ) -> Dict[str, float]:
        totals: Dict[str, float] = {}
        for t in eligible:
            k = group_map[t]
            totals[k] = totals.get(k, 0.0) + weights[t]
        return totals

    def _apply_group_cap(
        self,
        eligible: List[str],
        weights: Dict[str, float],
        group_map: Dict[str, str],
        cap: float,
    ) -> None:
        totals = self._group_totals(eligible, weights, group_map)
        for t in eligible:
            k = group_map[t]
            if totals[k] > cap > 0.0:
                weights[t] *= cap / totals[k]

    def _water_fill_weights(
        self,
        eligible: List[str],
        raw_scores: Dict[str, float],
        mandate: ClientMandate,
        investable_budget: float,
    ) -> Dict[str, float]:
        """Project unconstrained utility scores onto asset, issuer, sector, and duration caps."""
        total_score = sum(raw_scores.values())
        if total_score <= 0.0 or investable_budget <= 0.0:
            return {t: 0.0 for t in eligible}

        weights = {t: (raw_scores[t] / total_score) * investable_budget for t in eligible}
        max_dur = mandate.max_portfolio_duration * 0.94

        for _ in range(10):
            for t in eligible:
                weights[t] = min(weights[t], mandate.max_single_asset_pct * 0.95)
            self._apply_group_cap(
                eligible, weights, self._issuer_by_ticker, mandate.max_single_issuer_pct * 0.95
            )
            self._apply_group_cap(
                eligible, weights, self._sector_by_ticker, mandate.max_sector_pct * 0.95
            )

            port_dur = sum(weights[t] * self.assets[t].duration_years for t in eligible)
            if port_dur > max_dur and port_dur > 0.0:
                scale = max_dur / port_dur
                for t in eligible:
                    if self.assets[t].duration_years > max_dur:
                        weights[t] *= scale

            remaining = investable_budget - sum(weights.values())
            if remaining <= 1e-4:
                break

            issuer_totals = self._group_totals(eligible, weights, self._issuer_by_ticker)
            sector_totals = self._group_totals(eligible, weights, self._sector_by_ticker)
            port_dur = sum(weights[t] * self.assets[t].duration_years for t in eligible)

            uncapped = [
                t
                for t in eligible
                if weights[t] < mandate.max_single_asset_pct * 0.94
                and issuer_totals[self._issuer_by_ticker[t]] < mandate.max_single_issuer_pct * 0.94
                and sector_totals[self._sector_by_ticker[t]] < mandate.max_sector_pct * 0.94
                and (self.assets[t].duration_years <= max_dur or port_dur < max_dur * 0.90)
            ]
            uncapped_score = sum(raw_scores[t] for t in uncapped)
            if not uncapped or uncapped_score <= 0.0:
                break
            for t in uncapped:
                weights[t] += remaining * (raw_scores[t] / uncapped_score)

        return weights

    def propose_orders(
        self,
        account: AccountState,
        mandate: ClientMandate,
        tick: MarketTick,
        macro_view: MacroView,
        risk_directive: RiskDirective,
    ) -> List[ProposedOrder]:
        """Generate SELL-first then BUY rebalance orders when drift exceeds threshold."""
        nav = account.nav(tick.prices)
        if nav <= 0.0:
            return []

        targets = self.compute_target_weights(mandate, tick, macro_view, risk_directive)
        sells: List[ProposedOrder] = []
        buys: List[ProposedOrder] = []

        all_tickers = sorted(set(account.holdings.keys()) | set(targets.keys()))
        seq = 1
        for t in all_tickers:
            if t in tick.halted:
                continue
            price = tick.prices.get(t, 0.0)
            if price <= 0.0:
                continue

            cur_qty = account.holdings.get(t, 0.0)
            cur_w = (cur_qty * price) / nav
            tgt_w = targets.get(t, 0.0)
            diff_w = tgt_w - cur_w

            # Trigger rebalance if drift exceeds threshold, or if deploying excess idle cash
            excess_cash_deploy = (
                diff_w >= 0.005 and (account.cash / nav) > (mandate.min_cash_buffer_pct + 0.04)
            )
            if abs(diff_w) < mandate.rebalance_threshold_pct and not excess_cash_deploy:
                continue

            diff_notional = diff_w * nav
            qty = abs(diff_notional) / price
            lot = self.assets[t].min_lot_size if t in self.assets else 1.0
            if lot > 1.0:
                qty = math.floor((qty + 1e-12) / lot) * lot
            if qty <= 1e-4 or (lot > 1.0 and qty < lot):
                continue

            if diff_w < 0.0 and cur_qty > 0.0:
                sell_qty = min(cur_qty, qty)
                sells.append(
                    ProposedOrder(
                        order_id=f"D{tick.day:04d}_{mandate.client_id}_STRAT_{seq:02d}_{t}",
                        client_id=mandate.client_id,
                        ticker=t,
                        side=OrderSide.SELL,
                        quantity=sell_qty,
                        reason=f"REBALANCE_TRIM ({macro_view.detected_regime.value})",
                        agent_source="PortfolioStrategistAgent",
                    )
                )
                seq += 1
            elif diff_w > 0.0:
                buys.append(
                    ProposedOrder(
                        order_id=f"D{tick.day:04d}_{mandate.client_id}_STRAT_{seq:02d}_{t}",
                        client_id=mandate.client_id,
                        ticker=t,
                        side=OrderSide.BUY,
                        quantity=qty,
                        reason=f"TARGET_ALLOC ({macro_view.detected_regime.value})",
                        agent_source="PortfolioStrategistAgent",
                    )
                )
                seq += 1

        # Execute SELLs before BUYs so freed liquidity is available safely
        return sells + buys
