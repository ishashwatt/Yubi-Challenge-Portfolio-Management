"""Stochastic regime-switching market generator with optional adversarial shocks."""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, List, Optional

import numpy as np

from src.models import (
    AssetClass,
    AssetSpec,
    CreditOutlook,
    CreditRating,
    MarketRegime,
    MarketTick,
)


_REGIME_TRANSITIONS: Dict[MarketRegime, Dict[MarketRegime, float]] = {
    MarketRegime.NORMAL: {
        MarketRegime.NORMAL: 0.985,
        MarketRegime.RATE_HIKE: 0.006,
        MarketRegime.CREDIT_STRESS: 0.006,
        MarketRegime.LIQUIDITY_CRUNCH: 0.003,
    },
    MarketRegime.RATE_HIKE: {
        MarketRegime.NORMAL: 0.12,
        MarketRegime.RATE_HIKE: 0.84,
        MarketRegime.CREDIT_STRESS: 0.03,
        MarketRegime.LIQUIDITY_CRUNCH: 0.01,
    },
    MarketRegime.CREDIT_STRESS: {
        MarketRegime.NORMAL: 0.12,
        MarketRegime.RATE_HIKE: 0.02,
        MarketRegime.CREDIT_STRESS: 0.82,
        MarketRegime.LIQUIDITY_CRUNCH: 0.04,
    },
    MarketRegime.LIQUIDITY_CRUNCH: {
        MarketRegime.NORMAL: 0.15,
        MarketRegime.RATE_HIKE: 0.02,
        MarketRegime.CREDIT_STRESS: 0.13,
        MarketRegime.LIQUIDITY_CRUNCH: 0.70,
    },
}


class MarketSimulator:
    """Simulates multi-asset prices, yields, credit ratings, spreads, and liquidity."""

    def __init__(
        self,
        assets: Dict[str, AssetSpec],
        seed: int = 42,
        enable_adversarial_shocks: bool = True,
    ) -> None:
        self.assets = assets
        self.rng = np.random.default_rng(seed)
        self.enable_adversarial_shocks = enable_adversarial_shocks

        self._day = 0
        self._regime = MarketRegime.NORMAL
        self._policy_rate = 0.0625
        self._credit_spread_bps = 110.0

        self._prices: Dict[str, float] = {t: s.base_price for t, s in assets.items()}
        self._yields: Dict[str, float] = {t: s.base_yield for t, s in assets.items()}
        self._ratings: Dict[str, CreditRating] = {t: s.initial_rating for t, s in assets.items()}
        self._outlooks: Dict[str, CreditOutlook] = {t: CreditOutlook.STABLE for t in assets}

    def reset(self, seed: Optional[int] = None) -> MarketTick:
        """Reset market state to day 0."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._day = 0
        self._regime = MarketRegime.NORMAL
        self._policy_rate = 0.0625
        self._credit_spread_bps = 110.0
        self._prices = {t: s.base_price for t, s in self.assets.items()}
        self._yields = {t: s.base_yield for t, s in self.assets.items()}
        self._ratings = {t: s.initial_rating for t, s in self.assets.items()}
        self._outlooks = {t: CreditOutlook.STABLE for t in self.assets}
        return self._build_tick(halted=frozenset())

    def _next_regime(self) -> MarketRegime:
        if self.enable_adversarial_shocks:
            if 140 <= self._day <= 155:
                return MarketRegime.RATE_HIKE
            if 380 <= self._day <= 395:
                return MarketRegime.LIQUIDITY_CRUNCH

        probs = _REGIME_TRANSITIONS[self._regime]
        regimes = list(probs.keys())
        weights = list(probs.values())
        idx = int(self.rng.choice(len(regimes), p=weights))
        return regimes[idx]

    def step(self) -> MarketTick:
        """Advance market simulation by one trading day and return a validated MarketTick."""
        self._day += 1
        self._regime = self._next_regime()

        dt = 1.0 / 252.0
        sqrt_dt = math.sqrt(dt)

        # Regime-dependent macro drivers
        rate_drift = 0.0
        spread_target = 110.0
        vol_mult = 1.0
        spread_mult = 1.0
        adv_mult = 1.0
        eq_drift_shift = 0.0

        if self._regime == MarketRegime.RATE_HIKE:
            rate_drift = 0.035  # +3.5% annualized drift during hike window
            spread_target = 145.0
            vol_mult = 1.35
            spread_mult = 1.5
            adv_mult = 0.85
            eq_drift_shift = -0.08
        elif self._regime == MarketRegime.CREDIT_STRESS:
            rate_drift = -0.015
            spread_target = 240.0
            vol_mult = 1.65
            spread_mult = 2.2
            adv_mult = 0.65
            eq_drift_shift = -0.18
        elif self._regime == MarketRegime.LIQUIDITY_CRUNCH:
            rate_drift = -0.010
            spread_target = 310.0
            vol_mult = 2.15
            spread_mult = 3.5
            adv_mult = 0.40
            eq_drift_shift = -0.25

        # Vasicek policy rate & mean-reverting credit spread
        d_rate = (0.8 * (0.0625 - self._policy_rate) + rate_drift) * dt + 0.008 * sqrt_dt * float(
            self.rng.normal()
        )
        self._policy_rate = float(np.clip(self._policy_rate + d_rate, 0.015, 0.14))

        d_spread = 3.5 * (spread_target - self._credit_spread_bps) * dt + 28.0 * sqrt_dt * float(
            self.rng.normal()
        )
        self._credit_spread_bps = float(np.clip(self._credit_spread_bps + d_spread, 45.0, 600.0))

        # Common market equity shock factor
        common_eq_shock = float(self.rng.normal())
        common_rate_shock = d_rate
        common_spread_shock_dec = d_spread / 10_000.0

        halted: set[str] = set()
        coupons_per_unit: Dict[str, float] = {}
        matured_tickers: set[str] = set()

        if self.enable_adversarial_shocks:
            # Early-warning credit watchlist 12 days prior to downgrade (Yubi Accumn/PoleStar signal)
            if 208 <= self._day <= 219 and "CORP_A_MFG" in self._outlooks:
                self._outlooks["CORP_A_MFG"] = CreditOutlook.NEGATIVE_WATCH
            # Mid-horizon issuer downgrade event: tests dynamic compliance liquidation
            if self._day == 220 and "CORP_A_MFG" in self._ratings:
                self._ratings["CORP_A_MFG"] = CreditRating.HIGH_YIELD
                self._outlooks["CORP_A_MFG"] = CreditOutlook.DEFAULT_WATCH
                self._prices["CORP_A_MFG"] *= 0.91
                self._yields["CORP_A_MFG"] += 0.025
            # Temporary market halt on midcap ETF: tests halted-ticker guard
            if 310 <= self._day <= 312 and "EQ_MIDCAP" in self.assets:
                halted.add("EQ_MIDCAP")

        if "CORP_BBB_NBFC" in self._outlooks:
            if self._credit_spread_bps > 240.0:
                self._outlooks["CORP_BBB_NBFC"] = CreditOutlook.NEGATIVE_WATCH
            elif self._credit_spread_bps < 170.0:
                self._outlooks["CORP_BBB_NBFC"] = CreditOutlook.STABLE

        for ticker, spec in self.assets.items():
            if spec.maturity_day is not None and self._day == spec.maturity_day + 1:
                self._prices[ticker] = spec.base_price
                self._yields[ticker] = spec.base_yield

            if ticker in halted:
                continue

            if spec.asset_class == AssetClass.EQUITY_ETF:
                mu = 0.085 + 0.015 * (spec.risk_level - 3) + eq_drift_shift
                sigma = spec.base_annual_vol * vol_mult
                z = 0.70 * common_eq_shock + math.sqrt(1.0 - 0.70**2) * float(self.rng.normal())
                ret = (mu - 0.5 * sigma * sigma) * dt + sigma * sqrt_dt * z
                self._prices[ticker] = max(1.0, self._prices[ticker] * math.exp(ret))
            else:
                # Fixed income: carry + duration/convexity price impact + spread sensitivity
                credit_beta = max(0.0, float(CreditRating.SOVEREIGN - self._ratings[ticker]) * 0.45)
                dy = (
                    common_rate_shock
                    + credit_beta * common_spread_shock_dec
                    + 0.004 * sqrt_dt * float(self.rng.normal())
                )
                self._yields[ticker] = float(np.clip(self._yields[ticker] + dy, 0.01, 0.25))

                carry_ret = self._yields[ticker] * dt
                dur_ret = -spec.duration_years * dy + 0.5 * spec.convexity * (dy**2)
                idio_vol = spec.base_annual_vol * 0.25 * vol_mult
                idio_ret = idio_vol * sqrt_dt * float(self.rng.normal())

                total_ret = carry_ret + dur_ret + idio_ret
                self._prices[ticker] = max(10.0, self._prices[ticker] * math.exp(total_ret))

                # Ex-coupon payout on semi-annual schedule (conserves total return)
                if spec.coupon_interval_days > 0 and self._day % spec.coupon_interval_days == 0:
                    coupon = round(spec.base_price * (spec.base_yield / 2.0), 6)
                    if self._prices[ticker] > coupon + 10.0:
                        self._prices[ticker] -= coupon
                        coupons_per_unit[ticker] = coupon

                # Par maturity redemption
                if spec.maturity_day is not None and self._day == spec.maturity_day:
                    self._prices[ticker] = spec.base_price
                    matured_tickers.add(ticker)
                    halted.add(ticker)  # Prevent trading matured series until Day t+1 roll

        return self._build_tick(
            halted=frozenset(halted),
            spread_mult=spread_mult,
            adv_mult=adv_mult,
            coupons_per_unit=coupons_per_unit,
            matured_tickers=frozenset(matured_tickers),
        )

    def _build_tick(
        self,
        halted: FrozenSet[str],
        spread_mult: float = 1.0,
        adv_mult: float = 1.0,
        coupons_per_unit: Optional[Dict[str, float]] = None,
        matured_tickers: FrozenSet[str] = frozenset(),
    ) -> MarketTick:
        bid_ask_bps: Dict[str, float] = {}
        adv_notional: Dict[str, float] = {}
        for ticker, spec in self.assets.items():
            noise = float(self.rng.uniform(0.85, 1.15))
            watch_mult = (
                1.5
                if self._outlooks.get(ticker)
                in (CreditOutlook.NEGATIVE_WATCH, CreditOutlook.DEFAULT_WATCH)
                else 1.0
            )
            bid_ask_bps[ticker] = round(
                spec.base_spread_bps * spread_mult * watch_mult * noise, 4
            )
            adv_notional[ticker] = round(spec.base_adv_notional * adv_mult * noise, 2)

        return MarketTick(
            day=self._day,
            regime=self._regime,
            policy_rate=round(self._policy_rate, 6),
            credit_spread_bps=round(self._credit_spread_bps, 2),
            prices={k: round(v, 6) for k, v in self._prices.items()},
            yields={k: round(v, 6) for k, v in self._yields.items()},
            ratings=dict(self._ratings),
            outlooks=dict(self._outlooks),
            bid_ask_bps=bid_ask_bps,
            adv_notional=adv_notional,
            coupons_per_unit=coupons_per_unit or {},
            matured_tickers=matured_tickers,
            halted=halted,
        )

    def generate_horizon(self, num_days: int) -> List[MarketTick]:
        """Generate a complete sequence of daily ticks including day 0."""
        ticks = [self.reset()]
        for _ in range(num_days):
            ticks.append(self.step())
        return ticks
