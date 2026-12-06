"""MacroRegimeAgent: Infers market regime and risk budget from observable market data."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List

import numpy as np

from src.models import AssetClass, AssetSpec, MacroView, MarketRegime, MarketTick


class MacroRegimeAgent:
    """Estimates market stress, rate direction, and macro regime strictly from observables."""

    def __init__(self, assets: Dict[str, AssetSpec], lookback: int = 20) -> None:
        self.assets = assets
        self.lookback = lookback
        self._price_history: Deque[Dict[str, float]] = deque(maxlen=lookback + 1)
        self._spread_history: Deque[float] = deque(maxlen=lookback + 1)
        self._rate_history: Deque[float] = deque(maxlen=lookback + 1)

    def observe(self, tick: MarketTick) -> MacroView:
        """Ingest current MarketTick and emit a MacroView without reading hidden state."""
        self._price_history.append(dict(tick.prices))
        self._spread_history.append(tick.credit_spread_bps)
        self._rate_history.append(tick.policy_rate)

        if len(self._price_history) < 4:
            return MacroView(
                day=tick.day,
                detected_regime=MarketRegime.NORMAL,
                stress_score=0.10,
                risk_budget_multiplier=1.0,
                duration_tilt=0.0,
                rationale="Warmup window; baseline neutral allocation.",
            )

        eq_tickers = [t for t, s in self.assets.items() if s.asset_class == AssetClass.EQUITY_ETF]
        eq_vols: List[float] = []
        hist = list(self._price_history)
        for t in eq_tickers:
            series = np.array([h[t] for h in hist], dtype=float)
            rets = np.diff(np.log(np.maximum(series, 1e-6)))
            if len(rets) >= 2:
                eq_vols.append(float(np.std(rets) * np.sqrt(252.0)))

        avg_eq_vol = float(np.mean(eq_vols)) if eq_vols else 0.15
        spread_now = self._spread_history[-1]
        spread_prev = self._spread_history[0]
        spread_jump = spread_now - spread_prev

        rate_change = self._rate_history[-1] - self._rate_history[0]
        avg_bid_ask = float(np.mean(list(tick.bid_ask_bps.values())))

        # Stress score combines equity realized vol, credit spread level, and liquidity width
        vol_score = np.clip((avg_eq_vol - 0.14) / 0.25, 0.0, 1.0)
        spread_score = np.clip((spread_now - 120.0) / 200.0, 0.0, 1.0)
        liq_score = np.clip((avg_bid_ask - 18.0) / 40.0, 0.0, 1.0)
        stress_score = float(np.clip(0.40 * vol_score + 0.35 * spread_score + 0.25 * liq_score, 0.0, 1.0))

        if avg_bid_ask > 35.0 or (spread_now > 240.0 and avg_eq_vol > 0.28):
            regime = MarketRegime.LIQUIDITY_CRUNCH
            risk_mult = 0.45
            dur_tilt = -0.50
            rationale = f"Wide bid-ask ({avg_bid_ask:.1f}bps) & elevated vol ({avg_eq_vol:.1%})."
        elif spread_now > 190.0 or spread_jump > 45.0:
            regime = MarketRegime.CREDIT_STRESS
            risk_mult = 0.60
            dur_tilt = -0.35
            rationale = f"Credit spreads elevated at {spread_now:.0f}bps."
        elif rate_change > 0.0025:
            regime = MarketRegime.RATE_HIKE
            risk_mult = 0.78
            dur_tilt = -0.65
            rationale = f"Rising rate trend (+{rate_change * 100:.2f}% over window); shortening duration."
        else:
            regime = MarketRegime.NORMAL
            risk_mult = float(np.clip(1.05 - 0.35 * stress_score, 0.75, 1.05))
            dur_tilt = 0.15 if stress_score < 0.2 else -0.10
            rationale = f"Benign volatility ({avg_eq_vol:.1%}) and stable spreads ({spread_now:.0f}bps)."

        return MacroView(
            day=tick.day,
            detected_regime=regime,
            stress_score=round(stress_score, 4),
            risk_budget_multiplier=round(risk_mult, 4),
            duration_tilt=round(dur_tilt, 4),
            rationale=rationale,
        )
