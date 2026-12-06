"""Generators for 10 rigorous out-of-distribution unseen market & client stress datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from src.config import SimulationConfig
from src.models import (
    AssetClass,
    AssetSpec,
    ClientMandate,
    CreditOutlook,
    CreditRating,
    MarketRegime,
    MarketTick,
    RiskTier,
)
from src.simulator.assets import build_asset_universe
from src.simulator.clients import generate_client_universe
from src.simulator.market import _REGIME_TRANSITIONS


@dataclass
class MarketScenarioSpec:
    """Parameterization for an unseen out-of-distribution market stream."""

    code: str
    name: str
    seed: int
    transitions: Dict[MarketRegime, Dict[MarketRegime, float]] = field(
        default_factory=lambda: _REGIME_TRANSITIONS
    )
    initial_policy_rate: float = 0.0625
    rate_equilibrium: float = 0.0625
    rate_kappa: float = 0.8
    eq_drift_base: float = 0.085
    vol_mult_base: float = 1.0
    bond_vol_mult: float = 1.0
    spread_target_normal: float = 110.0
    spread_mult_base: float = 1.0
    adv_mult_base: float = 1.0
    forced_regimes: List[Tuple[int, int, MarketRegime]] = field(default_factory=list)
    watchlists: List[Tuple[int, int, List[str]]] = field(default_factory=list)
    downgrades: Dict[int, List[Tuple[str, CreditRating, float]]] = field(default_factory=dict)
    halt_windows: List[Tuple[int, int, List[str]]] = field(default_factory=list)
    flash_shocks: Dict[int, Dict[str, float]] = field(default_factory=dict)
    rate_override_bps_per_day: Optional[Callable[[int], float]] = None
    coupon_interval_override: Optional[int] = None


def generate_unseen_market_horizon(
    spec: MarketScenarioSpec,
    num_days: int,
    assets: Optional[Dict[str, AssetSpec]] = None,
) -> List[MarketTick]:
    """Generate `num_days` out-of-distribution MarketTick snapshots starting at day 0."""
    assets = assets or build_asset_universe()
    rng = np.random.default_rng(spec.seed)
    regime = MarketRegime.NORMAL
    policy_rate = spec.initial_policy_rate
    credit_spread = spec.spread_target_normal
    prices = {t: s.base_price for t, s in assets.items()}
    yields = {t: s.base_yield for t, s in assets.items()}
    ratings = {t: s.initial_rating for t, s in assets.items()}
    outlooks = {t: CreditOutlook.STABLE for t in assets}

    def _build(
        day: int,
        halted: FrozenSet[str],
        spread_mult: float,
        adv_mult: float,
        coupons: Dict[str, float],
        matured: FrozenSet[str],
    ) -> MarketTick:
        ba: Dict[str, float] = {}
        adv: Dict[str, float] = {}
        for t, a in assets.items():
            noise = float(rng.uniform(0.85, 1.15))
            watch_mult = (
                1.5
                if outlooks.get(t) in (CreditOutlook.NEGATIVE_WATCH, CreditOutlook.DEFAULT_WATCH)
                else 1.0
            )
            ba[t] = round(a.base_spread_bps * spread_mult * spec.spread_mult_base * watch_mult * noise, 4)
            adv[t] = round(max(10_000.0, a.base_adv_notional * adv_mult * spec.adv_mult_base * noise), 2)
        return MarketTick(
            day=day,
            regime=regime,
            policy_rate=round(policy_rate, 6),
            credit_spread_bps=round(credit_spread, 2),
            prices={k: round(v, 6) for k, v in prices.items()},
            yields={k: round(v, 6) for k, v in yields.items()},
            ratings=dict(ratings),
            outlooks=dict(outlooks),
            bid_ask_bps=ba,
            adv_notional=adv,
            coupons_per_unit=coupons,
            matured_tickers=matured,
            halted=halted,
        )

    ticks: List[MarketTick] = [_build(0, frozenset(), 1.0, 1.0, {}, frozenset())]
    dt = 1.0 / 252.0
    sqrt_dt = math.sqrt(dt)

    for day in range(1, num_days):
        forced = next(
            (reg for start, end, reg in spec.forced_regimes if start <= day <= end), None
        )
        if forced is not None:
            regime = forced
        else:
            probs = spec.transitions[regime]
            keys = list(probs.keys())
            weights = list(probs.values())
            regime = keys[int(rng.choice(len(keys), p=weights))]

        rate_drift, spread_target = 0.0, spec.spread_target_normal
        vol_mult, spread_mult, adv_mult, eq_shift = 1.0, 1.0, 1.0, 0.0
        if regime == MarketRegime.RATE_HIKE:
            rate_drift, spread_target = 0.045, max(150.0, spec.spread_target_normal * 1.3)
            vol_mult, spread_mult, adv_mult, eq_shift = 1.4, 1.5, 0.85, -0.10
        elif regime == MarketRegime.CREDIT_STRESS:
            rate_drift, spread_target = -0.015, max(240.0, spec.spread_target_normal * 2.1)
            vol_mult, spread_mult, adv_mult, eq_shift = 1.75, 2.3, 0.60, -0.20
        elif regime == MarketRegime.LIQUIDITY_CRUNCH:
            rate_drift, spread_target = -0.01, max(320.0, spec.spread_target_normal * 2.8)
            vol_mult, spread_mult, adv_mult, eq_shift = 2.3, 3.8, 0.35, -0.28

        d_rate = (
            spec.rate_kappa * (spec.rate_equilibrium - policy_rate) + rate_drift
        ) * dt + 0.009 * spec.bond_vol_mult * sqrt_dt * float(rng.normal())
        if spec.rate_override_bps_per_day is not None:
            d_rate += spec.rate_override_bps_per_day(day) / 10_000.0
        policy_rate = float(np.clip(policy_rate + d_rate, 0.010, 0.16))

        d_spread = 3.5 * (spread_target - credit_spread) * dt + 30.0 * sqrt_dt * float(rng.normal())
        credit_spread = float(np.clip(credit_spread + d_spread, 40.0, 650.0))

        common_eq = float(rng.normal())
        common_spread_dec = d_spread / 10_000.0
        halted: set[str] = set()
        coupons: Dict[str, float] = {}
        matured: set[str] = set()

        for start, end, w_tickers in spec.watchlists:
            if start <= day <= end:
                for t in w_tickers:
                    if t in outlooks and outlooks[t] != CreditOutlook.DEFAULT_WATCH:
                        outlooks[t] = CreditOutlook.NEGATIVE_WATCH

        for t, new_rating, px_mult in spec.downgrades.get(day, []):
            if t in ratings:
                ratings[t] = new_rating
                outlooks[t] = CreditOutlook.DEFAULT_WATCH
                prices[t] = max(10.0, prices[t] * px_mult)
                yields[t] = min(0.25, yields[t] + 0.03)

        for start, end, h_tickers in spec.halt_windows:
            if start <= day <= end:
                halted.update(h_tickers)

        for t, jump_mult in spec.flash_shocks.get(day, {}).items():
            if t in prices and t not in halted:
                prices[t] = max(1.0, prices[t] * jump_mult)

        if "CORP_BBB_NBFC" in outlooks and outlooks["CORP_BBB_NBFC"] != CreditOutlook.DEFAULT_WATCH:
            if credit_spread > 240.0:
                outlooks["CORP_BBB_NBFC"] = CreditOutlook.NEGATIVE_WATCH
            elif credit_spread < 170.0:
                outlooks["CORP_BBB_NBFC"] = CreditOutlook.STABLE

        for t, a in assets.items():
            if a.maturity_day is not None and day == a.maturity_day + 1:
                prices[t] = a.base_price
                yields[t] = a.base_yield
            if t in halted:
                continue
            if a.asset_class == AssetClass.EQUITY_ETF:
                mu = spec.eq_drift_base + 0.015 * (a.risk_level - 3) + eq_shift
                sigma = a.base_annual_vol * vol_mult * spec.vol_mult_base
                z = 0.72 * common_eq + math.sqrt(1.0 - 0.72**2) * float(rng.normal())
                ret = (mu - 0.5 * sigma * sigma) * dt + sigma * sqrt_dt * z
                prices[t] = max(1.0, prices[t] * math.exp(ret))
            else:
                credit_beta = max(0.0, float(CreditRating.SOVEREIGN - ratings[t]) * 0.45)
                dy = (
                    d_rate
                    + credit_beta * common_spread_dec
                    + 0.005 * spec.bond_vol_mult * sqrt_dt * float(rng.normal())
                )
                yields[t] = float(np.clip(yields[t] + dy, 0.01, 0.25))
                total_ret = (
                    yields[t] * dt
                    - a.duration_years * dy
                    + 0.5 * a.convexity * (dy**2)
                    + a.base_annual_vol * 0.25 * vol_mult * spec.bond_vol_mult * sqrt_dt * float(rng.normal())
                )
                prices[t] = max(10.0, prices[t] * math.exp(total_ret))
                c_int = spec.coupon_interval_override or a.coupon_interval_days
                if c_int > 0 and day % c_int == 0:
                    c_amt = round(a.base_price * (a.base_yield / 2.0), 6)
                    if prices[t] > c_amt + 10.0:
                        prices[t] -= c_amt
                        coupons[t] = c_amt
                if a.maturity_day is not None and day == a.maturity_day:
                    prices[t] = a.base_price
                    matured.add(t)
                    halted.add(t)

        ticks.append(_build(day, frozenset(halted), spread_mult, adv_mult, coupons, frozenset(matured)))
    return ticks


@dataclass
class UnseenDatasetBundle:
    """Complete dataset bundle: config, custom mandates, and unseen tick sequence."""

    code: str
    description: str
    config: SimulationConfig
    mandates: List[ClientMandate]
    ticks: List[MarketTick]


def _skewed_whales_and_micro_mandates(num_clients: int, seed: int) -> List[ClientMandate]:
    base = generate_client_universe(num_clients=num_clients, seed=seed)
    out: List[ClientMandate] = []
    for i, m in enumerate(base):
        # Alternate between $50k micro-accounts and $25M-$45M mega-accounts
        if i % 2 == 0:
            out.append(
                m.model_copy(
                    update={
                        "risk_tier": RiskTier.CONSERVATIVE,
                        "initial_capital": round(50_000.0 + (i % 5) * 15_000.0, 2),
                        "max_risk_level": 2,
                        "min_bond_rating": CreditRating.AA,
                        "allowed_asset_classes": frozenset(
                            {AssetClass.TREASURY_BILL, AssetClass.GOVT_BOND, AssetClass.CORP_BOND}
                        ),
                        "max_portfolio_duration": 3.2,
                        "min_cash_buffer_pct": 0.08,
                    }
                )
            )
        else:
            out.append(
                m.model_copy(
                    update={
                        "risk_tier": RiskTier.INSTITUTIONAL_TREASURY,
                        "initial_capital": round(25_000_000.0 + (i % 6) * 4_500_000.0, 2),
                        "max_risk_level": 2,
                        "min_bond_rating": CreditRating.AAA,
                        "allowed_asset_classes": frozenset(
                            {AssetClass.TREASURY_BILL, AssetClass.GOVT_BOND, AssetClass.CORP_BOND}
                        ),
                        "max_portfolio_duration": 2.8,
                        "min_cash_buffer_pct": 0.12,
                    }
                )
            )
    return out


def _tight_turnover_mandates(num_clients: int, seed: int) -> List[ClientMandate]:
    base = generate_client_universe(num_clients=num_clients, seed=seed)
    return [
        m.model_copy(
            update={
                "max_daily_turnover_pct": min(m.max_daily_turnover_pct, 0.12),
                "min_cash_buffer_pct": max(m.min_cash_buffer_pct, 0.09),
            }
        )
        for m in base
    ]


def build_10_unseen_datasets(num_clients: int = 50, num_days: int = 504) -> List[UnseenDatasetBundle]:
    """Build 10 distinct out-of-distribution unseen stress datasets."""
    d_scale = num_days / 504.0

    def d(day: int) -> int:
        return max(5, min(num_days - 2, int(round(day * d_scale))))

    stagflation_trans = {
        MarketRegime.NORMAL: {MarketRegime.NORMAL: 0.90, MarketRegime.RATE_HIKE: 0.07, MarketRegime.CREDIT_STRESS: 0.02, MarketRegime.LIQUIDITY_CRUNCH: 0.01},
        MarketRegime.RATE_HIKE: {MarketRegime.NORMAL: 0.05, MarketRegime.RATE_HIKE: 0.88, MarketRegime.CREDIT_STRESS: 0.05, MarketRegime.LIQUIDITY_CRUNCH: 0.02},
        MarketRegime.CREDIT_STRESS: {MarketRegime.NORMAL: 0.08, MarketRegime.RATE_HIKE: 0.12, MarketRegime.CREDIT_STRESS: 0.74, MarketRegime.LIQUIDITY_CRUNCH: 0.06},
        MarketRegime.LIQUIDITY_CRUNCH: {MarketRegime.NORMAL: 0.10, MarketRegime.RATE_HIKE: 0.10, MarketRegime.CREDIT_STRESS: 0.15, MarketRegime.LIQUIDITY_CRUNCH: 0.65},
    }

    bull_trans = {
        MarketRegime.NORMAL: {MarketRegime.NORMAL: 0.992, MarketRegime.RATE_HIKE: 0.003, MarketRegime.CREDIT_STRESS: 0.003, MarketRegime.LIQUIDITY_CRUNCH: 0.002},
        MarketRegime.RATE_HIKE: {MarketRegime.NORMAL: 0.35, MarketRegime.RATE_HIKE: 0.60, MarketRegime.CREDIT_STRESS: 0.04, MarketRegime.LIQUIDITY_CRUNCH: 0.01},
        MarketRegime.CREDIT_STRESS: {MarketRegime.NORMAL: 0.35, MarketRegime.RATE_HIKE: 0.05, MarketRegime.CREDIT_STRESS: 0.55, MarketRegime.LIQUIDITY_CRUNCH: 0.05},
        MarketRegime.LIQUIDITY_CRUNCH: {MarketRegime.NORMAL: 0.40, MarketRegime.RATE_HIKE: 0.05, MarketRegime.CREDIT_STRESS: 0.15, MarketRegime.LIQUIDITY_CRUNCH: 0.40},
    }

    flash_day1 = d(90)
    flash_day2 = d(300)
    flash_shocks: Dict[int, Dict[str, float]] = {}
    for offset in range(5):
        flash_shocks[flash_day1 + offset] = {
            "EQ_DIVIDEND": 0.955, "EQ_LARGECAP": 0.945, "EQ_MIDCAP": 0.935,
            "CORP_A_MFG": 0.975, "CORP_BBB_NBFC": 0.970,
        }
        flash_shocks[flash_day2 + offset] = {
            "EQ_DIVIDEND": 0.960, "EQ_LARGECAP": 0.950, "EQ_MIDCAP": 0.940,
            "CORP_AA_TEL": 0.980,
        }
    for offset in range(6, 14):
        flash_shocks[flash_day1 + offset] = {"EQ_DIVIDEND": 1.028, "EQ_LARGECAP": 1.035, "EQ_MIDCAP": 1.042}
        flash_shocks[flash_day2 + offset] = {"EQ_DIVIDEND": 1.025, "EQ_LARGECAP": 1.032, "EQ_MIDCAP": 1.038}

    specs: List[Tuple[MarketScenarioSpec, Optional[SimulationConfig], Optional[List[ClientMandate]], str]] = [
        (
            MarketScenarioSpec(
                code="DS-01", name="Stagflation Hike Cycle", seed=1001,
                transitions=stagflation_trans, initial_policy_rate=0.065, rate_equilibrium=0.105,
                eq_drift_base=-0.06, vol_mult_base=1.25, spread_target_normal=175.0,
                forced_regimes=[(d(40), d(110), MarketRegime.RATE_HIKE), (d(260), d(320), MarketRegime.RATE_HIKE)],
            ),
            None, None, "Persistent 6.5%->11%+ hike cycle with negative equity drift",
        ),
        (
            MarketScenarioSpec(
                code="DS-02", name="Yield Curve Whip & Inversion", seed=1002,
                bond_vol_mult=2.0, rate_override_bps_per_day=lambda day: 8.0 * math.sin(day / 12.0),
                forced_regimes=[(d(60), d(85), MarketRegime.RATE_HIKE)],
            ),
            None, None, "Rapid +/-300bps rate swings and 2x bond vol testing duration trims",
        ),
        (
            MarketScenarioSpec(
                code="DS-03", name="Unwarned Multi-Issuer Downgrades", seed=1003,
                downgrades={
                    d(75): [("CORP_BBB_NBFC", CreditRating.HIGH_YIELD, 0.89)],
                    d(195): [("CORP_A_MFG", CreditRating.HIGH_YIELD, 0.90)],
                    d(340): [("CORP_AA_TEL", CreditRating.BBB, 0.92)],
                },
            ),
            None, None, "3 sudden issuer rating cliffs with zero prior NEGATIVE_WATCH warning",
        ),
        (
            MarketScenarioSpec(
                code="DS-04", name="Downgrade During Multi-Day Halt Trap", seed=1004,
                downgrades={d(150): [("CORP_A_MFG", CreditRating.HIGH_YIELD, 0.88)]},
                halt_windows=[
                    (d(150), d(154), ["CORP_A_MFG"]),
                    (d(150), d(153), ["EQ_LARGECAP"]),
                ],
            ),
            None, None, "5-day halt overlaps CORP_A_MFG downgrade and EQ_LARGECAP freeze",
        ),
        (
            MarketScenarioSpec(
                code="DS-05", name="Flash Crash & V-Shaped Rebound", seed=1005,
                forced_regimes=[
                    (flash_day1, flash_day1 + 5, MarketRegime.LIQUIDITY_CRUNCH),
                    (flash_day2, flash_day2 + 5, MarketRegime.LIQUIDITY_CRUNCH),
                ],
                flash_shocks=flash_shocks,
            ),
            None, None, "Two -25% equity crashes followed immediately by sharp V-shaped rebounds",
        ),
        (
            MarketScenarioSpec(
                code="DS-06", name="Chronic Illiquidity & 350bps Spreads", seed=1006,
                spread_target_normal=220.0, spread_mult_base=3.2, adv_mult_base=0.16,
                forced_regimes=[(d(120), d(240), MarketRegime.LIQUIDITY_CRUNCH)],
            ),
            None, None, "16% ADV wall and 3x-4x bid-ask spreads forcing daily ADV clipping",
        ),
        (
            MarketScenarioSpec(
                code="DS-07", name="Deflationary Equity Melt-Up", seed=1007,
                transitions=bull_trans, rate_equilibrium=0.02, eq_drift_base=0.28,
                spread_target_normal=55.0,
            ),
            None, None, "2% rates + 28%/yr equity bull stressing passive upside drift caps",
        ),
        (
            MarketScenarioSpec(
                code="DS-08", name="High-Friction Tight-Turnover Squeeze", seed=1008,
                spread_mult_base=1.8,
                downgrades={d(220): [("CORP_A_MFG", CreditRating.HIGH_YIELD, 0.91)]},
                forced_regimes=[(d(140), d(160), MarketRegime.CREDIT_STRESS)],
            ),
            SimulationConfig(num_clients=num_clients, num_days=num_days, seed=1008, tx_fee_bps=35.0),
            _tight_turnover_mandates(num_clients, 1008),
            "35bps tx fees (7x normal) + 12% daily turnover ceiling + 9% cash floors",
        ),
        (
            MarketScenarioSpec(
                code="DS-09", name="Skewed Micro ($50k) & Whale ($50M) Cohort", seed=1009,
                downgrades={d(210): [("CORP_A_MFG", CreditRating.HIGH_YIELD, 0.91)]},
                forced_regimes=[(d(130), d(150), MarketRegime.RATE_HIKE), (d(320), d(340), MarketRegime.LIQUIDITY_CRUNCH)],
            ),
            SimulationConfig(num_clients=num_clients, num_days=num_days, seed=1009),
            _skewed_whales_and_micro_mandates(num_clients, 1009),
            "Half $50k Conservative lot-constrained accounts, half $25M-$45M Treasuries",
        ),
        (
            MarketScenarioSpec(
                code="DS-10", name="Shuffled Multi-Shock Chaos Stream", seed=1010,
                vol_mult_base=1.35, bond_vol_mult=1.4, spread_mult_base=1.6, adv_mult_base=0.55,
                coupon_interval_override=63,
                watchlists=[(d(170), d(179), ["CORP_AA_ENERGY"]), (d(290), d(299), ["CORP_BBB_NBFC"])],
                downgrades={
                    d(180): [("CORP_AA_ENERGY", CreditRating.BBB, 0.91)],
                    d(300): [("CORP_BBB_NBFC", CreditRating.HIGH_YIELD, 0.87)],
                },
                halt_windows=[
                    (d(95), d(97), ["GSEC_10Y"]),
                    (d(230), d(232), ["CORP_AAA_INFRA"]),
                    (d(370), d(372), ["EQ_DIVIDEND"]),
                ],
                forced_regimes=[
                    (d(90), d(105), MarketRegime.CREDIT_STRESS),
                    (d(225), d(240), MarketRegime.LIQUIDITY_CRUNCH),
                    (d(365), d(385), MarketRegime.RATE_HIKE),
                ],
            ),
            None, None, "Quarterly coupons, shuffled shocks, overlapping halts & multi-downgrades",
        ),
    ]

    assets = build_asset_universe()
    bundles: List[UnseenDatasetBundle] = []
    for mspec, custom_cfg, custom_mandates, desc in specs:
        cfg = custom_cfg or SimulationConfig(num_clients=num_clients, num_days=num_days, seed=mspec.seed)
        mandates = custom_mandates or generate_client_universe(num_clients=num_clients, seed=mspec.seed)
        ticks = generate_unseen_market_horizon(mspec, num_days=num_days, assets=assets)
        bundles.append(
            UnseenDatasetBundle(
                code=mspec.code,
                description=desc,
                config=cfg,
                mandates=mandates,
                ticks=ticks,
            )
        )
    return bundles
