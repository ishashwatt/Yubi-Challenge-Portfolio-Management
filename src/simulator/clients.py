"""Generator for 50 distinct client accounts across 5 mandate archetypes."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.models import AssetClass, ClientMandate, CreditRating, RiskTier


_ARCHETYPES: Tuple[Tuple[RiskTier, Dict], ...] = (
    (
        RiskTier.CONSERVATIVE,
        {
            "label": "Conservative Retiree",
            "capital_range": (150_000.0, 750_000.0),
            "max_risk_level": 2,
            "min_bond_rating": CreditRating.AA,
            "allowed_asset_classes": frozenset(
                {AssetClass.TREASURY_BILL, AssetClass.GOVT_BOND, AssetClass.CORP_BOND}
            ),
            "max_single_asset_pct": 0.25,
            "max_single_issuer_pct": 0.45,
            "max_sector_pct": 0.65,
            "max_portfolio_duration": 3.5,
            "min_cash_buffer_pct": 0.08,
            "max_drawdown_pct": 0.06,
            "max_daily_turnover_pct": 0.20,
            "rebalance_threshold_pct": 0.02,
        },
    ),
    (
        RiskTier.MODERATE,
        {
            "label": "Moderate Income HNI",
            "capital_range": (500_000.0, 2_500_000.0),
            "max_risk_level": 3,
            "min_bond_rating": CreditRating.A,
            "allowed_asset_classes": frozenset(
                {
                    AssetClass.TREASURY_BILL,
                    AssetClass.GOVT_BOND,
                    AssetClass.CORP_BOND,
                    AssetClass.EQUITY_ETF,
                }
            ),
            "max_single_asset_pct": 0.22,
            "max_single_issuer_pct": 0.35,
            "max_sector_pct": 0.55,
            "max_portfolio_duration": 4.8,
            "min_cash_buffer_pct": 0.05,
            "max_drawdown_pct": 0.10,
            "max_daily_turnover_pct": 0.25,
            "rebalance_threshold_pct": 0.025,
        },
    ),
    (
        RiskTier.BALANCED,
        {
            "label": "Balanced Wealth Family Office",
            "capital_range": (1_000_000.0, 6_000_000.0),
            "max_risk_level": 4,
            "min_bond_rating": CreditRating.A,
            "allowed_asset_classes": frozenset(
                {
                    AssetClass.TREASURY_BILL,
                    AssetClass.GOVT_BOND,
                    AssetClass.CORP_BOND,
                    AssetClass.EQUITY_ETF,
                }
            ),
            "max_single_asset_pct": 0.25,
            "max_single_issuer_pct": 0.35,
            "max_sector_pct": 0.50,
            "max_portfolio_duration": 6.0,
            "min_cash_buffer_pct": 0.04,
            "max_drawdown_pct": 0.15,
            "max_daily_turnover_pct": 0.30,
            "rebalance_threshold_pct": 0.03,
        },
    ),
    (
        RiskTier.GROWTH,
        {
            "label": "Growth Alpha Mandate",
            "capital_range": (750_000.0, 4_000_000.0),
            "max_risk_level": 5,
            "min_bond_rating": CreditRating.BBB,
            "allowed_asset_classes": frozenset(
                {
                    AssetClass.TREASURY_BILL,
                    AssetClass.GOVT_BOND,
                    AssetClass.CORP_BOND,
                    AssetClass.EQUITY_ETF,
                }
            ),
            "max_single_asset_pct": 0.28,
            "max_single_issuer_pct": 0.38,
            "max_sector_pct": 0.55,
            "max_portfolio_duration": 8.0,
            "min_cash_buffer_pct": 0.03,
            "max_drawdown_pct": 0.22,
            "max_daily_turnover_pct": 0.35,
            "rebalance_threshold_pct": 0.03,
        },
    ),
    (
        RiskTier.INSTITUTIONAL_TREASURY,
        {
            "label": "Corporate Treasury Liquidity",
            "capital_range": (5_000_000.0, 25_000_000.0),
            "max_risk_level": 2,
            "min_bond_rating": CreditRating.AAA,
            "allowed_asset_classes": frozenset(
                {AssetClass.TREASURY_BILL, AssetClass.GOVT_BOND, AssetClass.CORP_BOND}
            ),
            "max_single_asset_pct": 0.30,
            "max_single_issuer_pct": 0.55,
            "max_sector_pct": 0.70,
            "max_portfolio_duration": 2.2,
            "min_cash_buffer_pct": 0.12,
            "max_drawdown_pct": 0.035,
            "max_daily_turnover_pct": 0.25,
            "rebalance_threshold_pct": 0.015,
        },
    ),
)


def generate_client_universe(num_clients: int = 50, seed: int = 42) -> List[ClientMandate]:
    """Create `num_clients` distinct client mandates with heterogeneous constraints."""
    rng = np.random.default_rng(seed + 101)
    clients: List[ClientMandate] = []

    for idx in range(num_clients):
        tier, cfg = _ARCHETYPES[idx % len(_ARCHETYPES)]
        lo, hi = cfg["capital_range"]
        capital = round(float(rng.uniform(lo, hi)), 2)

        # Introduce per-client heterogeneity around archetype baselines
        cash_jitter = float(rng.uniform(-0.005, 0.015))
        dur_jitter = float(rng.uniform(-0.3, 0.4))
        asset_cap_jitter = float(rng.uniform(-0.02, 0.02))

        max_asset_pct = round(float(np.clip(cfg["max_single_asset_pct"] + asset_cap_jitter, 0.15, 0.35)), 3)
        max_issuer_pct = round(max(max_asset_pct, cfg["max_single_issuer_pct"]), 3)

        clients.append(
            ClientMandate(
                client_id=f"CLI_{idx + 1:03d}",
                name=f"{cfg['label']} #{idx + 1:02d}",
                risk_tier=tier,
                initial_capital=capital,
                max_risk_level=cfg["max_risk_level"],
                min_bond_rating=cfg["min_bond_rating"],
                allowed_asset_classes=cfg["allowed_asset_classes"],
                max_single_asset_pct=max_asset_pct,
                max_single_issuer_pct=max_issuer_pct,
                max_sector_pct=cfg["max_sector_pct"],
                max_portfolio_duration=round(max(0.5, cfg["max_portfolio_duration"] + dur_jitter), 2),
                min_cash_buffer_pct=round(float(np.clip(cfg["min_cash_buffer_pct"] + cash_jitter, 0.02, 0.20)), 3),
                max_drawdown_pct=cfg["max_drawdown_pct"],
                max_daily_turnover_pct=cfg["max_daily_turnover_pct"],
                rebalance_threshold_pct=cfg["rebalance_threshold_pct"],
            )
        )

    return clients
