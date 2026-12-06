"""Quantitative financial metrics (Sharpe, Sortino, MaxDD, Calmar, Turnover)."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from src.agents.orchestrator import SimulationResult, compute_latency_percentiles
from src.compliance.gatekeeper import compute_portfolio_duration, is_asset_suitable
from src.models import ComplianceStatus, CreditRating, OrderSide, RiskTier


def compute_client_metrics(
    nav_series: List[float],
    initial_capital: float,
    total_traded_notional: float,
    total_fees: float,
    total_slippage: float,
    risk_free_annual: float = 0.06,
) -> Dict[str, float]:
    """Compute risk-adjusted performance metrics for a single client NAV curve."""
    arr = np.array([initial_capital] + nav_series, dtype=float)
    rets = np.diff(arr) / np.maximum(arr[:-1], 1e-9)

    num_days = max(1, len(nav_series))
    years = num_days / 252.0
    final_nav = float(arr[-1])
    total_return = (final_nav / initial_capital) - 1.0
    cagr = (final_nav / initial_capital) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    rf_daily = risk_free_annual / 252.0
    excess_rets = rets - rf_daily
    ann_excess = float(np.mean(excess_rets) * 252.0)

    sharpe = ann_excess / ann_vol if ann_vol > 1e-8 else 0.0

    downside = np.minimum(excess_rets, 0.0)
    downside_vol = float(np.sqrt(np.mean(downside**2)) * math.sqrt(252.0))
    sortino = ann_excess / downside_vol if downside_vol > 1e-8 else 0.0

    peaks = np.maximum.accumulate(arr)
    drawdowns = (peaks - arr) / np.maximum(peaks, 1e-9)
    max_dd = float(np.max(drawdowns))
    calmar = cagr / max_dd if max_dd > 1e-8 else 0.0

    avg_nav = float(np.mean(arr))
    ann_turnover = (total_traded_notional / max(avg_nav, 1e-9)) / max(years, 1e-6)

    return {
        "initial_capital": round(initial_capital, 2),
        "final_nav": round(final_nav, 2),
        "total_return_pct": round(total_return * 100.0, 3),
        "cagr_pct": round(cagr * 100.0, 3),
        "ann_vol_pct": round(ann_vol * 100.0, 3),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 3),
        "calmar_ratio": round(calmar, 3),
        "ann_turnover_x": round(ann_turnover, 3),
        "total_fees_usd": round(total_fees, 2),
        "total_slippage_usd": round(total_slippage, 2),
    }


def build_summary_report(result: SimulationResult) -> Dict[str, Any]:
    """Aggregate client, tier, compliance, and latency metrics into a JSON-serializable dict."""
    per_client: Dict[str, Dict[str, Any]] = {}
    by_tier: Dict[str, List[Dict[str, float]]] = {t.name: [] for t in RiskTier}

    total_initial_aum = 0.0
    total_final_aum = 0.0

    for mandate in result.mandates:
        cid = mandate.client_id
        acct = result.ledger.accounts[cid]
        metrics = compute_client_metrics(
            nav_series=result.nav_history[cid],
            initial_capital=mandate.initial_capital,
            total_traded_notional=acct.total_traded_notional,
            total_fees=acct.total_fees_paid,
            total_slippage=acct.total_slippage_paid,
        )
        per_client[cid] = {
            "name": mandate.name,
            "risk_tier": mandate.risk_tier.name,
            "total_coupons_received": round(acct.total_coupons_received, 2),
            "total_maturities_received": round(acct.total_maturities_received, 2),
            **metrics,
        }
        by_tier[mandate.risk_tier.name].append(metrics)
        total_initial_aum += mandate.initial_capital
        total_final_aum += metrics["final_nav"]

    tier_summary: Dict[str, Dict[str, float]] = {}
    for tier_name, items in by_tier.items():
        if not items:
            continue
        tier_summary[tier_name] = {
            "count": len(items),
            "avg_cagr_pct": round(float(np.mean([i["cagr_pct"] for i in items])), 3),
            "avg_vol_pct": round(float(np.mean([i["ann_vol_pct"] for i in items])), 3),
            "avg_sharpe": round(float(np.mean([i["sharpe_ratio"] for i in items])), 3),
            "avg_sortino": round(float(np.mean([i["sortino_ratio"] for i in items])), 3),
            "worst_max_dd_pct": round(float(np.max([i["max_drawdown_pct"] for i in items])), 3),
            "avg_turnover_x": round(float(np.mean([i["ann_turnover_x"] for i in items])), 3),
        }

    status_counts = result.status_counts
    latencies = compute_latency_percentiles(result.daily_latencies_ms)
    account_days = result.config.num_clients * result.config.num_days
    throughput_acct_days_per_sec = (
        account_days / result.total_wall_seconds if result.total_wall_seconds > 0 else 0.0
    )

    mandate_by_id = {m.client_id: m for m in result.mandates}
    unsuitable_trades_executed = 0
    suitability_rejections = 0
    for rec in result.ledger.audit_log:
        if any(
            r in ("DISALLOWED_ASSET_CLASS", "RISK_LEVEL_EXCEEDED", "BELOW_MIN_BOND_RATING")
            for r in rec.violated_rules
        ):
            suitability_rejections += 1
        if rec.executed_qty > 0.0 and rec.side == OrderSide.BUY:
            mandate = mandate_by_id.get(rec.client_id)
            spec = result.assets.get(rec.ticker)
            if mandate is not None and spec is not None and rec.day < len(result.ticks):
                tick_rating = result.ticks[rec.day].ratings[rec.ticker]
                if is_asset_suitable(spec, mandate, tick_rating):
                    unsuitable_trades_executed += 1

    total_coupons = sum(a.total_coupons_received for a in result.ledger.accounts.values())
    total_maturities = sum(a.total_maturities_received for a in result.ledger.accounts.values())

    return {
        "simulation": {
            "num_clients": result.config.num_clients,
            "num_days": result.config.num_days,
            "account_days_evaluated": account_days,
            "seed": result.config.seed,
            "adversarial_shocks_enabled": result.config.enable_adversarial_shocks,
            "watchlist_protection_enabled": result.config.enable_watchlist_protection,
            "wall_time_seconds": round(result.total_wall_seconds, 4),
            "throughput_account_days_per_sec": round(throughput_acct_days_per_sec, 1),
        },
        "aum": {
            "initial_total_aum": round(total_initial_aum, 2),
            "final_total_aum": round(total_final_aum, 2),
            "net_pnl": round(total_final_aum - total_initial_aum, 2),
            "aggregate_return_pct": round(
                ((total_final_aum / max(total_initial_aum, 1e-9)) - 1.0) * 100.0, 3
            ),
        },
        "lifecycle": {
            "total_coupons_paid": round(total_coupons, 2),
            "total_maturities_redeemed": round(total_maturities, 2),
        },
        "invariants": {
            "eod_compliance_breaches": len(result.eod_compliance_breaches),
            "unsuitable_trades_executed": unsuitable_trades_executed,
            "suitability_blocks_enforced": suitability_rejections,
            "orders_evaluated": result.total_orders_evaluated,
            "orders_approved": status_counts[ComplianceStatus.APPROVED],
            "orders_clipped": status_counts[ComplianceStatus.CLIPPED],
            "orders_rejected": status_counts[ComplianceStatus.REJECTED],
        },
        "latency_per_day_50_accounts": latencies,
        "tier_summary": tier_summary,
        "clients": per_client,
    }


def build_client_certificates(result: SimulationResult) -> List[Dict[str, Any]]:
    """Build Yubi Wealth segregated client IPS compliance & cashflow certificates."""
    last_tick = result.ticks[-1]
    certs: List[Dict[str, Any]] = []
    for mandate in result.mandates:
        cid = mandate.client_id
        acct = result.ledger.accounts[cid]
        nav = acct.nav(last_tick.prices)
        dur = compute_portfolio_duration(acct, last_tick.prices, result.assets)

        high_grade_val = 0.0
        proj_annual_coupon = 0.0
        for ticker, qty in acct.holdings.items():
            if qty <= 1e-9:
                continue
            spec = result.assets[ticker]
            mkt_val = qty * last_tick.prices[ticker]
            if spec.is_fixed_income and last_tick.ratings[ticker] >= CreditRating.AA:
                high_grade_val += mkt_val
            if spec.coupon_interval_days > 0:
                proj_annual_coupon += qty * spec.base_price * spec.base_yield

        client_breaches = [b for b in result.eod_compliance_breaches if f" {cid}:" in b]
        certs.append(
            {
                "client_id": cid,
                "client_name": mandate.name,
                "risk_tier": mandate.risk_tier.name,
                "compliance_status": (
                    "CERTIFIED_ZERO_BREACHES" if not client_breaches else "BREACH_DETECTED"
                ),
                "eod_breaches_count": len(client_breaches),
                "final_nav": round(nav, 2),
                "cash_balance": round(acct.cash, 2),
                "portfolio_duration_years": round(dur, 3),
                "high_grade_fi_pct": round((high_grade_val / max(nav, 1e-9)) * 100.0, 2),
                "projected_annual_coupon_income": round(proj_annual_coupon, 2),
                "total_coupons_received": round(acct.total_coupons_received, 2),
                "total_maturities_received": round(acct.total_maturities_received, 2),
            }
        )
    return certs
