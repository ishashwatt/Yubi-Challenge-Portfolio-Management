"""Console summary and self-contained HTML tear-sheet/audit dashboard exporter."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List

from src.agents.orchestrator import SimulationResult
from src.models import ComplianceStatus
from src.reporting.metrics import build_client_certificates
from src.reporting.web_ui import render_yubi_web_app


def export_reports(
    result: SimulationResult,
    summary: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Path]:
    """Write summary.json, compliance_events.json, client_certificates.json, and report.html."""
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export non-trivial compliance events (clipped, rejected, or corrective liquidations)
    notable_events: List[Dict[str, Any]] = [
        rec.model_dump()
        for rec in result.ledger.audit_log
        if rec.status != ComplianceStatus.APPROVED or rec.violated_rules
    ]
    rule_counts = Counter(
        rule for rec in notable_events for rule in rec.get("violated_rules", [])
    )
    rule_counts_dict = dict(sorted(rule_counts.items()))
    audit_path = output_dir / "compliance_events.json"
    audit_path.write_text(
        json.dumps(
            {
                "total_orders_evaluated": result.total_orders_evaluated,
                "notable_event_count": len(notable_events),
                "rule_counts": rule_counts_dict,
                "sample_events": notable_events[:200],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    certs = build_client_certificates(result)
    certs_path = output_dir / "client_certificates.json"
    certs_path.write_text(json.dumps(certs, indent=2), encoding="utf-8")

    html = render_yubi_web_app(
        result, summary, certs, notable_events, rule_counts=rule_counts_dict
    )
    html_path = output_dir / "report.html"
    html_path.write_text(html, encoding="utf-8")

    return {
        "summary": summary_path,
        "audit": audit_path,
        "certificates": certs_path,
        "html": html_path,
    }


def print_console_summary(summary: Dict[str, Any], paths: Dict[str, Path]) -> None:
    """Print a concise execution and benchmark table to stdout."""
    sim = summary["simulation"]
    aum = summary["aum"]
    life = summary["lifecycle"]
    inv = summary["invariants"]
    lat = summary["latency_per_day_50_accounts"]

    print("=" * 78)
    print("YUBI AUTONOMOUS PORTFOLIO MANAGEMENT SYSTEM — 2-YEAR SIMULATION SUMMARY")
    print("=" * 78)
    print(
        f"Scope         : {sim['num_clients']} clients x {sim['num_days']} days "
        f"({sim['account_days_evaluated']:,} account-days), seed={sim['seed']}"
    )
    print(
        f"AUM           : ${aum['initial_total_aum']:,.2f} -> ${aum['final_total_aum']:,.2f} "
        f"(Net PnL: ${aum['net_pnl']:,.2f}, {aum['aggregate_return_pct']:+.2f}%)"
    )
    print(
        f"Lifecycle     : Coupons Paid=${life['total_coupons_paid']:,.2f} | "
        f"Maturities Redeemed=${life['total_maturities_redeemed']:,.2f}"
    )
    print(
        f"Invariants    : EOD Breaches={inv['eod_compliance_breaches']} | "
        f"Unsuitable Trades={inv['unsuitable_trades_executed']} | "
        f"Suitability Blocks={inv['suitability_blocks_enforced']}"
    )
    print(
        f"Gatekeeper    : {inv['orders_evaluated']:,} evaluated | "
        f"Approved={inv['orders_approved']:,} | Clipped={inv['orders_clipped']:,} | "
        f"Rejected={inv['orders_rejected']:,}"
    )
    print(
        f"Performance   : Wall={sim['wall_time_seconds']:.3f}s "
        f"({sim['throughput_account_days_per_sec']:,.0f} acct-days/s) | "
        f"Latency p50={lat['p50_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms p99={lat['p99_ms']:.2f}ms"
    )
    print("-" * 78)
    print(
        f"{'Risk Tier':<24} {'N':>3} {'CAGR':>8} {'Vol':>7} {'Sharpe':>7} {'MaxDD':>8} {'Turn':>7}"
    )
    for tier, st in summary["tier_summary"].items():
        print(
            f"{tier:<24} {st['count']:>3} {st['avg_cagr_pct']:>7.2f}% "
            f"{st['avg_vol_pct']:>6.2f}% {st['avg_sharpe']:>7.2f} "
            f"{st['worst_max_dd_pct']:>7.2f}% {st['avg_turnover_x']:>6.2f}x"
        )
    print("-" * 78)
    print(
        f"Artifacts written: {paths['summary']}, {paths['audit']}, "
        f"{paths['certificates']}, {paths['html']}"
    )
    print("=" * 78)
