"""CLI entrypoint for running the 2-year multi-agent portfolio simulation and benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from pydantic import ValidationError

from src.agents.orchestrator import PortfolioOrchestrator
from src.config import SimulationConfig
from src.reporting.dashboard import export_reports, print_console_summary
from src.reporting.metrics import build_summary_report
from src.reporting.server import serve_forever


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Yubi Autonomous Portfolio Management System (Problem 5)"
    )
    parser.add_argument("--clients", type=int, default=50, help="Number of distinct client accounts")
    parser.add_argument("--days", type=int, default=504, help="Trading days (504 = 2 years)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for market/client gen")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Report output dir")
    parser.add_argument(
        "--no-shocks",
        action="store_true",
        help="Disable injected adversarial shocks (rate hike, downgrade, halt, crunch)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run additional out-of-sample multi-seed & 10x scale stress benchmark",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Opt-in: serve interactive Yubi-inspired web dashboard after simulation completes",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Web server bind host")
    parser.add_argument("--port", type=int, default=8000, help="Web server bind port")
    return parser.parse_args(argv)


def run_benchmark_suite(base_cfg: SimulationConfig) -> None:
    """Verify out-of-sample generalization across unseen seeds and 10x client scaling."""
    print("\nRunning Out-of-Sample Multi-Seed & Scale Benchmarks...")
    for s in (101, 202, 303):
        cfg = base_cfg.model_copy(update={"seed": s})
        res = PortfolioOrchestrator(cfg).run()
        summary = build_summary_report(res)
        inv = summary["invariants"]
        lat = summary["latency_per_day_50_accounts"]
        print(
            f"  [Seed {s}] Breaches={inv['eod_compliance_breaches']} | "
            f"Return={summary['aum']['aggregate_return_pct']:+.2f}% | "
            f"Wall={res.total_wall_seconds:.2f}s | p95={lat['p95_ms']:.2f}ms"
        )
        if inv["eod_compliance_breaches"] > 0:
            raise RuntimeError(f"Compliance breach detected on out-of-sample seed {s}!")

    scale_cfg = base_cfg.model_copy(update={"num_clients": 500, "num_days": 100})
    scale_res = PortfolioOrchestrator(scale_cfg).run()
    acct_days = 500 * 100
    print(
        f"  [10x Scale: 500 clients x 100 days = {acct_days:,} acct-days] "
        f"Breaches={len(scale_res.eod_compliance_breaches)} | "
        f"Wall={scale_res.total_wall_seconds:.2f}s "
        f"({acct_days / scale_res.total_wall_seconds:,.0f} acct-days/s)"
    )
    if scale_res.eod_compliance_breaches:
        raise RuntimeError("Compliance breach detected during 10x scale benchmark!")


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = SimulationConfig(
            num_clients=args.clients,
            num_days=args.days,
            seed=args.seed,
            enable_adversarial_shocks=not args.no_shocks,
        )
    except ValidationError as exc:
        print(f"ERROR: Invalid configuration: {exc}", file=sys.stderr)
        return 2

    orchestrator = PortfolioOrchestrator(config)
    result = orchestrator.run()
    summary = build_summary_report(result)
    paths = export_reports(result, summary, args.output_dir)
    print_console_summary(summary, paths)

    if result.eod_compliance_breaches:
        print(
            f"\nERROR: {len(result.eod_compliance_breaches)} compliance breach(es) detected!",
            file=sys.stderr,
        )
        for breach in result.eod_compliance_breaches[:10]:
            print(f"  - {breach}", file=sys.stderr)
        return 1

    if args.benchmark:
        run_benchmark_suite(config)

    if args.serve:
        serve_forever(output_dir=args.output_dir, host=args.host, port=args.port)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
