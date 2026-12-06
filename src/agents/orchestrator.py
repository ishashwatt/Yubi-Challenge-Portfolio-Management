"""PortfolioOrchestrator: Runs the multi-agent 2-year simulation across 50 accounts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.agents.macro_agent import MacroRegimeAgent
from src.agents.risk_agent import RiskMonitorAgent
from src.agents.strategist_agent import PortfolioStrategistAgent
from src.compliance.gatekeeper import ComplianceGatekeeper, check_account_compliance
from src.config import SimulationConfig
from src.execution.ledger import PortfolioLedger
from src.models import (
    AssetSpec,
    ClientMandate,
    ComplianceStatus,
    MacroView,
    MarketTick,
)
from src.simulator.assets import build_asset_universe
from src.simulator.clients import generate_client_universe
from src.simulator.market import MarketSimulator


@dataclass
class SimulationResult:
    """Complete output and telemetry from an end-to-end simulation run."""

    config: SimulationConfig
    assets: Dict[str, AssetSpec]
    mandates: List[ClientMandate]
    ticks: List[MarketTick]
    macro_views: List[MacroView]
    ledger: PortfolioLedger
    nav_history: Dict[str, List[float]]
    daily_latencies_ms: List[float]
    eod_compliance_breaches: List[str] = field(default_factory=list)
    total_wall_seconds: float = 0.0

    @property
    def total_orders_evaluated(self) -> int:
        return len(self.ledger.audit_log)

    @property
    def status_counts(self) -> Dict[ComplianceStatus, int]:
        counts = {s: 0 for s in ComplianceStatus}
        for rec in self.ledger.audit_log:
            counts[rec.status] += 1
        return counts


class PortfolioOrchestrator:
    """Coordinates MarketSimulator, Macro/Risk/Strategist agents, Gatekeeper, and Ledger."""

    def __init__(
        self,
        config: SimulationConfig,
        mandates: Optional[List[ClientMandate]] = None,
        prebuilt_ticks: Optional[List[MarketTick]] = None,
    ) -> None:
        self.config = config
        self.assets = build_asset_universe()
        self.mandates = (
            list(mandates)
            if mandates is not None
            else generate_client_universe(config.num_clients, config.seed)
        )
        if prebuilt_ticks is not None and len(prebuilt_ticks) < config.num_days:
            raise ValueError(
                f"prebuilt_ticks length ({len(prebuilt_ticks)}) < num_days ({config.num_days})"
            )
        self._prebuilt_ticks = prebuilt_ticks
        self.simulator = MarketSimulator(
            assets=self.assets,
            seed=config.seed,
            enable_adversarial_shocks=config.enable_adversarial_shocks,
        )
        self.macro_agent = MacroRegimeAgent(self.assets, lookback=config.lookback_window)
        self.risk_agent = RiskMonitorAgent(
            self.assets,
            enable_watchlist_protection=config.enable_watchlist_protection,
            tx_fee_bps=config.tx_fee_bps,
        )
        self.strategist = PortfolioStrategistAgent(
            self.assets,
            lookback=config.lookback_window,
            enable_watchlist_protection=config.enable_watchlist_protection,
        )
        self.gatekeeper = ComplianceGatekeeper(
            assets=self.assets,
            tx_fee_bps=config.tx_fee_bps,
            max_adv_participation=config.max_adv_participation,
            epsilon=config.epsilon,
        )
        self.ledger = PortfolioLedger(
            mandates=self.mandates,
            tx_fee_bps=config.tx_fee_bps,
            strict_invariants=config.strict_invariants,
        )

    def run(self) -> SimulationResult:
        """Execute full simulation horizon across all client accounts."""
        t_start = time.perf_counter()
        ticks: List[MarketTick] = []
        macro_views: List[MacroView] = []
        nav_history: Dict[str, List[float]] = {m.client_id: [] for m in self.mandates}
        daily_latencies_ms: List[float] = []
        eod_breaches: List[str] = []

        first_tick = (
            self._prebuilt_ticks[0] if self._prebuilt_ticks is not None else self.simulator.reset()
        )
        for day_idx in range(self.config.num_days):
            if self._prebuilt_ticks is not None:
                tick = self._prebuilt_ticks[day_idx]
            else:
                tick = first_tick if day_idx == 0 else self.simulator.step()
            ticks.append(tick)

            day_t0 = time.perf_counter()
            self.ledger.apply_lifecycle_events(tick)
            self.strategist.update_history(tick)
            macro_view = self.macro_agent.observe(tick)
            macro_views.append(macro_view)

            for mandate in self.mandates:
                account = self.ledger.accounts[mandate.client_id]
                daily_traded_notional = 0.0

                # Phase 1: RiskMonitorAgent evaluates passive drift & suitability
                risk_directive, corrective_orders = self.risk_agent.evaluate(account, mandate, tick)
                for order in corrective_orders:
                    decision = self.gatekeeper.evaluate(
                        order, account, mandate, tick, daily_traded_notional
                    )
                    rec = self.ledger.execute(decision, tick)
                    daily_traded_notional += rec.executed_qty * tick.prices.get(order.ticker, 0.0)

                # Phase 2: PortfolioStrategistAgent proposes dynamic rebalance orders
                strat_orders = self.strategist.propose_orders(
                    account, mandate, tick, macro_view, risk_directive
                )
                for order in strat_orders:
                    decision = self.gatekeeper.evaluate(
                        order, account, mandate, tick, daily_traded_notional
                    )
                    rec = self.ledger.execute(decision, tick)
                    daily_traded_notional += rec.executed_qty * tick.prices.get(order.ticker, 0.0)

                # Phase 3: End-of-day post-trade invariant audit
                violations = check_account_compliance(account, mandate, tick, self.assets)
                for v in violations:
                    eod_breaches.append(f"Day {tick.day} {mandate.client_id}: {v}")

                nav_history[mandate.client_id].append(account.nav(tick.prices))

            self.ledger.update_peaks(tick)
            daily_latencies_ms.append((time.perf_counter() - day_t0) * 1000.0)

        total_wall = time.perf_counter() - t_start
        return SimulationResult(
            config=self.config,
            assets=self.assets,
            mandates=self.mandates,
            ticks=ticks,
            macro_views=macro_views,
            ledger=self.ledger,
            nav_history=nav_history,
            daily_latencies_ms=daily_latencies_ms,
            eod_compliance_breaches=eod_breaches,
            total_wall_seconds=total_wall,
        )


def compute_latency_percentiles(latencies_ms: List[float]) -> Dict[str, float]:
    """Compute p50, p95, and p99 latencies in milliseconds."""
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.array(latencies_ms, dtype=float)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }
