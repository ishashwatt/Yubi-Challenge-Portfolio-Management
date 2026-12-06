"""Parametrized verification across all 10 out-of-distribution unseen market datasets."""

from __future__ import annotations

import pytest

from src.agents.orchestrator import PortfolioOrchestrator
from src.reporting.metrics import build_summary_report
from tests.unseen_datasets import build_10_unseen_datasets


_BUNDLES = build_10_unseen_datasets(num_clients=20, num_days=252)


@pytest.mark.parametrize("bundle", _BUNDLES, ids=[b.code for b in _BUNDLES])
def test_unseen_out_of_distribution_dataset_zero_breaches(bundle) -> None:
    """Every unseen stress regime, halt overlap, and fee squeeze must maintain zero breaches."""
    result = PortfolioOrchestrator(
        bundle.config,
        mandates=bundle.mandates,
        prebuilt_ticks=bundle.ticks,
    ).run()

    assert result.eod_compliance_breaches == [], (
        f"{bundle.code} breaches: {result.eod_compliance_breaches[:5]}"
    )
    summary = build_summary_report(result)
    assert summary["invariants"]["unsuitable_trades_executed"] == 0
    assert result.total_orders_evaluated > 0
    for acct in result.ledger.accounts.values():
        assert acct.cash >= 0.0
        for qty in acct.holdings.values():
            assert qty >= 0.0
