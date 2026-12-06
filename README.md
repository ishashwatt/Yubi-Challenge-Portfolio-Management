# Yubi Engineering Campus Challenge — Autonomous Portfolio Management System (Problem 5)

An enterprise-grade multi-agent portfolio management platform that autonomously manages **50 distinct client accounts** over a **simulated 2-year (504 trading-day) horizon** with **zero compliance breaches** and **zero unsuitable trades**.

## Quickstart (One-Command Execution)

### Option A: Docker (Reproducible Clean Environment)
```bash
docker build -t yubi-portfolio-pms:1.0.0 .
docker run --rm -v "$(pwd)/output:/app/output" yubi-portfolio-pms:1.0.0
```
*(On Windows PowerShell, replace `$(pwd)` with `${PWD}`.)*

### Option B: Local (`uv` or standard `pip` fallback)
```bash
# With uv (recommended):
uv sync --extra dev --frozen
uv run --frozen pytest
uv run --frozen python -m src.main --clients 50 --days 504 --seed 42 --benchmark --output-dir output

# Without uv (standard pip fallback):
python -m pip install -e ".[dev]"   # or: pip install -r requirements-dev.txt
python -m pytest
python -m src.main --clients 50 --days 504 --seed 42 --benchmark --output-dir output
```
*(Pytest automatically scales across up to 4 workers when `pytest-xdist` and multiple CPU cores are present, and falls back cleanly to single-process execution on 1-core environments or minimal installs without `pytest-xdist`.)*

### Option C: Makefile (Linux / macOS)
```bash
make install
make test
make run
```

### Option D: Interactive Yubi-Style Web UI (Opt-In Live Mode)
The default run generates a self-contained offline web app at `output/report.html` and exits cleanly with code `0` for automated grading. To launch the live dashboard with interactive stress-simulation controls at `http://localhost:8000`:
```bash
uv run --frozen python -m src.main --serve --port 8000
# Or via Docker:
docker run --rm -p 8000:8000 yubi-portfolio-pms:1.0.0 uv run --frozen python -m src.main --serve --port 8000
```

All commands complete end-to-end in **under 60 seconds** (well within the 3-minute mandate) and export:
- `output/summary.json` — Aggregate AUM, coupon/maturity lifecycle totals, per-tier metrics, invariants, and latency percentiles.
- `output/compliance_events.json` — Audit trail of clipped, rejected, and corrective liquidation orders.
- `output/client_certificates.json` — Yubi-Wealth segregated client IPS compliance & cashflow certificates.
- `output/report.html` — Self-contained interactive tear-sheet with normalized NAV curves and shock bands.

---

## System Architecture

```text
  +----------------------+        +-------------------------+
  |   MarketSimulator    | -----> |    MacroRegimeAgent     |
  | (Regimes, Vasicek,   |        | (Vol/Spread/Rate Signal)|
  |  Shocks, Downgrades) |        +------------+------------+
  +----------+-----------+                     |
             | MarketTick                      v
             |                    +-------------------------+
             +------------------> |    RiskMonitorAgent     |
             |                    | (Passive Drift, Rating  |
             |                    |  Downgrades, DD Guard)  |
             |                    +------------+------------+
             |                                 | Corrective SELLs
             |                                 v
             |                    +-------------------------+
             |                    | PortfolioStrategistAgent|
             |                    | (Water-Fill Constrained |
             |                    |  Utility + Rebalancing) |
             |                    +------------+------------+
             |                                 | ProposedOrders
             v                                 v
  +---------------------------------------------------------+
  |         ComplianceGatekeeper (Deterministic)            |
  | Suitability | Short-Sale | Cash Buffer | Asset/Issuer/  |
  | Sector Caps | Duration Ceiling | ADV | Turnover Limits  |
  +----------------------------+----------------------------+
                               | ComplianceDecision
                               v
  +---------------------------------------------------------+
  |      PortfolioLedger (Atomic Double-Entry + Audit)      |
  +---------------------------------------------------------+
```

## Repository Layout

```text
yubi-challenge-portfolio/
├── README.md                  # Architecture, execution flow, and run commands
├── SUBMISSION.md              # Concise <=800-word technical report
├── Dockerfile                 # Pinned reproducible container
├── Makefile                   # One-command build/test/run targets
├── pyproject.toml             # Pinned dependency manifest
├── requirements.txt           # Pip runtime dependencies fallback
├── requirements-dev.txt       # Pip dev/test dependencies fallback
├── uv.lock                    # Exact locked dependency graph
├── src/
│   ├── config.py              # Immutable SimulationConfig
│   ├── models.py              # Pydantic v2 domain contracts
│   ├── simulator/             # Asset universe, 50 client mandates, stochastic market
│   ├── agents/                # Macro, Risk, Strategist agents + Orchestrator
│   ├── compliance/            # Deterministic ComplianceGatekeeper & EOD auditor
│   ├── execution/             # Atomic PortfolioLedger with idempotency
│   ├── reporting/             # Quantitative metrics, Yubi-style web UI & opt-in --serve server
│   └── main.py                # CLI entrypoint & out-of-sample benchmark runner
└── tests/
    ├── conftest.py                        # Adaptive multi-core xdist with 1-core & serial fallback
    ├── test_unit.py                     # Mandate validation, ledger parity, macro & strategist caps
    ├── test_adversarial.py              # Rogue orders, NaN/Inf, halts, 500bps crunch, halted-cash guard
    ├── test_accounting_conservation.py  # Cumulative cash/NAV conservation & empirical suitability audit
    ├── test_e2e_cli.py                  # Subprocess CLI, exit codes, live HTTP API & JSON/HTML schemas
    ├── test_yubi_wealth_features.py     # Lot sizes, NEGATIVE_WATCH A/B, coupons/maturities, IPS certs
    ├── unseen_datasets.py                 # 10 out-of-distribution market & client stress generators
    ├── test_unseen_datasets.py            # Parametrized zero-breach verification across DS-01..DS-10
    └── test_invariants.py               # 2-yr 50-acct & 500-acct invariants, Hypothesis fuzzing
```
