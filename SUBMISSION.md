# Yubi Engineering Campus Challenge — Submission Report

> **Submission Header:** Problem 5 – Autonomous Portfolio Management System  
> **Candidate Name:** Shashwat Pratap Singh  
> **Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BAI11174  
> **GitHub Repository Link:** https://github.com/ishashwatt/Yubi-Challenge-Portfolio-Management  
> **Target Commit Hash:** 9eb49a7d04b8fd704a531c2088467eff08d3082c

---

### 1. Problem Definition
Institutional wealth platforms must continuously rebalance diverse client portfolios across volatile rate, credit, and liquidity regimes without violating Investment Policy Statements (IPS). The objective is an autonomous multi-agent system managing **50 distinct client accounts** over **504 trading days** (25,200 account-days) with **zero compliance breaches** and **zero unsuitable trades** under adversarial shocks.

### 2. Solution Approach & Usecase
The engine manages 50 mandates across five archetypes (Conservative, Moderate, Balanced, Growth, Corporate Treasury; \$150k–\$25M AUM) by separating **probabilistic proposals** from **deterministic enforcement**:
1. **Regime Sensing (`MacroRegimeAgent`):** Infers stress from equity volatility, credit spreads, bid-ask width, and policy-rate slope.
2. **Pre-Trade Defense (`RiskMonitorAgent`):** Checks passive drift, drawdowns, downgrades, and `NEGATIVE_WATCH` flags, scheduling corrective `SELL` orders first.
3. **Optimization (`PortfolioStrategistAgent`):** Solves utility weights and emits `SELL`-first, `BUY`-second rebalance orders.
4. **Firewall (`ComplianceGatekeeper`):** Deterministically approves, clips, or rejects every order before atomic `PortfolioLedger` settlement.

**Trade-Off:** Separating proposal agents from an algebraic gatekeeper trades single-step global optimality for **provable safety invariants** even against corrupted agent outputs.

### 3. User Interface Design
Default CLI/Docker runs execute headlessly (exit `0`) and export `summary.json`, `compliance_events.json`, `client_certificates.json`, and an interactive Yubi-styled web app (`output/report.html`) featuring **Overview** (KPIs, normalized SVG NAV curves with shock bands), **50-Client IPS Explorer**, **Compliance Audit Trail** (rule-count pills), and **Live Stress Lab** (`POST /api/simulate` via `--serve`).

### 4. System Architecture & Technical Approach
- **Market Engine (`MarketSimulator`):** Models 14 instruments (T-Bills, G-Secs, AAA–BBB corporate bonds, Equity ETFs) via a 4-state Markov chain, Vasicek short rates, modified duration/convexity pricing ($\Delta P/P \approx r_y dt - D\Delta y + \frac{1}{2}C(\Delta y)^2$), and correlated equity GBM. Semi-annual coupons credit cash; 364-day T-Bills redeem at par (Day 252). Shocks inject rate hikes (Days 140–155), `NEGATIVE_WATCH` alerts (Days 208–219) before `CORP_A_MFG`'s downgrade (Day 220), `EQ_MIDCAP` halts (Days 310–312), and liquidity crunches (Days 380–395).
- **Portfolio Construction:** `PortfolioStrategistAgent` caches per-day volatilities (`_vol_cache`), ranks eligible assets by return-to-$\sigma^{0.65}$ utility, and projects onto asset, issuer, sector, and duration limits via iterative water-filling.
- **Contracts:** Frozen `pydantic` v2 models (`MarketTick`, `ClientMandate`, `ProposedOrder`, `ComplianceDecision`), `numpy` vectors, and double-entry `PortfolioLedger`.

### 5. Invariants, Concurrency & Edge Conditions
`ComplianceGatekeeper` and End-of-Day audits guarantee:
- **Suitability & Watchlist:** Zero disallowed asset classes, excess risk levels, or sub-floor bonds; proactive `NEGATIVE_WATCH` exits before downgrade cliffs.
- **Discrete Lots & Solvency:** Enforces `min_lot_size=10` on corporate bonds with zero odd-lots; fee/spread-adjusted headroom ensures $\text{Cash}_{\text{post}} \ge \text{min\_cash\_buffer} \times \text{NAV}_{\text{post}}$ and non-negative holdings.
- **Caps & Halts:** Bounds asset, issuer, sector, ADV, turnover, halted tickers, and cash-adjusted duration; halted positions never starve liquid-asset remediation.
- **Verification (42 tests):** Parallel `pytest` (with 1-core fallback) + `hypothesis` verify `NaN`/zero-price blocking, halted-downgrade exits, 500bps crunches, 260-day cash conservation, empirical unsuitable-trade audits, HTTP validation, and 10 unseen stress datasets (`DS-01`–`DS-10`).

### 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.12 (`numpy==2.1.3`, `pydantic==2.10.3`), `tx_fee_bps=5.0`, `risk_free=6.0%`.

|Workload|Scope|Breaches|Outcomes|Speed & Latency|
|:---|:---|:---:|:---|:---|
|**Primary (Docker)**|50×504 (`seed=42`)|**0**|AUM \$236.54M→\$259.67M (+9.78%); MaxDD `3.22%`|Wall `4.09s`; `p95=11.05ms`|
|**Unseen Seeds**|`101`, `202`, `303` (Win11)|**0**|+11.41%, +12.17%, +11.13% return|`9.23s–9.47s`; `p95<=26.42ms`|
|**10x Scale**|500×100 (50k days)|**0**|Full account isolation|`15.68s` (`3,189 acct-days/s`)|
|**10 OOD Sets**|`DS-01`–`DS-10` (252k days)|**0**|+8.04% to +19.20% (`106,734` gated)|`3.94s–5.89s`; `p95<=22.46ms`|

Primary lifecycle: **\$16.61M** coupons, **\$28.57M** maturities; `8,309` gated (`6,259` approved, `1,355` clipped, `695` rejected).

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Per-order `pydantic` validation prioritizes contract auditability over raw C-loop throughput.
- **Bottleneck & Fix:** Beyond 5,000 accounts, sequential client evaluation and `AccountState.nav()` loops become CPU-bound; shard accounts across workers and compile `ComplianceGatekeeper` checks into vectorized NumPy/Rust kernels.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity AI coding assistant (Gemini 4 Hydrogen).
- **Bug Diagnosis & Fix:** Early 2-year runs flagged `CLI_047` on Day 220 (`BELOW_MIN_BOND_RATING`) despite a 100% corrective `SELL` on `CORP_A_MFG`. Diagnosis showed `_floor_qty` evaluated `math.floor(267.710138 * 1e6)` as `267710137`, leaving `9.99999997e-07` dust units. Preserving exact `held_qty` on full liquidations in `_evaluate_sell` eliminated all 284 breaches.
