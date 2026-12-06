"""Self-contained Yubi-inspired interactive HTML/CSS/JS web dashboard builder."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np

from src.agents.orchestrator import SimulationResult
from src.models import RiskTier


def extract_tier_series(result: SimulationResult) -> Dict[str, Any]:
    """Compute normalized (Base=100) daily NAV curves per risk tier for interactive SVG."""
    colors = {
        RiskTier.CONSERVATIVE: "#0284C7",
        RiskTier.MODERATE: "#0D9488",
        RiskTier.BALANCED: "#6C8AE4",
        RiskTier.GROWTH: "#F25C43",
        RiskTier.INSTITUTIONAL_TREASURY: "#0E1629",
    }
    series: List[Dict[str, Any]] = []
    n_days = result.config.num_days
    step = max(1, n_days // 180)
    indices = list(range(0, n_days, step))
    if (n_days - 1) not in indices and n_days > 0:
        indices.append(n_days - 1)

    for tier in RiskTier:
        matching = [m for m in result.mandates if m.risk_tier == tier]
        if not matching:
            continue
        norm_curves = [
            np.array(result.nav_history[m.client_id], dtype=float) / m.initial_capital
            for m in matching
        ]
        mean_curve = np.mean(norm_curves, axis=0) * 100.0
        series.append(
            {
                "tier": tier.name,
                "color": colors[tier],
                "points": [[int(d), round(float(mean_curve[d]), 3)] for d in indices],
            }
        )

    return {
        "num_days": n_days,
        "shocks_enabled": result.config.enable_adversarial_shocks,
        "series": series,
    }


def render_yubi_web_app(
    result: SimulationResult,
    summary: Dict[str, Any],
    certificates: List[Dict[str, Any]],
    notable_events: List[Dict[str, Any]],
    rule_counts: Dict[str, int] | None = None,
) -> str:
    """Render a zero-dependency, offline-capable Yubi Wealth interactive web application."""
    chart_payload = extract_tier_series(result)
    embedded_state = json.dumps(
        {
            "summary": summary,
            "certificates": certificates,
            "events": notable_events[:200],
            "rule_counts": rule_counts or {},
            "chart": chart_payload,
        }
    ).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Yubi Wealth · Autonomous Portfolio Management System</title>
<style>
  :root {{
    --ink: #0E1629;
    --ink-muted: #4B5565;
    --coral: #F25C43;
    --coral-hover: #DC4931;
    --gold: #F5B700;
    --blue: #6C8AE4;
    --bg: #FAFAFC;
    --card: #FFFFFF;
    --border: #E5E7EB;
    --ok-bg: #ECFDF3;
    --ok-ink: #047857;
    --warn-bg: #FFF7ED;
    --warn-ink: #C2410C;
    --bad-bg: #FEF2F2;
    --bad-ink: #B91C1C;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
  }}
  /* Sticky Yubi Navbar */
  .nav {{
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 0 32px;
    height: 68px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    text-decoration: none;
    color: var(--ink);
  }}
  .brand-word {{ font-size: 22px; font-weight: 800; letter-spacing: -0.03em; }}
  .brand-tag {{
    font-size: 12px;
    font-weight: 600;
    color: var(--coral);
    background: #FFF1EE;
    border: 1px solid #FAD5CE;
    padding: 3px 10px;
    border-radius: 999px;
  }}
  .nav-tabs {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .tab-btn {{
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-size: 14px;
    font-weight: 600;
    padding: 9px 14px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ color: var(--ink); background: #F3F4F6; }}
  .tab-btn.active {{
    color: #FFFFFF;
    background: var(--ink);
  }}
  .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    font-weight: 700;
    padding: 7px 14px;
    border-radius: 999px;
    background: var(--ok-bg);
    color: var(--ok-ink);
    border: 1px solid #A7F3D0;
  }}
  .status-pill.bad {{
    background: var(--bad-bg);
    color: var(--bad-ink);
    border-color: #FECACA;
  }}
  /* Signature Yubi Blush-to-Periwinkle Curved Hero */
  .hero {{
    position: relative;
    overflow: hidden;
    padding: 40px 32px 34px;
    background: linear-gradient(120deg, #FFF6F3 0%, #FDE9E4 48%, #EAEEFA 100%);
    border-bottom: 1px solid var(--border);
  }}
  .hero-orb {{
    position: absolute;
    left: -70px;
    bottom: -70px;
    width: 240px;
    height: 240px;
    border-radius: 50%;
    background: rgba(242, 92, 67, 0.22);
    pointer-events: none;
  }}
  .hero-inner {{
    position: relative;
    max-width: 1240px;
    margin: 0 auto;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 20px;
  }}
  .hero h1 {{
    margin: 0 0 10px;
    font-size: 36px;
    line-height: 1.12;
    letter-spacing: -0.03em;
    font-weight: 800;
  }}
  .hero h1 span.trust {{ color: var(--coral); }}
  .hero p {{
    margin: 0;
    font-size: 15px;
    color: var(--ink-muted);
    max-width: 680px;
  }}
  .hero-cta {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--coral);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 12px 20px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    box-shadow: 0 6px 18px rgba(242, 92, 67, 0.28);
  }}
  .hero-cta:hover {{ background: var(--coral-hover); }}
  /* Main Content */
  .container {{
    max-width: 1240px;
    margin: 26px auto 56px;
    padding: 0 32px;
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(14, 22, 41, 0.03);
  }}
  .kpi-label {{
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
  }}
  .kpi-val {{
    margin-top: 8px;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    margin-top: 4px;
    font-size: 12px;
    color: var(--ink-muted);
  }}
  .ok {{ color: var(--ok-ink); }}
  .section-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin: 24px 0 12px;
  }}
  .section-head h2 {{
    margin: 0;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.015em;
  }}
  .chip-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .tier-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: #FFFFFF;
    cursor: pointer;
    opacity: 1;
  }}
  .tier-chip.off {{ opacity: 0.4; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .chart-wrap {{
    position: relative;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }}
  .tooltip {{
    position: absolute;
    pointer-events: none;
    display: none;
    background: rgba(14, 22, 41, 0.95);
    color: #FFFFFF;
    padding: 8px 11px;
    border-radius: 8px;
    font-size: 12px;
    line-height: 1.5;
    box-shadow: 0 8px 20px rgba(0,0,0,0.2);
  }}
  .controls {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    align-items: center;
  }}
  input, select {{
    padding: 9px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 13.5px;
    background: #FFFFFF;
    color: var(--ink);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}
  th, td {{
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    font-size: 13px;
  }}
  th {{
    background: #F8FAFC;
    font-weight: 700;
    color: var(--ink-muted);
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #F9FAFB; }}
  .badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
  }}
  .badge.ok {{ background: var(--ok-bg); color: var(--ok-ink); }}
  .badge.clip {{ background: var(--warn-bg); color: var(--warn-ink); }}
  .badge.rej {{ background: var(--bad-bg); color: var(--bad-ink); }}
  .lab-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-top: 14px;
  }}
  .field {{ display: flex; flex-direction: column; gap: 6px; font-size: 13px; font-weight: 600; }}
  .check-field {{ display: flex; align-items: center; gap: 8px; font-size: 13.5px; font-weight: 600; padding-top: 22px; }}
  .live-banner {{
    padding: 12px 16px;
    border-radius: 10px;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
    font-size: 13.5px;
    margin-bottom: 16px;
  }}
  .shock-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 14px;
  }}
  .shock-card {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-left: 3px solid var(--coral);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 12.5px;
    line-height: 1.45;
  }}
  .shock-card strong {{ display: block; font-size: 13px; margin-bottom: 3px; }}
  .rule-strip {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px; }}
  .rule-pill {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    color: var(--ink);
  }}
  .rule-pill span {{ color: var(--coral); font-weight: 800; margin-left: 4px; }}
  @media (max-width: 720px) {{
    .nav {{ padding: 12px 16px; height: auto; flex-wrap: wrap; }}
    .hero, .container {{ padding-left: 16px; padding-right: 16px; }}
    .hero h1 {{ font-size: 28px; }}
  }}
</style>
</head>
<body>
  <header class="nav">
    <a class="brand" href="#overview" onclick="switchTab('overview')">
      <svg width="32" height="32" viewBox="0 0 64 64" aria-hidden="true">
        <path d="M16 14 L32 34 L48 14" stroke="#0E1629" stroke-width="8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        <path d="M32 34 L32 52" stroke="#0E1629" stroke-width="8" stroke-linecap="round" fill="none"/>
        <circle cx="15" cy="13" r="6" fill="#F5B700"/>
        <circle cx="49" cy="13" r="6" fill="#6C8AE4"/>
        <circle cx="32" cy="53" r="6" fill="#F25C43"/>
      </svg>
      <span class="brand-word">Yubi</span>
      <span class="brand-tag">Wealth &middot; Autonomous PMS</span>
    </a>
    <nav class="nav-tabs">
      <button class="tab-btn active" data-tab="overview" onclick="switchTab('overview')">Overview</button>
      <button class="tab-btn" data-tab="clients" onclick="switchTab('clients')">50-Client IPS Explorer</button>
      <button class="tab-btn" data-tab="audit" onclick="switchTab('audit')">Compliance &amp; Watchlist Audit</button>
      <button class="tab-btn" data-tab="lab" onclick="switchTab('lab')">Live Stress Lab</button>
    </nav>
    <div id="global-status" class="status-pill">0 Breaches Verified</div>
  </header>

  <section class="hero">
    <div class="hero-orb"></div>
    <div class="hero-inner">
      <div>
        <h1>Built for Scale.<br/>Designed for <span class="trust">Trust</span>.</h1>
        <p id="hero-subtitle">Autonomous multi-agent asset management across 50 segregated client mandates with deterministic SEBI-lot, credit-watchlist, and duration invariants.</p>
      </div>
      <button class="hero-cta" onclick="switchTab('clients')">Inspect 50 Client IPS &rsaquo;</button>
    </div>
  </section>

  <main class="container">
    <!-- TAB 1: OVERVIEW -->
    <section id="panel-overview" class="panel active">
      <div id="kpi-grid" class="kpi-grid"></div>
      <div class="section-head">
        <h2>Normalized NAV Trajectory by Risk Tier (Base = 100)</h2>
        <div id="tier-toggles" class="chip-row"></div>
      </div>
      <div class="chart-wrap">
        <svg id="nav-chart" viewBox="0 0 920 310" width="100%"></svg>
        <div id="chart-tooltip" class="tooltip"></div>
      </div>
      <div class="section-head"><h2>Risk-Tier Quantitative Performance</h2></div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>Risk Tier</th><th>Accounts</th><th>Avg CAGR</th><th>Avg Vol</th><th>Avg Sharpe</th><th>Avg Sortino</th><th>Worst MaxDD</th><th>Avg Turnover</th></tr>
          </thead>
          <tbody id="tier-table-body"></tbody>
        </table>
      </div>
      <div class="section-head"><h2>Adversarial Stress &amp; Lifecycle Windows</h2></div>
      <div class="shock-grid">
        <div class="shock-card"><strong>Days 140–155 &middot; Rate Hike (+350bps)</strong>MacroRegimeAgent throttles risk budget and tilts duration shorter into benchmark G-Sec re-pricing.</div>
        <div class="shock-card"><strong>Days 208–220 &middot; Credit Watchlist &rarr; Downgrade</strong>RiskMonitorAgent exits <code>CORP_A_MFG</code> on <code>NEGATIVE_WATCH</code> prior to Day 220 High-Yield cliff.</div>
        <div class="shock-card"><strong>Day 252 / 126–504 &middot; Bond Lifecycle</strong>Ex-coupon semi-annual payouts credited directly to client cash; 364D T-Bills redeem at par.</div>
        <div class="shock-card"><strong>Days 310–312 &amp; 380–395 &middot; Halt &amp; Liquidity Crunch</strong>Zero trading allowed on halted <code>EQ_MIDCAP</code>; 3.5x spreads &amp; 40% ADV caps strictly respected.</div>
      </div>
    </section>

    <!-- TAB 2: 50-CLIENT IPS EXPLORER -->
    <section id="panel-clients" class="panel">
      <div class="section-head">
        <h2>Segregated Client IPS Certificates (<span id="cert-count">50</span> Accounts)</h2>
        <div class="controls">
          <input id="client-search" type="search" placeholder="Search client ID or name..." oninput="renderClients()" />
          <select id="client-tier-filter" onchange="renderClients()">
            <option value="ALL">All Risk Tiers</option>
            <option value="CONSERVATIVE">CONSERVATIVE</option>
            <option value="MODERATE">MODERATE</option>
            <option value="BALANCED">BALANCED</option>
            <option value="GROWTH">GROWTH</option>
            <option value="INSTITUTIONAL_TREASURY">INSTITUTIONAL_TREASURY</option>
          </select>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>Client</th><th>Risk Tier</th><th>Final NAV</th><th>Duration</th><th>High-Grade FI</th><th>Coupons Paid</th><th>Maturities</th><th>IPS Status</th></tr>
          </thead>
          <tbody id="client-table-body"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 3: COMPLIANCE AUDIT -->
    <section id="panel-audit" class="panel">
      <div class="section-head">
        <h2>Compliance Gatekeeper &amp; Watchlist Audit Trail</h2>
        <div class="controls">
          <select id="audit-status-filter" onchange="renderAudit()">
            <option value="ALL">All Notable Decisions</option>
            <option value="CLIPPED">CLIPPED</option>
            <option value="REJECTED">REJECTED</option>
            <option value="APPROVED">APPROVED (Corrective)</option>
          </select>
          <input id="audit-rule-search" type="search" placeholder="Filter ticker, client, or rule..." oninput="renderAudit()" />
        </div>
      </div>
      <div id="audit-rule-strip" class="rule-strip"></div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>Day</th><th>Client</th><th>Ticker</th><th>Side</th><th>Status</th><th>Requested</th><th>Approved</th><th>Rule(s)</th></tr>
          </thead>
          <tbody id="audit-table-body"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 4: LIVE STRESS LAB -->
    <section id="panel-lab" class="panel">
      <div class="card">
        <div id="lab-mode-banner" class="live-banner">Checking live server connection...</div>
        <h2 style="margin:0 0 6px;">Interactive Stress &amp; Out-of-Sample Simulator</h2>
        <p style="margin:0;color:var(--ink-muted);font-size:13.5px;">Modify simulation parameters and execute the multi-agent compliance engine live.</p>
        <div class="lab-grid">
          <label class="field">Client Accounts (1-500)
            <input id="lab-clients" type="number" min="1" max="500" value="50" />
          </label>
          <label class="field">Horizon Trading Days (5-1008)
            <input id="lab-days" type="number" min="5" max="1008" value="504" />
          </label>
          <label class="field">Market Seed
            <input id="lab-seed" type="number" value="42" />
          </label>
          <label class="check-field">
            <input id="lab-shocks" type="checkbox" checked /> Enable Adversarial Shocks
          </label>
          <label class="check-field">
            <input id="lab-watchlist" type="checkbox" checked /> Enable Credit Watchlist Guard
          </label>
        </div>
        <div style="margin-top:18px;display:flex;align-items:center;gap:14px;">
          <button id="lab-run-btn" class="hero-cta" onclick="runLiveSim()">Run Live Simulation &rsaquo;</button>
          <span id="lab-msg" style="font-size:13px;color:var(--ink-muted);"></span>
        </div>
      </div>
    </section>
  </main>

  <script id="embedded-data" type="application/json">{embedded_state}</script>
  <script>
    let STATE = JSON.parse(document.getElementById("embedded-data").textContent);
    const hiddenTiers = new Set();
    let liveServerAvailable = false;

    function esc(v) {{
      return String(v ?? "").replace(/[&<>"']/g, ch => (
        {{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}}[ch]
      ));
    }}

    function fmtMoney(n) {{
      if (Math.abs(n) >= 1e6) return "$" + (n / 1e6).toFixed(2) + "M";
      return "$" + Number(n).toLocaleString(undefined, {{ maximumFractionDigits: 0 }});
    }}

    function switchTab(name) {{
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + name));
    }}

    function renderAll() {{
      const s = STATE.summary;
      const inv = s.invariants;
      const sim = s.simulation;
      const aum = s.aum;
      const life = s.lifecycle;
      const lat = s.latency_per_day_50_accounts;

      document.getElementById("hero-subtitle").textContent =
        `${{sim.num_clients}} Segregated Accounts · ${{sim.num_days}} Trading Days (${{sim.account_days_evaluated.toLocaleString()}} Account-Days) · Seed ${{sim.seed}}`;

      const pill = document.getElementById("global-status");
      pill.textContent = inv.eod_compliance_breaches === 0
        ? "0 Breaches Verified"
        : `${{inv.eod_compliance_breaches}} Breaches Detected`;
      pill.classList.toggle("bad", inv.eod_compliance_breaches > 0);

      document.getElementById("kpi-grid").innerHTML = [
        {{ label: "EOD Compliance Breaches", val: inv.eod_compliance_breaches, sub: `Unsuitable Trades: ${{inv.unsuitable_trades_executed}}`, ok: inv.eod_compliance_breaches === 0 }},
        {{ label: "Aggregate AUM Growth", val: `${{fmtMoney(aum.initial_total_aum)}} &rarr; ${{fmtMoney(aum.final_total_aum)}}`, sub: `Net PnL: +${{fmtMoney(aum.net_pnl)}} (${{aum.aggregate_return_pct.toFixed(2)}}%)` }},
        {{ label: "Lifecycle Cashflows", val: `${{fmtMoney(life.total_coupons_paid)}} / ${{fmtMoney(life.total_maturities_redeemed)}}`, sub: "Coupons Paid / T-Bill Maturities" }},
        {{ label: "Orders Gated", val: inv.orders_evaluated.toLocaleString(), sub: `Approved ${{inv.orders_approved.toLocaleString()}} · Clipped ${{inv.orders_clipped.toLocaleString()}} · Rejected ${{inv.orders_rejected}}` }},
        {{ label: "Daily Decision p95", val: `${{lat.p95_ms.toFixed(2)}} ms`, sub: `p50 ${{lat.p50_ms.toFixed(2)}}ms · p99 ${{lat.p99_ms.toFixed(2)}}ms` }},
        {{ label: "Total Simulation Runtime", val: `${{sim.wall_time_seconds.toFixed(2)}} s`, sub: `${{Math.round(sim.throughput_account_days_per_sec).toLocaleString()}} acct-days/sec` }},
      ].map(k => `
        <div class="card">
          <div class="kpi-label">${{k.label}}</div>
          <div class="kpi-val ${{k.ok ? 'ok' : ''}}">${{k.val}}</div>
          <div class="kpi-sub">${{k.sub}}</div>
        </div>
      `).join("");

      document.getElementById("tier-table-body").innerHTML = Object.entries(s.tier_summary).map(([tier, st]) => `
        <tr>
          <td><strong>${{tier}}</strong></td>
          <td>${{st.count}}</td>
          <td>${{st.avg_cagr_pct.toFixed(2)}}%</td>
          <td>${{st.avg_vol_pct.toFixed(2)}}%</td>
          <td>${{st.avg_sharpe.toFixed(2)}}</td>
          <td>${{st.avg_sortino.toFixed(2)}}</td>
          <td>${{st.worst_max_dd_pct.toFixed(2)}}%</td>
          <td>${{st.avg_turnover_x.toFixed(2)}}x</td>
        </tr>
      `).join("");

      renderTierChips();
      renderChart();
      renderClients();
      renderAudit();
    }}

    function renderTierChips() {{
      document.getElementById("tier-toggles").innerHTML = STATE.chart.series.map(sr => `
        <button class="tier-chip ${{hiddenTiers.has(sr.tier) ? 'off' : ''}}" onclick="toggleTier('${{sr.tier}}')">
          <span class="dot" style="background:${{sr.color}}"></span>${{sr.tier}}
        </button>
      `).join("");
    }}

    function toggleTier(tier) {{
      if (hiddenTiers.has(tier)) hiddenTiers.delete(tier);
      else hiddenTiers.add(tier);
      renderTierChips();
      renderChart();
    }}

    function renderChart() {{
      const svg = document.getElementById("nav-chart");
      const chart = STATE.chart;
      const visible = chart.series.filter(s => !hiddenTiers.has(s.tier));
      const W = 920, H = 310, pL = 54, pR = 22, pT = 22, pB = 34;
      const plotW = W - pL - pR, plotH = H - pT - pB;

      let vals = visible.flatMap(s => s.points.map(p => p[1]));
      if (vals.length === 0) vals = [98, 112];
      const yMin = Math.floor(Math.min(...vals) - 1);
      const yMax = Math.ceil(Math.max(...vals) + 1);
      const nDays = Math.max(2, chart.num_days);
      const toX = d => pL + (d / (nDays - 1)) * plotW;
      const toY = v => pT + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

      let out = "";
      if (chart.shocks_enabled && nDays > 400) {{
        [[140,155,"Rate Hike"],[208,220,"Watch -> Downgrade"],[310,312,"Halt"],[380,395,"Liq Crunch"]].forEach(([a,b,lbl]) => {{
          const x1 = toX(a), x2 = toX(b);
          out += `<rect x="${{x1}}" y="${{pT}}" width="${{Math.max(4, x2 - x1)}}" height="${{plotH}}" fill="#FEE2E2" opacity="0.65" />`;
          out += `<text x="${{x1 + 2}}" y="${{pT + 12}}" font-size="10" font-weight="600" fill="#991B1B">${{lbl}}</text>`;
        }});
      }}
      [0, 0.25, 0.5, 0.75, 1].forEach(f => {{
        const v = yMin + f * (yMax - yMin);
        const y = toY(v);
        out += `<line x1="${{pL}}" y1="${{y}}" x2="${{W - pR}}" y2="${{y}}" stroke="#E5E7EB" stroke-dasharray="3,3" />`;
        out += `<text x="${{pL - 8}}" y="${{y + 4}}" text-anchor="end" font-size="11" fill="#6B7280">${{v.toFixed(1)}}</text>`;
      }});
      [0, 0.25, 0.5, 0.75, 1].forEach(f => {{
        const dTick = Math.round(f * (nDays - 1));
        const x = toX(dTick);
        out += `<line x1="${{x}}" y1="${{pT + plotH}}" x2="${{x}}" y2="${{pT + plotH + 4}}" stroke="#9CA3AF" />`;
        out += `<text x="${{x}}" y="${{H - 8}}" text-anchor="middle" font-size="11" fill="#6B7280">Day ${{dTick}}</text>`;
      }});
      out += `<line x1="${{pL}}" y1="${{pT + plotH}}" x2="${{W - pR}}" y2="${{pT + plotH}}" stroke="#D1D5DB" />`;
      visible.forEach(sr => {{
        const d = "M " + sr.points.map(([day, val]) => `${{toX(day).toFixed(1)}},${{toY(val).toFixed(1)}}`).join(" L ");
        out += `<path d="${{d}}" fill="none" stroke="${{sr.color}}" stroke-width="2.4" />`;
      }});
      out += `<line id="hover-line" x1="0" y1="${{pT}}" x2="0" y2="${{pT + plotH}}" stroke="#9CA3AF" stroke-dasharray="3,3" visibility="hidden" />`;
      svg.innerHTML = out;

      svg.onmousemove = e => {{
        if (!visible.length) return;
        const rect = svg.getBoundingClientRect();
        const xSvg = ((e.clientX - rect.left) / rect.width) * W;
        const day = Math.max(0, Math.min(nDays - 1, Math.round(((xSvg - pL) / plotW) * (nDays - 1))));
        const line = document.getElementById("hover-line");
        if (line) {{ line.setAttribute("x1", toX(day)); line.setAttribute("x2", toX(day)); line.setAttribute("visibility", "visible"); }}
        const rows = visible.map(sr => {{
          let best = sr.points[0];
          for (const p of sr.points) if (Math.abs(p[0] - day) < Math.abs(best[0] - day)) best = p;
          return `<div><span style="color:${{sr.color}}">&#9679;</span> ${{sr.tier}}: <strong>${{best[1].toFixed(2)}}</strong></div>`;
        }}).join("");
        const tip = document.getElementById("chart-tooltip");
        tip.style.display = "block";
        tip.style.left = Math.min(rect.width - 210, Math.max(12, e.clientX - rect.left + 14)) + "px";
        tip.style.top = "18px";
        tip.innerHTML = `<div style="font-weight:700;margin-bottom:3px;">Trading Day ${{day}}</div>` + rows;
      }};
      svg.onmouseleave = () => {{
        document.getElementById("chart-tooltip").style.display = "none";
        const line = document.getElementById("hover-line");
        if (line) line.setAttribute("visibility", "hidden");
      }};
    }}

    function renderClients() {{
      const q = document.getElementById("client-search").value.toLowerCase();
      const tier = document.getElementById("client-tier-filter").value;
      const rows = STATE.certificates.filter(c =>
        (tier === "ALL" || c.risk_tier === tier) &&
        (c.client_id.toLowerCase().includes(q) || c.client_name.toLowerCase().includes(q))
      );
      document.getElementById("cert-count").textContent = rows.length;
      document.getElementById("client-table-body").innerHTML = rows.map(c => `
        <tr>
          <td><strong>${{esc(c.client_id)}}</strong><div style="font-size:11.5px;color:var(--ink-muted)">${{esc(c.client_name)}}</div></td>
          <td>${{esc(c.risk_tier)}}</td>
          <td><strong>${{fmtMoney(c.final_nav)}}</strong></td>
          <td>${{c.portfolio_duration_years.toFixed(2)}}y</td>
          <td>${{c.high_grade_fi_pct.toFixed(1)}}%</td>
          <td>${{fmtMoney(c.total_coupons_received)}}</td>
          <td>${{fmtMoney(c.total_maturities_received)}}</td>
          <td><span class="badge ok">${{esc(c.compliance_status)}}</span></td>
        </tr>
      `).join("");
    }}

    function renderAudit() {{
      const rc = STATE.rule_counts || {{}};
      document.getElementById("audit-rule-strip").innerHTML = Object.entries(rc)
        .map(([k, v]) => `<div class="rule-pill">${{esc(k)}}<span>${{Number(v).toLocaleString()}}</span></div>`)
        .join("");

      const st = document.getElementById("audit-status-filter").value;
      const q = document.getElementById("audit-rule-search").value.toLowerCase();
      const rows = STATE.events.filter(ev =>
        (st === "ALL" || ev.status === st) &&
        (ev.ticker.toLowerCase().includes(q) || ev.client_id.toLowerCase().includes(q) || ev.violated_rules.join(",").toLowerCase().includes(q))
      ).slice(0, 80);
      document.getElementById("audit-table-body").innerHTML = rows.map(ev => {{
        const cls = ev.status === "APPROVED" ? "ok" : (ev.status === "CLIPPED" ? "clip" : "rej");
        return `
          <tr>
            <td>${{ev.day}}</td>
            <td>${{esc(ev.client_id)}}</td>
            <td><strong>${{esc(ev.ticker)}}</strong></td>
            <td>${{esc(ev.side)}}</td>
            <td><span class="badge ${{cls}}">${{esc(ev.status)}}</span></td>
            <td>${{ev.requested_qty.toFixed(2)}}</td>
            <td>${{ev.approved_qty.toFixed(2)}}</td>
            <td>${{esc(ev.violated_rules.join(", ") || "-")}}</td>
          </tr>
        `;
      }}).join("");
    }}

    async function probeLiveServer() {{
      const banner = document.getElementById("lab-mode-banner");
      const btn = document.getElementById("lab-run-btn");
      try {{
        const res = await fetch("/api/health");
        if (res.ok) {{
          liveServerAvailable = true;
          banner.innerHTML = "<strong>Live Server Connected:</strong> Custom parameter runs execute directly against the Python multi-agent compliance engine.";
          return;
        }}
      }} catch (_) {{}}
      liveServerAvailable = false;
      btn.disabled = true;
      btn.style.opacity = "0.5";
      banner.innerHTML = "<strong>Offline Report Mode:</strong> Static dashboard mode. Launch <code>python -m src.main --serve --port 8000</code> to enable live interactive stress simulations.";
    }}

    async function runLiveSim() {{
      if (!liveServerAvailable) return;
      const msg = document.getElementById("lab-msg");
      const btn = document.getElementById("lab-run-btn");
      btn.disabled = true;
      msg.textContent = "Running multi-agent compliance simulation...";
      try {{
        const payload = {{
          clients: Number(document.getElementById("lab-clients").value),
          days: Number(document.getElementById("lab-days").value),
          seed: Number(document.getElementById("lab-seed").value),
          enable_adversarial_shocks: document.getElementById("lab-shocks").checked,
          enable_watchlist_protection: document.getElementById("lab-watchlist").checked,
        }};
        const res = await fetch("/api/simulate", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(payload),
        }});
        if (!res.ok) throw new Error(await res.text());
        STATE = await res.json();
        renderAll();
        msg.textContent = `Completed in ${{STATE.summary.simulation.wall_time_seconds.toFixed(2)}}s with ${{STATE.summary.invariants.eod_compliance_breaches}} breaches.`;
        switchTab("overview");
      }} catch (err) {{
        msg.textContent = "Error: " + err.message;
      }} finally {{
        btn.disabled = false;
      }}
    }}

    renderAll();
    probeLiveServer();
  </script>
</body>
</html>"""
