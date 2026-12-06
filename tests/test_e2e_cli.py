"""End-to-end CLI, subprocess, JSON schema, and HTML artifact verification tests."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.main import main
from src.reporting.server import create_server


def test_cli_main_generates_valid_artifacts_and_zero_breaches(tmp_path: Path) -> None:
    out_dir = tmp_path / "e2e_out"
    exit_code = main(
        ["--clients", "15", "--days", "90", "--seed", "77", "--output-dir", str(out_dir)]
    )
    assert exit_code == 0

    summary_file = out_dir / "summary.json"
    audit_file = out_dir / "compliance_events.json"
    certs_file = out_dir / "client_certificates.json"
    html_file = out_dir / "report.html"

    assert summary_file.exists()
    assert audit_file.exists()
    assert certs_file.exists()
    assert html_file.exists()

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary["simulation"]["num_clients"] == 15
    assert summary["simulation"]["num_days"] == 90
    assert summary["simulation"]["account_days_evaluated"] == 1350
    assert summary["simulation"]["adversarial_shocks_enabled"] is True
    assert summary["simulation"]["watchlist_protection_enabled"] is True
    assert summary["invariants"]["eod_compliance_breaches"] == 0
    assert summary["invariants"]["unsuitable_trades_executed"] == 0
    assert len(summary["clients"]) == 15

    certs = json.loads(certs_file.read_text(encoding="utf-8"))
    assert len(certs) == 15
    assert all(c["compliance_status"] == "CERTIFIED_ZERO_BREACHES" for c in certs)

    lat = summary["latency_per_day_50_accounts"]
    assert 0.0 < lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]

    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    assert audit["total_orders_evaluated"] == summary["invariants"]["orders_evaluated"]
    assert isinstance(audit["rule_counts"], dict)

    html = html_file.read_text(encoding="utf-8")
    assert "<svg" in html
    assert "Yubi Wealth" in html
    assert "50-Client IPS Explorer" in html
    assert "Live Stress Lab" in html
    assert "Adversarial Stress &amp; Lifecycle Windows" in html
    for tier in ("CONSERVATIVE", "MODERATE", "BALANCED", "GROWTH", "INSTITUTIONAL_TREASURY"):
        assert tier in html


def test_cli_no_shocks_flag_and_subprocess_execution(tmp_path: Path) -> None:
    out_dir = tmp_path / "subproc_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "--clients",
            "10",
            "--days",
            "60",
            "--seed",
            "19",
            "--no-shocks",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}"
    assert "EOD Breaches=0" in proc.stdout

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["simulation"]["adversarial_shocks_enabled"] is False
    assert summary["invariants"]["eod_compliance_breaches"] == 0


def test_opt_in_web_server_endpoints_and_live_simulation(tmp_path: Path) -> None:
    out_dir = tmp_path / "srv_out"
    assert main(["--clients", "5", "--days", "20", "--seed", "11", "--output-dir", str(out_dir)]) == 0

    server = create_server(output_dir=out_dir, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "Yubi Wealth" in body

        with urllib.request.urlopen(f"{base}/api/health") as resp:
            assert json.loads(resp.read().decode("utf-8"))["mode"] == "live"

        with urllib.request.urlopen(f"{base}/api/summary") as resp:
            assert json.loads(resp.read().decode("utf-8"))["simulation"]["num_clients"] == 5

        with urllib.request.urlopen(f"{base}/api/certificates") as resp:
            assert len(json.loads(resp.read().decode("utf-8"))) == 5

        # Live re-simulation via POST /api/simulate
        req = urllib.request.Request(
            f"{base}/api/simulate",
            data=json.dumps(
                {
                    "clients": 10,
                    "days": 30,
                    "seed": 123,
                    "enable_adversarial_shocks": True,
                    "enable_watchlist_protection": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["summary"]["simulation"]["num_clients"] == 10
            assert payload["summary"]["invariants"]["eod_compliance_breaches"] == 0
            assert len(payload["certificates"]) == 10
            assert isinstance(payload["rule_counts"], dict)

        # Invalid parameters (out of bounds + bool coercion) must return HTTP 400
        for bad_payload in ({"clients": 9999, "days": 30}, {"clients": True, "days": 30}):
            bad_req = urllib.request.Request(
                f"{base}/api/simulate",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(bad_req)
            assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_cli_invalid_arguments_return_nonzero_exit(tmp_path: Path) -> None:
    assert main(["--clients", "0", "--days", "10", "--output-dir", str(tmp_path)]) == 2
    assert main(["--clients", "5", "--days", "0", "--output-dir", str(tmp_path)]) == 2
