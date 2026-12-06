"""Opt-in lightweight stdlib HTTP server for live interactive Yubi Wealth dashboard."""

from __future__ import annotations

from collections import Counter
import json
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from src.agents.orchestrator import PortfolioOrchestrator
from src.config import SimulationConfig
from src.models import ComplianceStatus
from src.reporting.dashboard import export_reports
from src.reporting.metrics import build_client_certificates, build_summary_report
from src.reporting.web_ui import extract_tier_series


_MAX_REQUEST_BYTES = 65_536


def _parse_strict_int(value: Any, default: int, name: str) -> int:
    raw = default if value is None else value
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Field '{name}' must be an integer.")
    return raw


class _DashboardHandler(BaseHTTPRequestHandler):
    """Serves report.html and live JSON simulation endpoints."""

    def __init__(self, *args: Any, output_dir: Path, **kwargs: Any) -> None:
        self.output_dir = output_dir
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        """Silence noisy default stderr request logging during automated runs."""
        return

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            json.dumps(payload).encode("utf-8"),
        )

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/report.html"):
            html_path = self.output_dir / "report.html"
            if not html_path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "report.html not generated"})
                return
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                html_path.read_bytes(),
            )
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "mode": "live"})
            return

        if path == "/api/summary":
            p = self.output_dir / "summary.json"
            if not p.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "summary.json missing"})
                return
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", p.read_bytes())
            return

        if path == "/api/certificates":
            p = self.output_dir / "client_certificates.json"
            if not p.exists():
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": "client_certificates.json missing"}
                )
                return
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", p.read_bytes())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/simulate":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > _MAX_REQUEST_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Payload size must be 0..{_MAX_REQUEST_BYTES} bytes"},
                )
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body: Dict[str, Any] = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object.")

            clients = _parse_strict_int(body.get("clients"), 50, "clients")
            days = _parse_strict_int(body.get("days"), 504, "days")
            seed = _parse_strict_int(body.get("seed"), 42, "seed")
            if not (1 <= clients <= 500) or not (5 <= days <= 1008):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "clients must be 1..500 and days must be 5..1008"},
                )
                return

            cfg = SimulationConfig(
                num_clients=clients,
                num_days=days,
                seed=seed,
                enable_adversarial_shocks=bool(body.get("enable_adversarial_shocks", True)),
                enable_watchlist_protection=bool(body.get("enable_watchlist_protection", True)),
            )
            result = PortfolioOrchestrator(cfg).run()
            summary = build_summary_report(result)
            export_reports(result, summary, self.output_dir)
            certs = build_client_certificates(result)
            all_notable = [
                rec.model_dump()
                for rec in result.ledger.audit_log
                if rec.status != ComplianceStatus.APPROVED or rec.violated_rules
            ]
            rule_counts = dict(
                sorted(
                    Counter(
                        rule for rec in all_notable for rule in rec.get("violated_rules", [])
                    ).items()
                )
            )

            self._send_json(
                HTTPStatus.OK,
                {
                    "summary": summary,
                    "certificates": certs,
                    "events": all_notable[:200],
                    "rule_counts": rule_counts,
                    "chart": extract_tier_series(result),
                },
            )
        except Exception as exc:  # pragma: no cover - defensive boundary
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(output_dir: Path, host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer serving the Yubi Wealth dashboard."""
    handler_cls = partial(_DashboardHandler, output_dir=output_dir)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_forever(output_dir: Path, host: str = "0.0.0.0", port: int = 8000) -> None:
    """Serve the live Yubi Wealth dashboard until interrupted."""
    server = create_server(output_dir=output_dir, host=host, port=port)
    actual_port = server.server_address[1]
    print(f"\nYubi Wealth Interactive Web UI running at http://localhost:{actual_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
