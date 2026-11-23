from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


FIELDS = (
    "index",
    "uuid",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "power.draw",
    "temperature.gpu",
)


def read_gpus() -> list[dict[str, object]]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(FIELDS)}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    values = []
    for line in output.strip().splitlines():
        item = [part.strip() for part in line.split(",")]
        values.append(
            {
                "index": int(item[0]),
                "uuid": item[1],
                "gpu_utilization_percent": float(item[2]),
                "memory_utilization_percent": float(item[3]),
                "memory_used_mib": float(item[4]),
                "memory_total_mib": float(item[5]),
                "power_draw_watts": float(item[6]),
                "temperature_celsius": float(item[7]),
            }
        )
    return values


def build_handler(token: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self._write(200, {"status": "ok"})
                return
            if self.path != "/telemetry":
                self._write(404, {"error": "not_found"})
                return
            if self.headers.get("Authorization") != f"Bearer {token}":
                self._write(401, {"error": "unauthorized"})
                return
            try:
                self._write(
                    200,
                    {
                        "schema_version": "1",
                        "captured_at_unix_ns": time.time_ns(),
                        "captured_at": datetime.now(timezone.utc).isoformat(),
                        "gpus": read_gpus(),
                    },
                )
            except Exception as exc:
                self._write(
                    503,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

        def _write(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return None

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Expose nvidia-smi telemetry as JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9400)
    parser.add_argument("--token", default=os.getenv("MEDMEMORY_GPU_TELEMETRY_TOKEN"))
    args = parser.parse_args()
    if not args.token:
        parser.error("--token or MEDMEMORY_GPU_TELEMETRY_TOKEN is required")
    ThreadingHTTPServer((args.host, args.port), build_handler(args.token)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
