from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


class ConcurrencyAnalyzer:
    def load(self, root: Path, *, include_warmups: bool = False) -> tuple[list[dict], list[dict]]:
        requests: list[dict] = []
        waves: list[dict] = []
        for manifest_path in root.resolve().rglob("suite_manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not str(manifest.get("suite_id", "")).startswith("concurrency_"):
                continue
            for key, destination in (("requests_file", requests), ("waves_file", waves)):
                path = Path(manifest[key])
                if not path.is_file():
                    continue
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        if include_warmups or item.get("phase") != "warmup":
                            destination.append(item)
        return requests, waves

    def summarize(self, requests: list[dict], waves: list[dict]) -> list[dict[str, Any]]:
        request_groups: dict[str, list[dict]] = defaultdict(list)
        wave_groups: dict[str, list[dict]] = defaultdict(list)
        for item in requests:
            request_groups[str(item["condition_id"])].append(item)
        for item in waves:
            wave_groups[str(item["condition_id"])].append(item)
        summaries = []
        for condition_id, items in sorted(request_groups.items()):
            executed = [item for item in items if item.get("status") == "completed"]
            wave_items = wave_groups.get(condition_id, [])
            first = items[0]
            summary: dict[str, Any] = {
                "condition_id": condition_id,
                "condition_label": first.get("condition_label"),
                "strategy": first.get("strategy"),
                "concurrency": first.get("concurrency"),
                "max_input_tokens": first.get("max_input_tokens"),
                "requests": len(items),
                "completed_requests": len(executed),
                "failed_requests": len(items) - len(executed),
                "success_rate": len(executed) / len(items) if items else None,
            }
            audits = [item.get("metrics", {}).get("audit_passed") for item in executed]
            audits = [value for value in audits if isinstance(value, bool)]
            summary["quality_pass_rate"] = sum(audits) / len(audits) if audits else None
            for metric in (
                "client_elapsed_ms",
                "ttft_ms",
                "inference_e2e_ms",
                "server_queue_seconds",
                "kv_cache_usage_after",
            ):
                values = []
                for item in executed:
                    source = item if metric == "client_elapsed_ms" else item.get("metrics", {})
                    number = _number(source.get(metric))
                    if number is not None:
                        values.append(number)
                summary[f"{metric}_p50"] = _percentile(values, 0.50)
                summary[f"{metric}_p95"] = _percentile(values, 0.95)
                summary[f"{metric}_p99"] = _percentile(values, 0.99)
            for metric in (
                "mean_gpu_utilization_percent",
                "peak_gpu_utilization_percent",
                "peak_used_bytes",
                "peak_power_draw_watts",
                "peak_temperature_celsius",
            ):
                values = [
                    number
                    for item in wave_items
                    if (number := _number(item.get("gpu", {}).get(metric))) is not None
                ]
                summary[f"wave_gpu_{metric}_p50"] = _percentile(values, 0.50)
                summary[f"wave_gpu_{metric}_p95"] = _percentile(values, 0.95)
            throughput = [
                value
                for item in wave_items
                if (value := _number(item.get("throughput_requests_per_second"))) is not None
            ]
            summary["throughput_requests_per_second_mean"] = (
                statistics.fmean(throughput) if throughput else None
            )
            summary["throughput_requests_per_second_p50"] = _percentile(throughput, 0.50)
            summaries.append(summary)
        return summaries

    def write(self, input_dir: Path, output_dir: Path, *, include_warmups: bool = False) -> dict:
        requests, waves = self.load(input_dir, include_warmups=include_warmups)
        summaries = self.summarize(requests, waves)
        output_dir.mkdir(parents=True, exist_ok=True)
        self._csv(output_dir / "concurrency_summary.csv", summaries)
        (output_dir / "concurrency_summary.json").write_text(
            json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "concurrency_report.md").write_text(
            self._markdown(summaries), encoding="utf-8"
        )
        manifest = {
            "schema_version": "1",
            "input_dir": str(input_dir.resolve()),
            "request_rows": len(requests),
            "wave_rows": len(waves),
            "groups": len(summaries),
            "include_warmups": include_warmups,
        }
        (output_dir / "concurrency_analysis_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return manifest

    @staticmethod
    def _csv(path: Path, rows: list[dict]) -> None:
        fields = sorted({key for row in rows for key in row})
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _markdown(rows: list[dict]) -> str:
        def show(value: Any) -> str:
            return "—" if value is None else f"{float(value):.2f}"

        lines = [
            "# Concurrency Experiment Report",
            "",
            "Warm-up waves are excluded unless explicitly requested.",
            "",
            "| Condition | Policy | C | Requests | Success | Quality | TTFT P95 ms | E2E P95 ms | Throughput req/s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for item in rows:
            lines.append(
                "| {condition} | {strategy} | {concurrency} | {requests} | {success} | {quality} | {ttft} | {e2e} | {throughput} |".format(
                    condition=item["condition_label"],
                    strategy=item["strategy"],
                    concurrency=item["concurrency"],
                    requests=item["requests"],
                    success=show(item["success_rate"]),
                    quality=show(item["quality_pass_rate"]),
                    ttft=show(item["ttft_ms_p95"]),
                    e2e=show(item["inference_e2e_ms_p95"]),
                    throughput=show(item["throughput_requests_per_second_mean"]),
                )
            )
        lines.extend(
            [
                "",
                "Treat P95/P99 as descriptive when the number of measured requests is small. Prometheus request deltas may overlap under concurrency and are server-scoped.",
            ]
        )
        return "\n".join(lines) + "\n"
