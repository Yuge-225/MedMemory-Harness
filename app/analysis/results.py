from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any, Iterable


LATENCY_METRICS = (
    "ttft_ms",
    "inference_e2e_ms",
    "server_prefill_seconds",
    "server_decode_seconds",
    "server_queue_seconds",
)
RESOURCE_METRICS = (
    "context_tokens",
    "kv_cache_usage_after",
    "prefix_cache_hit_rate",
    "gpu_peak_used_bytes",
    "gpu_peak_utilization_percent",
    "gpu_mean_utilization_percent",
    "gpu_peak_power_draw_watts",
    "gpu_peak_temperature_celsius",
)


def percentile(values: Iterable[float], quantile: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_median_ci(
    values: list[float],
    *,
    samples: int,
    confidence: float,
    seed: int,
) -> tuple[float | None, float | None]:
    if not values or samples < 1:
        return None, None
    rng = random.Random(seed)
    medians = []
    for _ in range(samples):
        draw = [rng.choice(values) for _ in values]
        medians.append(statistics.median(draw))
    alpha = (1 - confidence) / 2
    return percentile(medians, alpha), percentile(medians, 1 - alpha)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


class ResultAnalyzer:
    """Aggregate benchmark directories into machine-readable and visual reports."""

    def __init__(
        self,
        *,
        bootstrap_samples: int = 1000,
        confidence: float = 0.95,
        random_seed: int = 6950,
        include_warmups: bool = False,
    ):
        if bootstrap_samples < 1:
            raise ValueError("bootstrap_samples must be at least 1")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        self.bootstrap_samples = bootstrap_samples
        self.confidence = confidence
        self.random_seed = random_seed
        self.include_warmups = include_warmups

    def load(self, root: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for manifest_path in sorted(root.resolve().rglob("manifest.json")):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            condition = dict(manifest.get("config", {}).get("systems_condition", {}))
            phase = str(condition.get("phase", "measured"))
            if phase == "warmup" and not self.include_warmups:
                continue
            runs_path = Path(manifest.get("runs_file", manifest_path.parent / "runs.jsonl"))
            if not runs_path.is_file():
                continue
            with runs_path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    run = json.loads(line)
                    metrics = dict(run.get("metrics", {}))
                    row = {
                        "experiment_id": manifest.get("experiment_id"),
                        "condition_id": str(condition.get("id", "default")),
                        "condition_label": str(condition.get("label", "Default")),
                        "phase": phase,
                        "case_id": run.get("case_id"),
                        "strategy": run.get("strategy"),
                        "repetition": run.get("repetition"),
                        "status": run.get("status"),
                        "audit_passed": metrics.get("audit_passed"),
                        "manifest_path": str(manifest_path),
                    }
                    row.update(metrics)
                    rows.append(row)
        return rows

    def summarize(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[
                (
                    str(row["condition_id"]),
                    str(row["condition_label"]),
                    str(row.get("strategy") or "unknown"),
                )
            ].append(row)
        summaries = []
        for group_index, ((condition_id, label, strategy), items) in enumerate(
            sorted(grouped.items())
        ):
            executed = [
                item
                for item in items
                if item.get("status") in {"completed", "quality_rejected"}
            ]
            summary: dict[str, Any] = {
                "condition_id": condition_id,
                "condition_label": label,
                "strategy": strategy,
                "runs": len(items),
                "completed_runs": sum(
                    item.get("status") == "completed" for item in items
                ),
                "failed_runs": sum(item.get("status") == "failed" for item in items),
                "quality_rejected_runs": sum(
                    item.get("status") == "quality_rejected" for item in items
                ),
                "success_rate": len(executed) / len(items) if items else None,
            }
            audits = [item.get("audit_passed") for item in executed]
            audited = [value for value in audits if isinstance(value, bool)]
            summary["quality_pass_rate"] = (
                sum(audited) / len(audited) if audited else None
            )
            for metric in LATENCY_METRICS + RESOURCE_METRICS:
                values = [
                    number
                    for item in executed
                    if (number := _number(item.get(metric))) is not None
                ]
                summary[f"{metric}_mean"] = statistics.fmean(values) if values else None
                summary[f"{metric}_p50"] = percentile(values, 0.5)
                summary[f"{metric}_p95"] = percentile(values, 0.95)
                summary[f"{metric}_p99"] = percentile(values, 0.99)
                if metric in {"ttft_ms", "inference_e2e_ms"}:
                    low, high = _bootstrap_median_ci(
                        values,
                        samples=self.bootstrap_samples,
                        confidence=self.confidence,
                        seed=self.random_seed + group_index,
                    )
                    summary[f"{metric}_p50_ci_low"] = low
                    summary[f"{metric}_p50_ci_high"] = high
            summaries.append(summary)
        return summaries

    def write(self, input_dir: Path, output_dir: Path) -> dict[str, Any]:
        rows = self.load(input_dir)
        summaries = self.summarize(rows)
        output_dir.mkdir(parents=True, exist_ok=True)
        rows_path = output_dir / "runs_flat.csv"
        summary_csv_path = output_dir / "summary.csv"
        summary_json_path = output_dir / "summary.json"
        report_path = output_dir / "report.md"
        latency_path = output_dir / "latency.svg"
        gpu_path = output_dir / "gpu.svg"
        pareto_path = output_dir / "quality_latency.svg"
        self._write_csv(rows_path, rows)
        self._write_csv(summary_csv_path, summaries)
        summary_json_path.write_text(
            json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report_path.write_text(self._markdown(summaries), encoding="utf-8")
        latency_path.write_text(self._bar_chart(summaries, "ttft_ms_p50", "Median TTFT (ms)"), encoding="utf-8")
        gpu_path.write_text(
            self._bar_chart(
                summaries,
                "gpu_mean_utilization_percent_p50",
                "Median mean GPU utilization (%)",
            ),
            encoding="utf-8",
        )
        pareto_path.write_text(self._pareto_chart(summaries), encoding="utf-8")
        manifest = {
            "schema_version": "1",
            "input_dir": str(input_dir.resolve()),
            "rows": len(rows),
            "groups": len(summaries),
            "bootstrap_samples": self.bootstrap_samples,
            "confidence": self.confidence,
            "include_warmups": self.include_warmups,
            "artifacts": {
                "runs_csv": str(rows_path),
                "summary_csv": str(summary_csv_path),
                "summary_json": str(summary_json_path),
                "report": str(report_path),
                "latency_chart": str(latency_path),
                "gpu_chart": str(gpu_path),
                "quality_latency_chart": str(pareto_path),
            },
        }
        (output_dir / "analysis_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return manifest

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = sorted({key for row in rows for key in row})
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _markdown(summaries: list[dict[str, Any]]) -> str:
        lines = [
            "# Systems Experiment Report",
            "",
            "Warm-up runs are excluded unless explicitly requested.",
            "",
            "| Condition | Strategy | Runs | Success | Quality pass | TTFT P50 ms | E2E P50 ms | GPU mean % | VRAM GiB |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for item in summaries:
            def show(value: Any, scale: float = 1.0) -> str:
                return "—" if value is None else f"{float(value) / scale:.2f}"

            lines.append(
                "| {condition} | {strategy} | {runs} | {success} | {quality} | {ttft} | {e2e} | {gpu} | {vram} |".format(
                    condition=item["condition_label"],
                    strategy=item["strategy"],
                    runs=item["runs"],
                    success=show(item["success_rate"]),
                    quality=show(item["quality_pass_rate"]),
                    ttft=show(item["ttft_ms_p50"]),
                    e2e=show(item["inference_e2e_ms_p50"]),
                    gpu=show(item["gpu_mean_utilization_percent_p50"]),
                    vram=show(item["gpu_peak_used_bytes_p50"], 1024**3),
                )
            )
        lines.extend(
            [
                "",
                "Interpret latency differences only after checking run count, confidence intervals, quality pass rate, condition order, and deployment metadata.",
            ]
        )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _bar_chart(summaries: list[dict[str, Any]], metric: str, title: str) -> str:
        data = [(f"{x['condition_id']} / {x['strategy']}", _number(x.get(metric))) for x in summaries]
        data = [(label, value) for label, value in data if value is not None]
        width = max(720, len(data) * 110 + 120)
        height = 430
        plot_height = 300
        maximum = max((value for _, value in data), default=1.0) or 1.0
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="24" y="32" font-family="sans-serif" font-size="20" font-weight="600">{escape(title)}</text>',
            f'<line x1="70" y1="360" x2="{width - 20}" y2="360" stroke="#374151"/>',
        ]
        for index, (label, value) in enumerate(data):
            x = 90 + index * 110
            bar_height = value / maximum * plot_height
            y = 360 - bar_height
            parts.extend(
                [
                    f'<rect x="{x}" y="{y:.1f}" width="64" height="{bar_height:.1f}" rx="4" fill="#2563eb"/>',
                    f'<text x="{x + 32}" y="{y - 7:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11">{value:.1f}</text>',
                    f'<text x="{x + 32}" y="380" text-anchor="middle" font-family="sans-serif" font-size="9" transform="rotate(28 {x + 32} 380)">{escape(label)}</text>',
                ]
            )
        parts.append("</svg>")
        return "\n".join(parts)

    @staticmethod
    def _pareto_chart(summaries: list[dict[str, Any]]) -> str:
        data = []
        for item in summaries:
            latency = _number(item.get("inference_e2e_ms_p50"))
            quality = _number(item.get("quality_pass_rate"))
            if latency is not None and quality is not None:
                data.append((item, latency, quality))
        width, height = 760, 460
        max_latency = max((latency for _, latency, _ in data), default=1.0) or 1.0
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<text x="24" y="32" font-family="sans-serif" font-size="20" font-weight="600">Quality–latency comparison</text>',
            '<line x1="70" y1="390" x2="730" y2="390" stroke="#374151"/>',
            '<line x1="70" y1="70" x2="70" y2="390" stroke="#374151"/>',
            '<text x="400" y="435" text-anchor="middle" font-family="sans-serif" font-size="13">Median E2E latency (ms)</text>',
            '<text x="18" y="230" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(-90 18 230)">Quality pass rate</text>',
        ]
        for item, latency, quality in data:
            x = 70 + latency / max_latency * 640
            y = 390 - quality * 300
            label = f"{item['condition_id']} / {item['strategy']}"
            parts.extend(
                [
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#dc2626"/>',
                    f'<text x="{x + 8:.1f}" y="{y - 8:.1f}" font-family="sans-serif" font-size="10">{escape(label)}</text>',
                ]
            )
        parts.append("</svg>")
        return "\n".join(parts)
