from __future__ import annotations

import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any


_SAMPLE_PATTERN = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>.*)\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]Inf)$"
)
_USER_AGENT = "MedMemory-vLLM-Benchmark/1"


@dataclass(frozen=True, slots=True)
class PrometheusSnapshot:
    captured_at_ns: int
    samples: dict[str, float]
    sample_counts: dict[str, int] = field(default_factory=dict)

    def get(self, name: str, default: float = 0.0) -> float:
        return self.samples.get(name, default)

    def average(self, name: str, default: float = 0.0) -> float:
        count = self.sample_counts.get(name, 0)
        if count:
            return self.samples.get(name, default) / count
        return self.samples.get(name, default)


def parse_prometheus_text(text: str) -> PrometheusSnapshot:
    samples: dict[str, float] = {}
    sample_counts: dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_PATTERN.match(line)
        if not match:
            continue
        value_text = match.group("value")
        if value_text == "NaN":
            continue
        if value_text == "+Inf":
            value = float("inf")
        elif value_text == "-Inf":
            value = float("-inf")
        else:
            value = float(value_text)
        name = match.group("name")
        samples[name] = samples.get(name, 0.0) + value
        sample_counts[name] = sample_counts.get(name, 0) + 1
    return PrometheusSnapshot(
        captured_at_ns=time.perf_counter_ns(),
        samples=samples,
        sample_counts=sample_counts,
    )


class VLLMMetricsClient:
    """Reads server-wide vLLM Prometheus metrics before and after a workload."""

    COUNTERS = {
        "prefix_cache_queries": ("vllm:prefix_cache_queries",),
        "prefix_cache_hits": ("vllm:prefix_cache_hits",),
        "prompt_tokens": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
        "generation_tokens": (
            "vllm:generation_tokens_total",
            "vllm:generation_tokens",
        ),
        "preemptions": ("vllm:num_preemptions",),
        "successful_requests": ("vllm:request_success_total",),
    }
    HISTOGRAM_SUMS = {
        "ttft_seconds_sum": "vllm:time_to_first_token_seconds_sum",
        "e2e_seconds_sum": "vllm:e2e_request_latency_seconds_sum",
        "queue_seconds_sum": "vllm:request_queue_time_seconds_sum",
        "prefill_seconds_sum": "vllm:request_prefill_time_seconds_sum",
        "decode_seconds_sum": "vllm:request_decode_time_seconds_sum",
        "inter_token_seconds_sum": "vllm:inter_token_latency_seconds_sum",
    }
    GAUGES = {
        "kv_cache_usage": "vllm:kv_cache_usage_perc",
        "requests_running": "vllm:num_requests_running",
        "requests_waiting": "vllm:num_requests_waiting",
    }

    def __init__(self, metrics_url: str, timeout_seconds: float = 5.0):
        self.metrics_url = metrics_url
        self.timeout_seconds = timeout_seconds

    def snapshot(self) -> PrometheusSnapshot:
        request = urllib.request.Request(
            self.metrics_url,
            headers={
                "Accept": "text/plain",
                "User-Agent": _USER_AGENT,
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            payload = response.read().decode("utf-8", errors="replace")
        return parse_prometheus_text(payload)

    def safe_snapshot(self) -> tuple[PrometheusSnapshot | None, str | None]:
        try:
            return self.snapshot(), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    @classmethod
    def delta(
        cls,
        before: PrometheusSnapshot | None,
        after: PrometheusSnapshot | None,
    ) -> dict[str, Any] | None:
        if before is None or after is None:
            return None
        value: dict[str, Any] = {
            "scope": "server_wide_between_snapshots",
            "observation_ms": round(
                (after.captured_at_ns - before.captured_at_ns) / 1_000_000,
                3,
            ),
        }
        for output_name, metric_names in cls.COUNTERS.items():
            metric_name = next(
                (name for name in metric_names if name in after.samples or name in before.samples),
                metric_names[0],
            )
            value[output_name] = round(after.get(metric_name) - before.get(metric_name), 6)
        for output_name, metric_name in cls.HISTOGRAM_SUMS.items():
            value[output_name] = round(after.get(metric_name) - before.get(metric_name), 6)
        for output_name, metric_name in cls.GAUGES.items():
            if output_name == "kv_cache_usage":
                value[f"{output_name}_after"] = after.average(metric_name)
            else:
                value[f"{output_name}_after"] = after.get(metric_name)
        queries = value["prefix_cache_queries"]
        hits = value["prefix_cache_hits"]
        value["prefix_cache_hit_rate"] = round(hits / queries, 6) if queries > 0 else None
        return value
