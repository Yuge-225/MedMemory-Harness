from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable, Iterator
from copy import deepcopy
from typing import Any

from ..domain import ClinicalNote, ContextPackage
from ..generation import CLINICAL_NOTE_SCHEMA, NoteGenerator, StructuredOutputError
from .gpu import GPUMemorySampler, RemoteGPUTelemetrySampler
from .vllm_metrics import VLLMMetricsClient


StreamTransport = Callable[[dict[str, Any]], Iterator[dict[str, Any]]]
_USER_AGENT = "MedMemory-vLLM-Benchmark/1"


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


class VLLMNoteGenerator(NoteGenerator):
    name = "vllm-openai-compatible"
    version = "1"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout_seconds: float = 120.0,
        metrics_url: str | None = None,
        enable_gpu_sampling: bool = False,
        gpu_device_index: int = 0,
        gpu_telemetry_url: str | None = None,
        gpu_telemetry_token: str | None = None,
        gpu_telemetry_interval_seconds: float = 0.1,
        transport: StreamTransport | None = None,
        metrics_client: VLLMMetricsClient | None = None,
        gpu_sampler_factory: Callable[[], GPUMemorySampler] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.enable_gpu_sampling = enable_gpu_sampling
        self.gpu_device_index = gpu_device_index
        self.gpu_telemetry_url = gpu_telemetry_url
        self._transport = transport or self._http_stream
        self.metrics_client = metrics_client or (
            VLLMMetricsClient(metrics_url, timeout_seconds=min(timeout_seconds, 5.0))
            if metrics_url
            else None
        )
        if gpu_sampler_factory is not None:
            self._gpu_sampler_factory = gpu_sampler_factory
        elif gpu_telemetry_url:
            self._gpu_sampler_factory = lambda: RemoteGPUTelemetrySampler(
                gpu_telemetry_url,
                token=gpu_telemetry_token,
                interval_seconds=gpu_telemetry_interval_seconds,
            )
            self.enable_gpu_sampling = True
        else:
            self._gpu_sampler_factory = lambda: GPUMemorySampler(
                device_index=self.gpu_device_index
            )
        self._last_metadata: dict[str, Any] = {}

    def generate(self, context: ContextPackage) -> ClinicalNote:
        self._last_metadata = {}
        unique_evidence_ids = list(dict.fromkeys(context.evidence_segments))
        if not unique_evidence_ids:
            raise ValueError("vLLM structured generation requires evidence segment IDs")
        allowed_ids = ", ".join(unique_evidence_ids)
        request_schema = deepcopy(CLINICAL_NOTE_SCHEMA)
        request_schema["properties"]["evidence_map"]["items"]["properties"][
            "segment_ids"
        ]["items"]["enum"] = unique_evidence_ids
        instructions = (
            "Generate a draft SOAP clinical note for a research prototype. "
            "Use only supplied context. Preserve uncertainty, negation, corrections, "
            "and SUPERSEDES relationships. Do not repeat superseded values as active facts. "
            "Keep each SOAP section concise: include only clinically material facts and use "
            "no more than four short sentences total. Return at most four evidence_map items, "
            "with at most two segment IDs per item. Every evidence claim must cite canonical "
            "segment IDs from the allowed list, copied exactly. Never use timestamps, fact "
            "IDs, ranges, or invented identifiers as segment IDs."
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instructions},
                {
                    "role": "user",
                    "content": (
                        f"Task: {context.task}\n"
                        f"Context policy: {context.strategy}\n"
                        f"Allowed evidence segment IDs: {allowed_ids}\n"
                        f"Context:\n{context.context_text}"
                    ),
                },
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "structured_outputs": {"json": request_schema},
        }
        max_output_tokens = context.token_accounting.get("max_output_tokens")
        if max_output_tokens is not None:
            payload["max_tokens"] = int(max_output_tokens)

        before_metrics, before_error = (
            self.metrics_client.safe_snapshot()
            if self.metrics_client
            else (None, None)
        )
        sampler = self._gpu_sampler_factory()
        request_started_ns = time.perf_counter_ns()
        first_content_ns: int | None = None
        content_times_ns: list[int] = []
        content_parts: list[str] = []
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None
        with sampler if self.enable_gpu_sampling else _NullSampler() as active_sampler:
            for event in self._transport(payload):
                if event.get("usage"):
                    usage = dict(event["usage"])
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if not content:
                    continue
                if not isinstance(content, str):
                    content = str(content)
                now_ns = time.perf_counter_ns()
                if first_content_ns is None:
                    first_content_ns = now_ns
                content_times_ns.append(now_ns)
                content_parts.append(content)
        completed_ns = time.perf_counter_ns()
        after_metrics, after_error = (
            self.metrics_client.safe_snapshot()
            if self.metrics_client
            else (None, None)
        )

        output_text = "".join(content_parts).strip()
        if output_text.startswith("```json"):
            output_text = output_text[7:]
        if output_text.startswith("```"):
            output_text = output_text[3:]
        if output_text.endswith("```"):
            output_text = output_text[:-3]
        output_text = output_text.strip()
        ttft_ms = (
            (first_content_ns - request_started_ns) / 1_000_000
            if first_content_ns is not None
            else None
        )
        e2e_ms = (completed_ns - request_started_ns) / 1_000_000
        inter_chunk_ms = [
            (current - previous) / 1_000_000
            for previous, current in zip(content_times_ns, content_times_ns[1:])
        ]
        completion_tokens = int((usage or {}).get("completion_tokens") or 0)
        decode_ms = (
            (completed_ns - first_content_ns) / 1_000_000
            if first_content_ns is not None
            else None
        )
        self._last_metadata = {
            "model": self.model,
            "base_url": self.base_url,
            "finish_reason": finish_reason,
            "max_output_tokens": max_output_tokens,
            "usage": usage,
            "client_timing": {
                "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
                "e2e_ms": round(e2e_ms, 3),
                "decode_after_first_content_ms": (
                    round(decode_ms, 3) if decode_ms is not None else None
                ),
                "content_chunks": len(content_parts),
                "mean_inter_chunk_ms": (
                    round(sum(inter_chunk_ms) / len(inter_chunk_ms), 3)
                    if inter_chunk_ms
                    else None
                ),
                "p95_inter_chunk_ms": (
                    round(_percentile(inter_chunk_ms, 0.95), 3)
                    if inter_chunk_ms
                    else None
                ),
                "estimated_time_per_output_token_ms": (
                    round(decode_ms / max(completion_tokens - 1, 1), 3)
                    if decode_ms is not None and completion_tokens
                    else None
                ),
            },
            "server_metrics": VLLMMetricsClient.delta(before_metrics, after_metrics),
            "metrics_errors": [
                error for error in (before_error, after_error) if error is not None
            ],
            "gpu": active_sampler.result(),
            "structured_output": {
                "output_characters": len(output_text),
                "json_valid": False,
                "failure_class": None,
            },
        }
        if not output_text:
            self._raise_structured_output_error(
                "The vLLM server returned no streamed content",
                "empty_output",
            )
        if finish_reason == "length":
            self._raise_structured_output_error(
                "The vLLM response reached max_output_tokens before completing JSON",
                "output_truncated",
            )
        try:
            value = json.loads(output_text)
        except json.JSONDecodeError as exc:
            self._raise_structured_output_error(
                f"The vLLM response was not valid JSON: {exc}",
                "invalid_structured_output",
            )
        self._last_metadata["structured_output"]["json_valid"] = True
        return ClinicalNote(
            subjective=str(value["subjective"]),
            objective=str(value["objective"]),
            assessment=str(value["assessment"]),
            plan=str(value["plan"]),
            evidence_map=list(value["evidence_map"]),
        )

    def run_metadata(self) -> dict[str, Any]:
        return dict(self._last_metadata)

    def _raise_structured_output_error(
        self, message: str, failure_class: str
    ) -> None:
        self._last_metadata["structured_output"]["failure_class"] = failure_class
        raise StructuredOutputError(
            message,
            failure_class=failure_class,
            generation_metadata=self.run_metadata(),
        )

    def _http_stream(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": _USER_AGENT,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                if data:
                    yield json.loads(data)


class _NullSampler:
    def __enter__(self) -> "_NullSampler":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def result(self) -> dict[str, Any]:
        return {
            "available": False,
            "error": "Local GPU sampling is disabled",
        }
