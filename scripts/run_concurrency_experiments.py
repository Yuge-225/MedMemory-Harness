from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.context import aggregate_stability, build_token_counter, compare_prefixes
from app.backends.gpu import RemoteGPUTelemetrySampler
from app.domain import CanonicalTranscript
from app.evaluation import EvidenceAuditor
from app.experiments.concurrency import ConcurrentLoadRunner, ConcurrencyPlan, LoadRequest
from app.harness.benchmark import BenchmarkConfig
from app.harness.replay import TranscriptReplayer
from app.memory import build_memory_strategy
from scripts.run_benchmark import build_generator, settings_for_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synchronized vLLM concurrency experiments")
    parser.add_argument("--plan", required=True, type=Path)
    return parser.parse_args()


def _load_transcript(
    config: BenchmarkConfig, case_id: str | None = None
) -> CanonicalTranscript:
    if case_id is None:
        case = config.cases[0]
    else:
        case = next(
            (candidate for candidate in config.cases if candidate.case_id == case_id),
            None,
        )
        if case is None:
            raise ValueError(f"Unknown concurrency case_id: {case_id}")
    value = json.loads(case.transcript_path.read_text(encoding="utf-8"))
    value["session_id"] = str(value.get("session_id") or f"concurrency_{case.case_id}")
    return CanonicalTranscript.from_dict(value)


def _prepare(
    config: BenchmarkConfig,
    transcript: CanonicalTranscript,
    token_counter,
    strategy_name: str,
    max_input_tokens: int,
):
    if config.context_budget is None:
        raise ValueError("Concurrency experiments require a context_budget")
    budget = replace(config.context_budget, max_input_tokens=max_input_tokens)
    strategy = build_memory_strategy(strategy_name)
    strategy.initialize(transcript.session_id)
    _, batches = TranscriptReplayer(config.replay).materialize(transcript)
    previous_text = ""
    rounds = []
    context = None
    for batch in batches:
        strategy.update(list(batch.segments))
        context = strategy.compile_context(
            config.task,
            budget=budget,
            token_counter=token_counter,
        )
        stability = compare_prefixes(previous_text, context.context_text, token_counter)
        rounds.append(
            {
                "context_tokens": context.token_accounting.get("used_context_tokens", 0),
                "prefix_stability": stability.to_dict(),
            }
        )
        previous_text = context.context_text
    if context is None:
        raise ValueError("Concurrency transcript has no replayable segments")
    return transcript, context, strategy.snapshot(), aggregate_stability(rounds)


def _flatten_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    client = dict(metadata.get("client_timing") or {})
    server = dict(metadata.get("server_metrics") or {})
    gpu = dict(metadata.get("gpu") or {})
    return {
        "ttft_ms": client.get("ttft_ms"),
        "inference_e2e_ms": client.get("e2e_ms"),
        "estimated_time_per_output_token_ms": client.get(
            "estimated_time_per_output_token_ms"
        ),
        "server_metrics_scope": server.get("scope"),
        "server_prefill_seconds": server.get("prefill_seconds_sum"),
        "server_decode_seconds": server.get("decode_seconds_sum"),
        "server_queue_seconds": server.get("queue_seconds_sum"),
        "kv_cache_usage_after": server.get("kv_cache_usage_after"),
        "prefix_cache_hit_rate": server.get("prefix_cache_hit_rate"),
        "gpu_peak_used_bytes": gpu.get("peak_used_bytes"),
        "gpu_peak_utilization_percent": gpu.get("peak_gpu_utilization_percent"),
        "gpu_mean_utilization_percent": gpu.get("mean_gpu_utilization_percent"),
        "gpu_peak_power_draw_watts": gpu.get("peak_power_draw_watts"),
        "gpu_peak_temperature_celsius": gpu.get("peak_temperature_celsius"),
    }


def main() -> int:
    args = parse_args()
    plan = ConcurrencyPlan.from_file(args.plan)
    config = BenchmarkConfig.from_file(plan.base_config_path)
    settings = settings_for_config(config)
    request_inference = dict(config.inference)
    request_inference["vllm_enable_gpu_sampling"] = False
    request_inference["vllm_gpu_telemetry_url"] = None
    request_config = replace(config, inference=request_inference)
    transcript = _load_transcript(config, plan.case_id)
    token_counter = build_token_counter(config.tokenizer)
    prepared_by_policy = {}
    prepared = {}
    for condition in plan.conditions:
        key = (condition.strategy, condition.max_input_tokens)
        if key not in prepared_by_policy:
            prepared_by_policy[key] = _prepare(
                config,
                transcript,
                token_counter,
                condition.strategy,
                condition.max_input_tokens,
            )
        prepared[condition.condition_id] = prepared_by_policy[key]
    auditor = EvidenceAuditor(config.guardrails) if config.guardrails.enabled else None

    def execute(request: LoadRequest) -> dict[str, Any]:
        transcript, context, memory_snapshot, stability = prepared[
            request.condition.condition_id
        ]
        generator = build_generator(request_config)
        try:
            note = generator.generate(context)
        except Exception as exc:
            metadata = generator.run_metadata()
            exc.metrics = {
                "context_tokens": context.token_accounting.get("used_context_tokens"),
                "context_truncated": context.token_accounting.get("truncated", False),
                "prefix_reuse_ratio": stability["mean_prefix_reuse_ratio"],
                "new_prefill_tokens_estimate": stability[
                    "total_new_prefill_tokens"
                ],
                **_flatten_metadata(metadata),
                "finish_reason": metadata.get("finish_reason"),
                "completion_tokens": (metadata.get("usage") or {}).get(
                    "completion_tokens"
                ),
                "generation_failure_class": (
                    metadata.get("structured_output") or {}
                ).get("failure_class"),
            }
            exc.generation_metadata = metadata
            raise
        audit = (
            auditor.audit(transcript, context, note, memory_snapshot)
            if auditor is not None
            else None
        )
        metrics = {
            "context_tokens": context.token_accounting.get("used_context_tokens"),
            "context_truncated": context.token_accounting.get("truncated", False),
            "audit_passed": audit.passed if audit else None,
            "prefix_reuse_ratio": stability["mean_prefix_reuse_ratio"],
            "new_prefill_tokens_estimate": stability["total_new_prefill_tokens"],
            **_flatten_metadata(generator.run_metadata()),
        }
        return {"metrics": metrics, "audit": audit.to_dict() if audit else None}

    wave_sampler_factory = None
    if settings.vllm_gpu_telemetry_url:
        wave_sampler_factory = lambda: RemoteGPUTelemetrySampler(
            settings.vllm_gpu_telemetry_url,
            token=settings.vllm_gpu_telemetry_token,
            interval_seconds=settings.vllm_gpu_telemetry_interval_seconds,
        )
    manifest = ConcurrentLoadRunner(
        plan,
        execute,
        wave_sampler_factory=wave_sampler_factory,
    ).run()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 1 if manifest["failed_requests"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
