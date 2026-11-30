from __future__ import annotations

import time
import uuid
from contextlib import nullcontext
from typing import Any

from .context import ContextBudget, TokenCounter
from .domain import CanonicalTranscript
from .evaluation import EvidenceAuditor
from .generation import NoteGenerator
from .memory import build_memory_strategy
from .storage import SessionStore
from .harness.trace import TraceRecorder


def metrics_from_generator_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    client_timing = dict(metadata.get("client_timing") or {})
    server_metrics = dict(metadata.get("server_metrics") or {})
    gpu_metrics = dict(metadata.get("gpu") or {})
    structured_output = dict(metadata.get("structured_output") or {})
    return {
        "ttft_ms": client_timing.get("ttft_ms"),
        "inference_e2e_ms": client_timing.get("e2e_ms"),
        "estimated_time_per_output_token_ms": client_timing.get(
            "estimated_time_per_output_token_ms"
        ),
        "server_metrics_scope": server_metrics.get("scope"),
        "server_prefill_seconds": server_metrics.get("prefill_seconds_sum"),
        "server_decode_seconds": server_metrics.get("decode_seconds_sum"),
        "server_queue_seconds": server_metrics.get("queue_seconds_sum"),
        "kv_cache_usage_after": server_metrics.get("kv_cache_usage_after"),
        "prefix_cache_hit_rate": server_metrics.get("prefix_cache_hit_rate"),
        "gpu_peak_used_bytes": gpu_metrics.get("peak_used_bytes"),
        "gpu_samples": gpu_metrics.get("samples"),
        "gpu_peak_utilization_percent": gpu_metrics.get(
            "peak_gpu_utilization_percent"
        ),
        "gpu_mean_utilization_percent": gpu_metrics.get(
            "mean_gpu_utilization_percent"
        ),
        "gpu_peak_power_draw_watts": gpu_metrics.get("peak_power_draw_watts"),
        "gpu_peak_temperature_celsius": gpu_metrics.get(
            "peak_temperature_celsius"
        ),
        "finish_reason": metadata.get("finish_reason"),
        "completion_tokens": (metadata.get("usage") or {}).get("completion_tokens"),
        "output_characters": structured_output.get("output_characters"),
        "structured_output_valid": structured_output.get("json_valid"),
        "generation_failure_class": structured_output.get("failure_class"),
    }


class PipelineRunner:
    def __init__(self, store: SessionStore, note_generator: NoteGenerator):
        self.store = store
        self.note_generator = note_generator

    def run(
        self,
        transcript: CanonicalTranscript,
        strategy_name: str,
        task: str = "generate_soap_note",
        *,
        run_metadata: dict[str, Any] | None = None,
        trace_recorder: TraceRecorder | None = None,
        context_budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
        evidence_auditor: EvidenceAuditor | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        pipeline_span = (
            trace_recorder.span(
                "pipeline.run",
                run_id=run_id,
                session_id=transcript.session_id,
                strategy=strategy_name,
                task=task,
            )
            if trace_recorder
            else nullcontext()
        )
        with pipeline_span:
            strategy = build_memory_strategy(strategy_name)
            initialize_span = (
                trace_recorder.span("memory.initialize", strategy=strategy.name)
                if trace_recorder
                else nullcontext()
            )
            with initialize_span:
                strategy.initialize(transcript.session_id)

            update_span = (
                trace_recorder.span(
                    "memory.update",
                    strategy=strategy.name,
                    segment_count=len(transcript.segments),
                )
                if trace_recorder
                else nullcontext()
            )
            with update_span:
                for segment in transcript.segments:
                    strategy.update([segment])

            compile_span = (
                trace_recorder.span(
                    "memory.compile_context",
                    strategy=strategy.name,
                    task=task,
                    max_input_tokens=(
                        context_budget.max_input_tokens if context_budget else None
                    ),
                )
                if trace_recorder
                else nullcontext()
            )
            with compile_span:
                context = strategy.compile_context(
                    task,
                    budget=context_budget,
                    token_counter=token_counter,
                )
            memory_completed = time.perf_counter()

            generation_span = (
                trace_recorder.span(
                    "note.generate",
                    generator=self.note_generator.name,
                    context_characters=len(context.context_text),
                )
                if trace_recorder
                else nullcontext()
            )
            with generation_span:
                note = self.note_generator.generate(context)
            completed = time.perf_counter()
            generator_metadata = self.note_generator.run_metadata()
            generation_metrics = metrics_from_generator_metadata(generator_metadata)
            memory_snapshot = strategy.snapshot()
            audit = None
            if evidence_auditor is not None:
                audit_span = (
                    trace_recorder.span("quality.audit")
                    if trace_recorder
                    else nullcontext()
                )
                with audit_span:
                    audit = evidence_auditor.audit(
                        transcript,
                        context,
                        note,
                        memory_snapshot,
                    )

            result = {
                "run_id": run_id,
                "trace_id": trace_recorder.trace_id if trace_recorder else None,
                "session_id": transcript.session_id,
                "strategy": strategy.name,
                "task": task,
                "run_metadata": dict(run_metadata or {}),
                "transcript_metadata": transcript.metadata,
                "context": context.to_dict(),
                "memory_snapshot": memory_snapshot,
                "note_generator": {
                    "name": self.note_generator.name,
                    "version": self.note_generator.version,
                    **generator_metadata,
                },
                "clinical_note": note.to_dict(),
                "audit": audit.to_dict() if audit else None,
                "metrics": {
                    "transcript_segments": len(transcript.segments),
                    "context_characters": len(context.context_text),
                    "context_tokens": context.token_accounting.get("used_context_tokens"),
                    "context_token_budget": context.token_accounting.get(
                        "available_context_tokens"
                    ),
                    "context_tokens_remaining": context.token_accounting.get(
                        "remaining_context_tokens"
                    ),
                    "context_truncated": context.token_accounting.get("truncated", False),
                    "audit_passed": audit.passed if audit else None,
                    "evidence_precision": (
                        audit.metrics["evidence_precision"] if audit else None
                    ),
                    "claim_coverage": audit.metrics["claim_coverage"] if audit else None,
                    "audit_error_count": audit.metrics["error_count"] if audit else None,
                    "audit_warning_count": audit.metrics["warning_count"] if audit else None,
                    **generation_metrics,
                    "memory_build_ms": round((memory_completed - started) * 1000, 3),
                    "note_generation_ms": round((completed - memory_completed) * 1000, 3),
                    "total_ms": round((completed - started) * 1000, 3),
                },
            }
            storage_span = (
                trace_recorder.span("storage.write_run", run_id=run_id)
                if trace_recorder
                else nullcontext()
            )
            with storage_span:
                self.store.write_run(transcript.session_id, run_id, result)
        return result
