from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT
from ..context import ContextBudget, aggregate_stability, build_token_counter, compare_prefixes
from ..domain import CanonicalTranscript
from ..evaluation import EvidenceAuditor, GuardrailConfig
from ..generation import NoteGenerator
from ..memory import build_memory_strategy
from ..pipeline import PipelineRunner, metrics_from_generator_metadata
from ..storage import SessionStore
from .manifest import (
    canonical_json_hash,
    environment_snapshot,
    file_sha256,
    utc_now,
    write_json_atomic,
)
from .trace import TraceRecorder
from .replay import ReplayConfig, TranscriptReplayer


def _slug(value: str) -> str:
    normalized = "".join(character.lower() if character.isalnum() else "_" for character in value)
    return "_".join(part for part in normalized.split("_") if part) or "case"


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    transcript_path: Path


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    name: str
    dataset_name: str
    dataset_version: str
    cases: tuple[BenchmarkCase, ...]
    strategies: tuple[str, ...]
    task: str
    repetitions: int
    output_dir: Path
    inference: dict[str, Any]
    replay: ReplayConfig
    context_budget: ContextBudget | None
    tokenizer: dict[str, Any]
    guardrails: GuardrailConfig
    raw_config: dict[str, Any]
    config_path: Path | None = None

    @classmethod
    def from_file(cls, path: Path) -> "BenchmarkConfig":
        path = path.resolve()
        value = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(value, base_dir=path.parent, config_path=path)

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        base_dir: Path,
        config_path: Path | None = None,
    ) -> "BenchmarkConfig":
        dataset = dict(value.get("dataset", {}))
        case_values = list(dataset.get("cases", []))
        strategies = tuple(str(item) for item in value.get("strategies", []))
        repetitions = int(value.get("repetitions", 1))
        if not value.get("name"):
            raise ValueError("Benchmark config requires a non-empty 'name'")
        if not case_values:
            raise ValueError("Benchmark config requires at least one dataset case")
        if not strategies:
            raise ValueError("Benchmark config requires at least one strategy")
        if repetitions < 1:
            raise ValueError("Benchmark repetitions must be at least 1")

        cases: list[BenchmarkCase] = []
        case_ids: set[str] = set()
        for item in case_values:
            case_id = str(item.get("id", "")).strip()
            if not case_id:
                raise ValueError("Every benchmark case requires a non-empty 'id'")
            if case_id in case_ids:
                raise ValueError(f"Duplicate benchmark case id: {case_id}")
            transcript_path = (base_dir / str(item["transcript"])).resolve()
            if not transcript_path.is_file():
                raise FileNotFoundError(transcript_path)
            case_ids.add(case_id)
            cases.append(BenchmarkCase(case_id=case_id, transcript_path=transcript_path))

        output_dir_value = Path(str(value.get("output_dir", "../results")))
        output_dir = (
            output_dir_value
            if output_dir_value.is_absolute()
            else (base_dir / output_dir_value).resolve()
        )
        return cls(
            name=str(value["name"]),
            dataset_name=str(dataset.get("name", "unknown")),
            dataset_version=str(dataset.get("version", "unknown")),
            cases=tuple(cases),
            strategies=strategies,
            task=str(value.get("task", "generate_soap_note")),
            repetitions=repetitions,
            output_dir=output_dir,
            inference=dict(value.get("inference", {})),
            replay=ReplayConfig.from_dict(value.get("replay")),
            context_budget=(
                ContextBudget.from_dict(value["context_budget"])
                if value.get("context_budget")
                else None
            ),
            tokenizer=dict(value.get("tokenizer", {})),
            guardrails=GuardrailConfig.from_dict(value.get("quality_guardrails")),
            raw_config=dict(value),
            config_path=config_path,
        )


class BenchmarkRunner:
    schema_version = "1"

    def __init__(self, store: SessionStore, note_generator: NoteGenerator):
        self.store = store
        self.note_generator = note_generator
        self.pipeline = PipelineRunner(store, note_generator)

    def run(self, config: BenchmarkConfig) -> dict[str, Any]:
        config_hash = canonical_json_hash(config.raw_config)
        token_counter = build_token_counter(config.tokenizer)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        experiment_id = (
            f"experiment_{_slug(config.name)}_{timestamp}_{config_hash[:8]}_"
            f"{uuid.uuid4().hex[:6]}"
        )
        experiment_dir = config.output_dir / experiment_id
        traces_dir = experiment_dir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=False)
        runs_path = experiment_dir / "runs.jsonl"
        manifest_path = experiment_dir / "manifest.json"

        manifest: dict[str, Any] = {
            "schema_version": self.schema_version,
            "experiment_id": experiment_id,
            "name": config.name,
            "status": "running",
            "started_at": utc_now(),
            "finished_at": None,
            "config": config.raw_config,
            "config_hash": config_hash,
            "config_path": str(config.config_path) if config.config_path else None,
            "dataset": {
                "name": config.dataset_name,
                "version": config.dataset_version,
                "cases": [
                    {
                        "case_id": case.case_id,
                        "transcript_path": str(case.transcript_path),
                        "sha256": file_sha256(case.transcript_path),
                    }
                    for case in config.cases
                ],
            },
            "note_generator": {
                "name": self.note_generator.name,
                "version": self.note_generator.version,
                "model": getattr(self.note_generator, "model", None),
                "reasoning_effort": getattr(self.note_generator, "reasoning_effort", None),
            },
            "environment": environment_snapshot(PROJECT_ROOT),
            "expected_runs": len(config.cases) * len(config.strategies) * config.repetitions,
            "completed_runs": 0,
            "failed_runs": 0,
            "quality_rejected_runs": 0,
            "quality_guardrails": config.guardrails.to_dict(),
            "runs_file": str(runs_path),
            "traces_dir": str(traces_dir),
        }
        write_json_atomic(manifest_path, manifest)

        try:
            evidence_auditor = (
                EvidenceAuditor(config.guardrails) if config.guardrails.enabled else None
            )
            with runs_path.open("a", encoding="utf-8") as runs_stream:
                for case in config.cases:
                    source_transcript = self._load_transcript(case)
                    transcript_hash = file_sha256(case.transcript_path)
                    for strategy in config.strategies:
                        for repetition in range(config.repetitions):
                            trace = TraceRecorder(
                                attributes={
                                    "experiment_id": experiment_id,
                                    "case_id": case.case_id,
                                    "strategy": strategy,
                                    "repetition": repetition,
                                }
                            )
                            replayer = TranscriptReplayer(config.replay)
                            transcript, replay_batches = replayer.materialize(source_transcript)
                            run_metadata = {
                                "experiment_id": experiment_id,
                                "case_id": case.case_id,
                                "dataset_name": config.dataset_name,
                                "dataset_version": config.dataset_version,
                                "transcript_sha256": transcript_hash,
                                "repetition": repetition,
                                "config_hash": config_hash,
                                "replay": {
                                    **config.replay.to_dict(),
                                    "batch_count": len(replay_batches),
                                },
                                "context_budget": (
                                    config.context_budget.to_dict()
                                    if config.context_budget
                                    else None
                                ),
                                "tokenizer": token_counter.metadata(),
                            }
                            try:
                                context_stability = self._analyze_context_evolution(
                                    strategy,
                                    config.task,
                                    replay_batches,
                                    config.context_budget,
                                    token_counter,
                                    trace,
                                )
                                run_metadata["context_stability"] = context_stability
                                result = self.pipeline.run(
                                    transcript,
                                    strategy,
                                    config.task,
                                    run_metadata=run_metadata,
                                    trace_recorder=trace,
                                    context_budget=config.context_budget,
                                    token_counter=token_counter,
                                    evidence_auditor=evidence_auditor,
                                )
                                trace_path = traces_dir / f"{result['run_id']}.json"
                                write_json_atomic(trace_path, trace.to_dict())
                                quality_rejected = bool(
                                    config.guardrails.fail_on_error
                                    and result.get("audit")
                                    and not result["audit"]["passed"]
                                )
                                summary = {
                                    "status": (
                                        "quality_rejected" if quality_rejected else "completed"
                                    ),
                                    "run_id": result["run_id"],
                                    "trace_id": trace.trace_id,
                                    "trace_path": str(trace_path),
                                    "case_id": case.case_id,
                                    "strategy": strategy,
                                    "repetition": repetition,
                                    "metrics": result["metrics"],
                                    "replay_batches": len(replay_batches),
                                    "context_stability": {
                                        key: value
                                        for key, value in context_stability.items()
                                        if key != "rounds"
                                    },
                                    "audit": result.get("audit"),
                                }
                                if quality_rejected:
                                    manifest["quality_rejected_runs"] += 1
                                else:
                                    manifest["completed_runs"] += 1
                            except Exception as exc:
                                generation_metadata = self.note_generator.run_metadata()
                                trace_path = traces_dir / f"failed_{trace.trace_id}.json"
                                write_json_atomic(trace_path, trace.to_dict())
                                summary = {
                                    "status": "failed",
                                    "trace_id": trace.trace_id,
                                    "trace_path": str(trace_path),
                                    "case_id": case.case_id,
                                    "strategy": strategy,
                                    "repetition": repetition,
                                    "metrics": metrics_from_generator_metadata(
                                        generation_metadata
                                    ),
                                    "generation_metadata": generation_metadata,
                                    "error": {
                                        "type": type(exc).__name__,
                                        "message": str(exc),
                                        "failure_class": getattr(
                                            exc, "failure_class", None
                                        ),
                                    },
                                }
                                manifest["failed_runs"] += 1
                            runs_stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
                            runs_stream.flush()
                            write_json_atomic(manifest_path, manifest)
        except BaseException:
            manifest["status"] = "interrupted"
            manifest["finished_at"] = utc_now()
            write_json_atomic(manifest_path, manifest)
            raise

        if manifest["failed_runs"]:
            manifest["status"] = "completed_with_errors"
        elif manifest["quality_rejected_runs"]:
            manifest["status"] = "completed_with_quality_rejections"
        else:
            manifest["status"] = "completed"
        manifest["finished_at"] = utc_now()
        write_json_atomic(manifest_path, manifest)
        return manifest

    @staticmethod
    def _analyze_context_evolution(
        strategy_name: str,
        task: str,
        replay_batches: list,
        context_budget: ContextBudget | None,
        token_counter,
        trace: TraceRecorder,
    ) -> dict[str, Any]:
        strategy = build_memory_strategy(strategy_name)
        strategy.initialize("context_evolution")
        previous_text = ""
        rounds: list[dict[str, Any]] = []
        for batch in replay_batches:
            with trace.span(
                "replay.emit_batch",
                batch_index=batch.batch_index,
                segment_count=len(batch.segments),
                virtual_start_seconds=batch.virtual_start_seconds,
                virtual_end_seconds=batch.virtual_end_seconds,
            ):
                strategy.update(list(batch.segments))
            with trace.span(
                "context.compile_preview",
                batch_index=batch.batch_index,
                strategy=strategy_name,
            ):
                context = strategy.compile_context(
                    task,
                    budget=context_budget,
                    token_counter=token_counter,
                )
            stability = compare_prefixes(previous_text, context.context_text, token_counter)
            rounds.append(
                {
                    "batch_index": batch.batch_index,
                    "context_tokens": context.token_accounting.get("used_context_tokens", 0),
                    "truncated": context.token_accounting.get("truncated", False),
                    "evidence_segments": list(context.evidence_segments),
                    "prefix_stability": stability.to_dict(),
                }
            )
            previous_text = context.context_text
        return aggregate_stability(rounds)

    def _load_transcript(self, case: BenchmarkCase) -> CanonicalTranscript:
        value = json.loads(case.transcript_path.read_text(encoding="utf-8"))
        transcript_hash = file_sha256(case.transcript_path)
        value["session_id"] = str(
            value.get("session_id")
            or f"benchmark_{_slug(case.case_id)}_{transcript_hash[:10]}"
        )
        metadata = dict(value.get("metadata", {}))
        metadata.update(
            {
                "benchmark_case_id": case.case_id,
                "transcript_sha256": transcript_hash,
            }
        )
        value["metadata"] = metadata
        return CanonicalTranscript.from_dict(value)
