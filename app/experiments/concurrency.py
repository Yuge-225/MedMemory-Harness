from __future__ import annotations

import json
import random
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import PROJECT_ROOT
from ..harness.manifest import (
    canonical_json_hash,
    environment_snapshot,
    file_sha256,
    utc_now,
    write_json_atomic,
)


RequestExecutor = Callable[["LoadRequest"], dict[str, Any]]


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


@dataclass(frozen=True, slots=True)
class LoadCondition:
    condition_id: str
    label: str
    strategy: str
    concurrency: int
    max_input_tokens: int
    deployment: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LoadRequest:
    request_id: str
    condition: LoadCondition
    phase: str
    round_index: int
    worker_index: int


@dataclass(frozen=True, slots=True)
class ConcurrencyPlan:
    name: str
    base_config_path: Path
    case_id: str | None
    output_dir: Path
    warmup_rounds: int
    measured_rounds: int
    random_seed: int
    randomize_condition_order: bool
    conditions: tuple[LoadCondition, ...]
    raw_config: dict[str, Any]

    @classmethod
    def from_file(cls, path: Path) -> "ConcurrencyPlan":
        path = path.resolve()
        value = json.loads(path.read_text(encoding="utf-8"))
        base_config_path = (path.parent / str(value["base_benchmark_config"])).resolve()
        if not base_config_path.is_file():
            raise FileNotFoundError(base_config_path)
        output_value = Path(str(value.get("output_dir", "../results/concurrency")))
        output_dir = output_value if output_value.is_absolute() else (path.parent / output_value).resolve()
        conditions: list[LoadCondition] = []
        seen: set[str] = set()
        for item in value.get("conditions", []):
            condition_id = str(item.get("id", "")).strip()
            if not condition_id or condition_id in seen:
                raise ValueError("Concurrency condition IDs must be non-empty and unique")
            concurrency = int(item.get("concurrency", 0))
            max_input_tokens = int(item.get("max_input_tokens", 0))
            if concurrency < 1 or max_input_tokens < 1:
                raise ValueError("concurrency and max_input_tokens must be at least 1")
            seen.add(condition_id)
            conditions.append(
                LoadCondition(
                    condition_id=condition_id,
                    label=str(item.get("label", condition_id)),
                    strategy=str(item["strategy"]),
                    concurrency=concurrency,
                    max_input_tokens=max_input_tokens,
                    deployment=dict(item.get("deployment", {})),
                )
            )
        if not conditions:
            raise ValueError("Concurrency plan requires at least one condition")
        warmups = int(value.get("warmup_rounds", 1))
        measured = int(value.get("measured_rounds", 5))
        if warmups < 0 or measured < 1:
            raise ValueError("warmup_rounds must be >= 0 and measured_rounds >= 1")
        return cls(
            name=str(value.get("name", "concurrency-experiment")),
            base_config_path=base_config_path,
            case_id=(str(value["case_id"]) if value.get("case_id") else None),
            output_dir=output_dir,
            warmup_rounds=warmups,
            measured_rounds=measured,
            random_seed=int(value.get("random_seed", 6950)),
            randomize_condition_order=bool(value.get("randomize_condition_order", True)),
            conditions=tuple(conditions),
            raw_config=dict(value),
        )

    def ordered_conditions(self) -> list[LoadCondition]:
        conditions = list(self.conditions)
        if self.randomize_condition_order:
            random.Random(self.random_seed).shuffle(conditions)
        return conditions


class ConcurrentLoadRunner:
    """Run synchronized request waves while isolating individual failures."""

    def __init__(
        self,
        plan: ConcurrencyPlan,
        executor: RequestExecutor,
        *,
        wave_sampler_factory: Callable[[], Any] | None = None,
    ):
        self.plan = plan
        self.executor = executor
        self.wave_sampler_factory = wave_sampler_factory

    def run(self) -> dict[str, Any]:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suite_id = f"concurrency_{timestamp}_{uuid.uuid4().hex[:6]}"
        suite_dir = self.plan.output_dir / suite_id
        suite_dir.mkdir(parents=True, exist_ok=False)
        requests_path = suite_dir / "requests.jsonl"
        waves_path = suite_dir / "waves.jsonl"
        manifest_path = suite_dir / "suite_manifest.json"
        conditions = self.plan.ordered_conditions()
        manifest: dict[str, Any] = {
            "schema_version": "1",
            "suite_id": suite_id,
            "name": self.plan.name,
            "status": "running",
            "started_at": utc_now(),
            "base_config_path": str(self.plan.base_config_path),
            "base_config_sha256": file_sha256(self.plan.base_config_path),
            "case_id": self.plan.case_id,
            "plan": self.plan.raw_config,
            "plan_hash": canonical_json_hash(self.plan.raw_config),
            "environment": environment_snapshot(PROJECT_ROOT),
            "condition_order": [condition.condition_id for condition in conditions],
            "requests_file": str(requests_path),
            "waves_file": str(waves_path),
            "request_count": 0,
            "failed_requests": 0,
        }
        write_json_atomic(manifest_path, manifest)
        with requests_path.open("a", encoding="utf-8") as request_stream, waves_path.open(
            "a", encoding="utf-8"
        ) as wave_stream:
            for condition in conditions:
                for phase, rounds in (
                    ("warmup", self.plan.warmup_rounds),
                    ("measured", self.plan.measured_rounds),
                ):
                    for round_index in range(rounds):
                        records, wave = self._run_wave(condition, phase, round_index)
                        for record in records:
                            request_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        request_stream.flush()
                        wave_stream.write(json.dumps(wave, ensure_ascii=False) + "\n")
                        wave_stream.flush()
                        manifest["request_count"] += len(records)
                        manifest["failed_requests"] += sum(
                            record["status"] == "failed" for record in records
                        )
                        write_json_atomic(manifest_path, manifest)
        manifest["status"] = (
            "completed_with_errors" if manifest["failed_requests"] else "completed"
        )
        manifest["finished_at"] = utc_now()
        write_json_atomic(manifest_path, manifest)
        return manifest

    def _run_wave(
        self, condition: LoadCondition, phase: str, round_index: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        barrier = threading.Barrier(condition.concurrency)
        requests = [
            LoadRequest(
                request_id=f"req_{uuid.uuid4().hex[:12]}",
                condition=condition,
                phase=phase,
                round_index=round_index,
                worker_index=worker_index,
            )
            for worker_index in range(condition.concurrency)
        ]
        wave_started = time.perf_counter()

        def execute(request: LoadRequest) -> dict[str, Any]:
            started = time.perf_counter()
            started_at = utc_now()
            try:
                barrier.wait(timeout=30)
                started = time.perf_counter()
                started_at = utc_now()
                result = self.executor(request)
                status = "completed"
                error = None
            except Exception as exc:
                result = {
                    "metrics": dict(getattr(exc, "metrics", {})),
                    "generation_metadata": dict(
                        getattr(exc, "generation_metadata", {})
                    ),
                }
                status = "failed"
                error = {"type": type(exc).__name__, "message": str(exc)}
            completed = time.perf_counter()
            return {
                "request_id": request.request_id,
                "condition_id": condition.condition_id,
                "condition_label": condition.label,
                "strategy": condition.strategy,
                "concurrency": condition.concurrency,
                "max_input_tokens": condition.max_input_tokens,
                "deployment": condition.deployment,
                "phase": phase,
                "round_index": round_index,
                "worker_index": request.worker_index,
                "status": status,
                "started_at": started_at,
                "completed_at": utc_now(),
                "client_elapsed_ms": round((completed - started) * 1000, 3),
                "metrics": dict(result.get("metrics", {})),
                "audit": result.get("audit"),
                "generation_metadata": result.get("generation_metadata"),
                "error": error,
            }

        sampler = (
            self.wave_sampler_factory()
            if self.wave_sampler_factory is not None
            else _NoWaveSampler()
        )
        with sampler as active_sampler:
            with ThreadPoolExecutor(max_workers=condition.concurrency) as pool:
                futures = [pool.submit(execute, request) for request in requests]
                records = [future.result() for future in as_completed(futures)]
        wave_elapsed = time.perf_counter() - wave_started
        completed = [record for record in records if record["status"] == "completed"]
        latencies = [float(record["client_elapsed_ms"]) for record in completed]
        wave = {
            "condition_id": condition.condition_id,
            "strategy": condition.strategy,
            "concurrency": condition.concurrency,
            "phase": phase,
            "round_index": round_index,
            "requests": len(records),
            "completed": len(completed),
            "failed": len(records) - len(completed),
            "makespan_ms": round(wave_elapsed * 1000, 3),
            "throughput_requests_per_second": (
                len(completed) / wave_elapsed if wave_elapsed > 0 else None
            ),
            "client_elapsed_ms_p50": _percentile(latencies, 0.50),
            "client_elapsed_ms_p95": _percentile(latencies, 0.95),
            "client_elapsed_ms_p99": _percentile(latencies, 0.99),
            "client_elapsed_ms_mean": statistics.fmean(latencies) if latencies else None,
            "gpu": active_sampler.result(),
        }
        return sorted(records, key=lambda item: item["worker_index"]), wave


class _NoWaveSampler:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def result(self) -> dict[str, Any]:
        return {"available": False, "error": "Wave-level GPU sampling is disabled"}
