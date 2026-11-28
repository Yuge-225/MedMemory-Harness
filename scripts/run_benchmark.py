from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings
from app.generation import build_note_generator
from app.harness.benchmark import BenchmarkConfig, BenchmarkRunner
from app.storage import SessionStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a reproducible MedMemory benchmark")
    parser.add_argument("--config", required=True, type=Path, help="Path to benchmark JSON")
    return parser.parse_args()


def settings_for_config(config: BenchmarkConfig):
    settings = load_settings()
    inference = config.inference
    if inference:
        settings = replace(
            settings,
            note_provider=str(inference.get("note_provider", settings.note_provider)),
            note_model=str(inference.get("note_model", settings.note_model)),
            note_reasoning_effort=str(
                inference.get("note_reasoning_effort", settings.note_reasoning_effort)
            ),
            vllm_base_url=str(inference.get("vllm_base_url", settings.vllm_base_url)),
            vllm_api_key=str(inference.get("vllm_api_key", settings.vllm_api_key)),
            vllm_metrics_url=str(
                inference.get("vllm_metrics_url", settings.vllm_metrics_url)
            ),
            vllm_timeout_seconds=float(
                inference.get("vllm_timeout_seconds", settings.vllm_timeout_seconds)
            ),
            vllm_enable_gpu_sampling=bool(
                inference.get(
                    "vllm_enable_gpu_sampling", settings.vllm_enable_gpu_sampling
                )
            ),
            vllm_gpu_device_index=int(
                inference.get("vllm_gpu_device_index", settings.vllm_gpu_device_index)
            ),
            vllm_gpu_telemetry_url=(
                (
                    str(inference["vllm_gpu_telemetry_url"])
                    if inference.get("vllm_gpu_telemetry_url")
                    else None
                )
                if "vllm_gpu_telemetry_url" in inference
                else settings.vllm_gpu_telemetry_url
            ),
            vllm_gpu_telemetry_interval_seconds=float(
                inference.get(
                    "vllm_gpu_telemetry_interval_seconds",
                    settings.vllm_gpu_telemetry_interval_seconds,
                )
            ),
        )
    return settings


def build_generator(config: BenchmarkConfig):
    return build_note_generator(settings_for_config(config))


def build_runner(config: BenchmarkConfig) -> BenchmarkRunner:
    settings = settings_for_config(config)
    return BenchmarkRunner(SessionStore(settings.data_dir), build_note_generator(settings))


def run_config(config: BenchmarkConfig) -> dict:
    return build_runner(config).run(config)


def main() -> int:
    args = parse_args()
    config = BenchmarkConfig.from_file(args.config)
    manifest = run_config(config)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest["failed_runs"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
