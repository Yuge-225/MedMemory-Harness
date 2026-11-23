from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    asr_provider: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    note_provider: str
    note_model: str
    note_reasoning_effort: str
    openai_api_key: str | None
    vllm_base_url: str = "http://127.0.0.1:8001/v1"
    vllm_api_key: str = "EMPTY"
    vllm_metrics_url: str = "http://127.0.0.1:8001/metrics"
    vllm_timeout_seconds: float = 120.0
    vllm_enable_gpu_sampling: bool = False
    vllm_gpu_device_index: int = 0
    vllm_gpu_telemetry_url: str | None = None
    vllm_gpu_telemetry_token: str | None = None
    vllm_gpu_telemetry_interval_seconds: float = 0.1


def load_settings() -> Settings:
    data_dir = Path(os.getenv("MEDMEMORY_DATA_DIR", PROJECT_ROOT / "data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        asr_provider=os.getenv("MEDMEMORY_ASR_PROVIDER", "unavailable"),
        whisper_model=os.getenv("MEDMEMORY_WHISPER_MODEL", "small.en"),
        whisper_device=os.getenv("MEDMEMORY_WHISPER_DEVICE", "cpu"),
        whisper_compute_type=os.getenv("MEDMEMORY_WHISPER_COMPUTE_TYPE", "int8"),
        note_provider=os.getenv("MEDMEMORY_NOTE_PROVIDER", "auto"),
        note_model=os.getenv("MEDMEMORY_NOTE_MODEL", "gpt-5.6-terra"),
        note_reasoning_effort=os.getenv("MEDMEMORY_NOTE_REASONING_EFFORT", "low"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        vllm_base_url=os.getenv("MEDMEMORY_VLLM_BASE_URL", "http://127.0.0.1:8001/v1"),
        vllm_api_key=os.getenv("MEDMEMORY_VLLM_API_KEY", "EMPTY"),
        vllm_metrics_url=os.getenv(
            "MEDMEMORY_VLLM_METRICS_URL", "http://127.0.0.1:8001/metrics"
        ),
        vllm_timeout_seconds=float(os.getenv("MEDMEMORY_VLLM_TIMEOUT_SECONDS", "120")),
        vllm_enable_gpu_sampling=os.getenv(
            "MEDMEMORY_VLLM_ENABLE_GPU_SAMPLING", "false"
        ).lower()
        in {"1", "true", "yes"},
        vllm_gpu_device_index=int(os.getenv("MEDMEMORY_VLLM_GPU_DEVICE_INDEX", "0")),
        vllm_gpu_telemetry_url=(
            os.getenv("MEDMEMORY_GPU_TELEMETRY_URL") or None
        ),
        vllm_gpu_telemetry_token=(
            os.getenv("MEDMEMORY_GPU_TELEMETRY_TOKEN") or None
        ),
        vllm_gpu_telemetry_interval_seconds=float(
            os.getenv("MEDMEMORY_GPU_TELEMETRY_INTERVAL_SECONDS", "0.1")
        ),
    )
