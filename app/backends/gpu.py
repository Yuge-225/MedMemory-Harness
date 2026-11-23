from __future__ import annotations

import threading
import time
import json
import urllib.request
from collections.abc import Callable
from typing import Any


_USER_AGENT = "MedMemory-vLLM-Benchmark/1"


class GPUMemorySampler:
    """Optional local NVML sampler; remote vLLM servers require external monitoring."""

    def __init__(self, device_index: int = 0, interval_seconds: float = 0.05):
        self.device_index = device_index
        self.interval_seconds = interval_seconds
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._samples: list[dict[str, float]] = []
        self._error: str | None = None

    def __enter__(self) -> "GPUMemorySampler":
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return self
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        if hasattr(self, "_pynvml"):
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            try:
                memory = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                utilization = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                self._samples.append(
                    {
                        "used_bytes": float(memory.used),
                        "total_bytes": float(memory.total),
                        "gpu_utilization_percent": float(utilization.gpu),
                        "memory_utilization_percent": float(utilization.memory),
                    }
                )
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                return
            self._stop.wait(self.interval_seconds)

    def result(self) -> dict[str, Any]:
        if not self._samples:
            return {
                "available": False,
                "device_index": self.device_index,
                "error": self._error or "No NVML samples were collected",
            }
        return {
            "available": True,
            "device_index": self.device_index,
            "samples": len(self._samples),
            "peak_used_bytes": int(max(item["used_bytes"] for item in self._samples)),
            "peak_gpu_utilization_percent": max(
                item["gpu_utilization_percent"] for item in self._samples
            ),
            "peak_memory_utilization_percent": max(
                item["memory_utilization_percent"] for item in self._samples
            ),
            "total_bytes": int(max(item["total_bytes"] for item in self._samples)),
            "error": self._error,
        }


class RemoteGPUTelemetrySampler:
    """Polls a GPU telemetry sidecar and keeps request-aligned samples."""

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        interval_seconds: float = 0.1,
        timeout_seconds: float = 2.0,
        fetcher: Callable[[], dict[str, Any]] | None = None,
    ):
        if interval_seconds <= 0:
            raise ValueError("GPU telemetry interval must be positive")
        self.url = url
        self.token = token
        self.interval_seconds = interval_seconds
        self.timeout_seconds = timeout_seconds
        self._fetcher = fetcher or self._fetch
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._samples: list[dict[str, Any]] = []
        self._error: str | None = None

    def __enter__(self) -> "RemoteGPUTelemetrySampler":
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))

    def _fetch(self) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.url, headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.load(response)

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._fetcher()
                client_ns = time.time_ns()
                for gpu in payload.get("gpus", []):
                    used_mib = float(gpu["memory_used_mib"])
                    total_mib = float(gpu["memory_total_mib"])
                    self._samples.append(
                        {
                            "client_captured_at_unix_ns": client_ns,
                            "server_captured_at_unix_ns": payload.get(
                                "captured_at_unix_ns"
                            ),
                            "device_index": int(gpu.get("index", 0)),
                            "device_uuid": gpu.get("uuid"),
                            "used_bytes": used_mib * 1024 * 1024,
                            "total_bytes": total_mib * 1024 * 1024,
                            "gpu_utilization_percent": float(
                                gpu["gpu_utilization_percent"]
                            ),
                            "memory_utilization_percent": float(
                                gpu["memory_utilization_percent"]
                            ),
                            "power_draw_watts": float(gpu["power_draw_watts"]),
                            "temperature_celsius": float(gpu["temperature_celsius"]),
                        }
                    )
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.interval_seconds)

    def result(self) -> dict[str, Any]:
        if not self._samples:
            return {
                "available": False,
                "source": "remote_http_sidecar",
                "samples": 0,
                "error": self._error or "No remote GPU samples were collected",
            }
        gpu_values = [item["gpu_utilization_percent"] for item in self._samples]
        return {
            "available": True,
            "source": "remote_http_sidecar",
            "samples": len(self._samples),
            "sampling_interval_seconds": self.interval_seconds,
            "peak_used_bytes": int(max(item["used_bytes"] for item in self._samples)),
            "peak_gpu_utilization_percent": max(gpu_values),
            "mean_gpu_utilization_percent": sum(gpu_values) / len(gpu_values),
            "peak_memory_utilization_percent": max(
                item["memory_utilization_percent"] for item in self._samples
            ),
            "peak_power_draw_watts": max(
                item["power_draw_watts"] for item in self._samples
            ),
            "peak_temperature_celsius": max(
                item["temperature_celsius"] for item in self._samples
            ),
            "total_bytes": int(max(item["total_bytes"] for item in self._samples)),
            "timeline": list(self._samples),
            "error": self._error,
        }
