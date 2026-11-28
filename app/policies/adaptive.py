from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


@dataclass(frozen=True, slots=True)
class SystemSignals:
    context_tokens: int
    queue_ms: float | None = None
    kv_cache_usage: float | None = None
    gpu_utilization_percent: float | None = None
    prefix_reuse_ratio: float | None = None
    previous_quality_passed: bool | None = None
    concurrency: int = 1

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "SystemSignals":
        metrics = dict(value.get("metrics", {}))
        source = {**value, **metrics}
        queue_ms = _number(source.get("queue_ms"))
        if queue_ms is None:
            queue_seconds = _number(source.get("server_queue_seconds"))
            queue_ms = queue_seconds * 1000 if queue_seconds is not None else None
        gpu_value = _number(source.get("gpu_mean_utilization_percent"))
        if gpu_value is None:
            gpu_value = _number(source.get("gpu_utilization_percent"))
        return cls(
            context_tokens=int(source.get("context_tokens") or 0),
            queue_ms=queue_ms,
            kv_cache_usage=_number(source.get("kv_cache_usage_after")),
            gpu_utilization_percent=gpu_value,
            prefix_reuse_ratio=_number(source.get("prefix_reuse_ratio")),
            previous_quality_passed=(
                bool(source["previous_quality_passed"])
                if isinstance(source.get("previous_quality_passed"), bool)
                else None
            ),
            concurrency=int(source.get("concurrency") or 1),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdaptivePolicyConfig:
    normal_budget: int = 7168
    pressure_budget: int = 4096
    critical_budget: int = 2048
    long_context_tokens: int = 4096
    pressure_queue_ms: float = 300.0
    critical_queue_ms: float = 1000.0
    recovery_queue_ms: float = 150.0
    pressure_kv_usage: float = 0.75
    critical_kv_usage: float = 0.90
    recovery_kv_usage: float = 0.55
    pressure_gpu_percent: float = 90.0
    recovery_gpu_percent: float = 70.0
    stable_prefix_min_reuse: float = 0.65

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "AdaptivePolicyConfig":
        return cls(**dict(value or {}))

    def __post_init__(self) -> None:
        if not 0 < self.critical_budget <= self.pressure_budget <= self.normal_budget:
            raise ValueError("Budgets must satisfy 0 < critical <= pressure <= normal")
        for name, value in (
            ("pressure_kv_usage", self.pressure_kv_usage),
            ("critical_kv_usage", self.critical_kv_usage),
            ("recovery_kv_usage", self.recovery_kv_usage),
            ("stable_prefix_min_reuse", self.stable_prefix_min_reuse),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    state: str
    strategy: str
    max_input_tokens: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["reasons"] = list(self.reasons)
        return value


class LatencyAwarePolicy:
    """Transparent stateful policy with hysteresis to avoid rapid oscillation."""

    def __init__(self, config: AdaptivePolicyConfig | None = None):
        self.config = config or AdaptivePolicyConfig()
        self.state = "normal"

    def decide(self, signals: SystemSignals) -> PolicyDecision:
        config = self.config
        critical_reasons = []
        pressure_reasons = []
        if signals.queue_ms is not None:
            if signals.queue_ms >= config.critical_queue_ms:
                critical_reasons.append("critical_queue")
            elif signals.queue_ms >= config.pressure_queue_ms:
                pressure_reasons.append("high_queue")
        if signals.kv_cache_usage is not None:
            if signals.kv_cache_usage >= config.critical_kv_usage:
                critical_reasons.append("critical_kv_cache")
            elif signals.kv_cache_usage >= config.pressure_kv_usage:
                pressure_reasons.append("high_kv_cache")
        if (
            signals.gpu_utilization_percent is not None
            and signals.gpu_utilization_percent >= config.pressure_gpu_percent
        ):
            pressure_reasons.append("high_gpu_utilization")

        recovered = (
            (signals.queue_ms is None or signals.queue_ms < config.recovery_queue_ms)
            and (
                signals.kv_cache_usage is None
                or signals.kv_cache_usage < config.recovery_kv_usage
            )
            and (
                signals.gpu_utilization_percent is None
                or signals.gpu_utilization_percent < config.recovery_gpu_percent
            )
        )
        if critical_reasons:
            self.state = "critical"
        elif pressure_reasons:
            self.state = "pressure"
        elif self.state != "normal" and not recovered:
            pressure_reasons.append("hysteresis_hold")
            self.state = "pressure"
        else:
            self.state = "normal"

        if self.state == "critical":
            return PolicyDecision(
                "critical",
                "correction_aware_structured",
                config.critical_budget,
                tuple(critical_reasons),
            )
        if self.state == "pressure":
            return PolicyDecision(
                "pressure",
                "correction_aware_structured",
                config.pressure_budget,
                tuple(pressure_reasons),
            )
        if signals.previous_quality_passed is False:
            return PolicyDecision(
                "normal",
                "full_transcript",
                config.normal_budget,
                ("quality_recovery",),
            )
        if (
            signals.context_tokens >= config.long_context_tokens
            and signals.prefix_reuse_ratio is not None
            and signals.prefix_reuse_ratio >= config.stable_prefix_min_reuse
        ):
            return PolicyDecision(
                "normal",
                "stable_prefix_ledger",
                config.normal_budget,
                ("long_context", "high_prefix_reuse"),
            )
        if signals.context_tokens >= config.long_context_tokens:
            return PolicyDecision(
                "normal",
                "correction_aware_structured",
                config.normal_budget,
                ("long_context", "low_or_unknown_prefix_reuse"),
            )
        return PolicyDecision(
            "normal",
            "full_transcript",
            config.normal_budget,
            ("short_context", "low_system_pressure"),
        )
