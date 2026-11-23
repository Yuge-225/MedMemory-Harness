from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class TraceSpan:
    span_id: str
    parent_span_id: str | None
    name: str
    started_at: str
    duration_ms: float
    status: str
    attributes: dict[str, Any] = field(default_factory=dict)
    error: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TraceRecorder:
    """Records nested, monotonic-timed spans for one pipeline execution."""

    schema_version = "1"

    def __init__(self, trace_id: str | None = None, attributes: dict[str, Any] | None = None):
        self.trace_id = trace_id or f"trace_{uuid.uuid4().hex[:16]}"
        self.started_at = utc_now()
        self.attributes = dict(attributes or {})
        self.spans: list[TraceSpan] = []
        self._stack: list[str] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[None]:
        span_id = f"span_{uuid.uuid4().hex[:12]}"
        parent_span_id = self._stack[-1] if self._stack else None
        started_at = utc_now()
        started_ns = time.perf_counter_ns()
        status = "ok"
        error: dict[str, str] | None = None
        self._stack.append(span_id)
        try:
            yield
        except Exception as exc:
            status = "error"
            error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
            popped = self._stack.pop()
            if popped != span_id:
                raise RuntimeError("Trace span stack is inconsistent")
            self.spans.append(
                TraceSpan(
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    name=name,
                    started_at=started_at,
                    duration_ms=round(duration_ms, 3),
                    status=status,
                    attributes=dict(attributes),
                    error=error,
                )
            )

    def to_dict(self) -> dict[str, Any]:
        if self._stack:
            raise RuntimeError("Cannot serialize a trace while spans are still active")
        return {
            "schema_version": self.schema_version,
            "trace_id": self.trace_id,
            "started_at": self.started_at,
            "attributes": self.attributes,
            "spans": [span.to_dict() for span in self.spans],
        }
