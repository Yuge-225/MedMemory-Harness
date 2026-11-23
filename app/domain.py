from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class TranscriptSegment:
    segment_id: str
    start: float
    end: float
    speaker_id: str
    speaker_role: str
    text: str
    asr_confidence: float | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            segment_id=str(value["segment_id"]),
            start=float(value.get("start", 0.0)),
            end=float(value.get("end", 0.0)),
            speaker_id=str(value.get("speaker_id", "SPEAKER_UNKNOWN")),
            speaker_role=str(value.get("speaker_role", "unknown")),
            text=str(value.get("text", "")).strip(),
            asr_confidence=(
                float(value["asr_confidence"])
                if value.get("asr_confidence") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(slots=True)
class CanonicalTranscript:
    session_id: str
    source: str
    language: str
    duration_seconds: float
    segments: list[TranscriptSegment]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CanonicalTranscript":
        return cls(
            session_id=str(value["session_id"]),
            source=str(value.get("source", "unknown")),
            language=str(value.get("language", "en")),
            duration_seconds=float(value.get("duration_seconds", 0.0)),
            segments=[TranscriptSegment.from_dict(item) for item in value.get("segments", [])],
            metadata=dict(value.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "source": self.source,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "segments": [segment.to_dict() for segment in self.segments],
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ContextPackage:
    session_id: str
    strategy: str
    task: str
    context_text: str
    evidence_segments: list[str]
    structured_facts: list[dict[str, Any]] = field(default_factory=list)
    token_accounting: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClinicalNote:
    subjective: str
    objective: str
    assessment: str
    plan: str
    evidence_map: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
