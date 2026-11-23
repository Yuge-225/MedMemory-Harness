from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterator

from ..domain import CanonicalTranscript, TranscriptSegment


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    mode: str = "all_at_once"
    batch_size: int = 1
    window_seconds: float = 5.0

    @classmethod
    def from_dict(cls, value: dict | None) -> "ReplayConfig":
        value = dict(value or {})
        config = cls(
            mode=str(value.get("mode", "all_at_once")),
            batch_size=int(value.get("batch_size", 1)),
            window_seconds=float(value.get("window_seconds", 5.0)),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.mode not in {"all_at_once", "segment_batches", "time_windows"}:
            raise ValueError(
                "Replay mode must be all_at_once, segment_batches, or time_windows"
            )
        if self.batch_size < 1:
            raise ValueError("Replay batch_size must be at least 1")
        if self.window_seconds <= 0:
            raise ValueError("Replay window_seconds must be greater than 0")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    batch_index: int
    virtual_start_seconds: float
    virtual_end_seconds: float
    segments: tuple[TranscriptSegment, ...]


class TranscriptReplayer:
    """Converts a completed transcript into deterministic virtual-time batches."""

    def __init__(self, config: ReplayConfig):
        config.validate()
        self.config = config

    def iter_batches(self, transcript: CanonicalTranscript) -> Iterator[ReplayBatch]:
        segments = transcript.segments
        if not segments:
            return
        if self.config.mode == "all_at_once":
            yield ReplayBatch(
                batch_index=0,
                virtual_start_seconds=0.0,
                virtual_end_seconds=max(segment.end for segment in segments),
                segments=tuple(segments),
            )
            return
        if self.config.mode == "segment_batches":
            for batch_index, start in enumerate(range(0, len(segments), self.config.batch_size)):
                items = tuple(segments[start : start + self.config.batch_size])
                yield ReplayBatch(
                    batch_index=batch_index,
                    virtual_start_seconds=min(segment.start for segment in items),
                    virtual_end_seconds=max(segment.end for segment in items),
                    segments=items,
                )
            return

        remaining = list(segments)
        window_start = 0.0
        batch_index = 0
        while remaining:
            window_end = window_start + self.config.window_seconds
            items: list[TranscriptSegment] = []
            while remaining and remaining[0].start < window_end:
                items.append(remaining.pop(0))
            if items:
                yield ReplayBatch(
                    batch_index=batch_index,
                    virtual_start_seconds=window_start,
                    virtual_end_seconds=window_end,
                    segments=tuple(items),
                )
                batch_index += 1
            window_start = window_end

    def materialize(self, transcript: CanonicalTranscript) -> tuple[CanonicalTranscript, list[ReplayBatch]]:
        batches = list(self.iter_batches(transcript))
        replayed_segments = [segment for batch in batches for segment in batch.segments]
        metadata = dict(transcript.metadata)
        metadata["replay"] = {
            **self.config.to_dict(),
            "batch_count": len(batches),
            "virtual_duration_seconds": max(
                (batch.virtual_end_seconds for batch in batches),
                default=0.0,
            ),
        }
        replayed = CanonicalTranscript(
            session_id=transcript.session_id,
            source=transcript.source,
            language=transcript.language,
            duration_seconds=transcript.duration_seconds,
            segments=replayed_segments,
            metadata=metadata,
        )
        return replayed, batches
