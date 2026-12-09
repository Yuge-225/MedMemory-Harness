"""When the engine updates the draft during a visit.

Every strategy uses the same rule so that only memory management differs.
The rule combines three public patterns: debounce on a speech pause
(LangMem), a maximum interval, and an explicit end-of-visit update.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from ..domain import CanonicalTranscript, TranscriptSegment


@dataclass(frozen=True, slots=True)
class TriggerConfig:
    pause_seconds: float = 2.0
    min_new_segments: int = 3
    max_interval_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.pause_seconds <= 0:
            raise ValueError("pause_seconds must be positive")
        if self.min_new_segments < 1:
            raise ValueError("min_new_segments must be at least 1")
        if self.max_interval_seconds <= 0:
            raise ValueError("max_interval_seconds must be positive")

    @classmethod
    def from_dict(cls, value: dict | None) -> "TriggerConfig":
        return cls(**dict(value or {}))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PlannedTick:
    index: int
    reason: str  # "pause" | "interval" | "final"
    fire_time_s: float  # virtual visit time at which the update starts
    segment_count: int  # segments visible to this tick (a prefix of the transcript)


def plan_ticks(
    segments: list[TranscriptSegment],
    config: TriggerConfig,
    *,
    live: bool = True,
) -> list[PlannedTick]:
    """Turn a timestamped transcript into the list of updates the engine runs.

    A segment becomes visible when it ends. A pause is only known once it has
    lasted ``pause_seconds``, so a pause tick fires at ``end + pause_seconds``.
    The last tick is always "final" at the end of the last segment, unless the
    previous tick already covered every segment.
    """
    if not segments:
        return []
    ticks: list[PlannedTick] = []
    last_fire = min(segment.start for segment in segments)
    pending = 0
    for position, segment in enumerate(segments):
        pending += 1
        is_last = position == len(segments) - 1
        if not live or is_last:
            continue
        gap = segments[position + 1].start - segment.end
        reason: str | None = None
        fire_time = segment.end
        if pending >= config.min_new_segments and gap >= config.pause_seconds:
            reason = "pause"
            fire_time = segment.end + config.pause_seconds
        elif segment.end - last_fire >= config.max_interval_seconds:
            reason = "interval"
        if reason:
            ticks.append(PlannedTick(len(ticks), reason, round(fire_time, 3), position + 1))
            last_fire = fire_time
            pending = 0
    if pending:
        ticks.append(
            PlannedTick(len(ticks), "final", round(segments[-1].end, 3), len(segments))
        )
    return ticks


def has_timestamps(transcript: CanonicalTranscript) -> bool:
    return any(segment.end > 0 for segment in transcript.segments)


def ensure_timestamps(
    transcript: CanonicalTranscript,
    *,
    words_per_second: float = 2.5,
    turn_gap_seconds: float = 0.4,
    min_segment_seconds: float = 0.5,
) -> CanonicalTranscript:
    """Estimate speech timing for transcripts without timestamps (ACI-Bench)."""
    if has_timestamps(transcript):
        return transcript
    clock = 0.0
    timed = []
    for segment in transcript.segments:
        duration = max(len(segment.text.split()) / words_per_second, min_segment_seconds)
        timed.append(replace(segment, start=round(clock, 3), end=round(clock + duration, 3)))
        clock += duration + turn_gap_seconds
    metadata = dict(transcript.metadata)
    metadata["timing"] = {
        "source": "estimated",
        "words_per_second": words_per_second,
        "turn_gap_seconds": turn_gap_seconds,
    }
    return CanonicalTranscript(
        session_id=transcript.session_id,
        source=transcript.source,
        language=transcript.language,
        duration_seconds=round(max(clock - turn_gap_seconds, 0.0), 3),
        segments=timed,
        metadata=metadata,
    )
