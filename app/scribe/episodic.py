"""Append-only episodic memory: every transcript segment the engine has seen."""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..domain import TranscriptSegment


def render_segment_line(segment: TranscriptSegment) -> str:
    """One stable line per segment. The format never changes once rendered,
    so a transcript rendered at tick N is a prefix of the one at tick N+1."""
    return f"[{segment.segment_id}] {segment.speaker_role}: {segment.text}"


_WORD = re.compile(r"[a-z0-9]+")


class EpisodicLog:
    def __init__(self) -> None:
        self._segments: list[TranscriptSegment] = []
        self._by_id: dict[str, TranscriptSegment] = {}

    def append(self, segments: Iterable[TranscriptSegment]) -> None:
        for segment in segments:
            if segment.segment_id in self._by_id:
                raise ValueError(f"Duplicate segment ID {segment.segment_id}")
            self._segments.append(segment)
            self._by_id[segment.segment_id] = segment

    def __len__(self) -> int:
        return len(self._segments)

    @property
    def segments(self) -> list[TranscriptSegment]:
        return list(self._segments)

    def since(self, index: int) -> list[TranscriptSegment]:
        return list(self._segments[index:])

    def get(self, segment_id: str) -> TranscriptSegment | None:
        return self._by_id.get(segment_id)

    def contains(self, segment_id: str) -> bool:
        return segment_id in self._by_id

    def render(self, segments: Iterable[TranscriptSegment] | None = None) -> str:
        items = self._segments if segments is None else segments
        return "\n".join(render_segment_line(item) for item in items)

    def search(self, query: str, limit: int = 5) -> list[TranscriptSegment]:
        """Keyword overlap search. Ties keep transcript order."""
        terms = set(_WORD.findall(query.lower()))
        if not terms:
            return []
        scored = []
        for index, segment in enumerate(self._segments):
            overlap = len(terms & set(_WORD.findall(segment.text.lower())))
            if overlap:
                scored.append((-overlap, index, segment))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in scored[:limit]]
