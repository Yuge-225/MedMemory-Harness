from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..context import ContextBudget, TokenCounter
from ..domain import ContextPackage, TranscriptSegment


class MemoryStrategy(ABC):
    name: str

    def __init__(self) -> None:
        self.session_id = ""

    def initialize(self, session_id: str) -> None:
        self.session_id = session_id
        self.reset()

    @abstractmethod
    def update(self, segments: list[TranscriptSegment]) -> None:
        raise NotImplementedError

    @abstractmethod
    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        raise NotImplementedError

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError


def render_segment(segment: TranscriptSegment) -> str:
    role = segment.speaker_role if segment.speaker_role != "unknown" else segment.speaker_id
    return (
        f"[segment_id={segment.segment_id} time={segment.start:07.2f}-{segment.end:07.2f}] "
        f"{role}: {segment.text}"
    )
