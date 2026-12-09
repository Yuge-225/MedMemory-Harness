"""Strategy interface: the part of each tick that differs between S0–S3."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ...domain import TranscriptSegment
from ..episodic import EpisodicLog
from ..llm import LLMCallRecord, LLMClient, LLMError, LLMRequest
from ..note import NoteDraft
from ..trigger import PlannedTick


@dataclass(slots=True)
class TickInput:
    tick: PlannedTick
    log: EpisodicLog
    new_segments: list[TranscriptSegment]
    draft: NoteDraft
    llm: LLMClient

    @property
    def is_final(self) -> bool:
        return self.tick.reason == "final"


@dataclass(slots=True)
class TickOutput:
    draft: NoteDraft
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    memory_ops: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class StrategyError(RuntimeError):
    """A tick failed; carries the model calls made before the failure."""

    def __init__(self, message: str, llm_calls: list[LLMCallRecord]) -> None:
        super().__init__(message)
        self.llm_calls = llm_calls


class ScribeStrategy(ABC):
    name: str
    live: bool = True  # False: no updates during the visit, only the final one

    def reset(self) -> None:
        """Clear per-visit state. Called once before each visit."""

    @abstractmethod
    def run_tick(self, tick: TickInput) -> TickOutput:
        raise NotImplementedError

    def snapshot(self) -> dict[str, Any]:
        """Strategy memory at the end of the visit, stored with the result."""
        return {}


def call_for_note(llm: LLMClient, request: LLMRequest) -> tuple[NoteDraft, LLMCallRecord]:
    """Run one model call that must return a full note as JSON."""
    try:
        response = llm.complete(request)
    except LLMError as exc:
        raise StrategyError(f"Model call failed: {exc}", [exc.record]) from exc
    record = response.record or LLMCallRecord(purpose=request.purpose)
    try:
        draft = NoteDraft.from_dict(response.json())
    except (ValueError, TypeError) as exc:
        record.error = f"invalid_note_json: {exc}"
        raise StrategyError(f"Model returned an invalid note: {exc}", [record]) from exc
    return draft, record
