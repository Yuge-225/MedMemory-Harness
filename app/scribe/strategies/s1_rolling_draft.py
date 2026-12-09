"""S1: the draft is the memory.

Each update sends the previous draft plus only the new segments (and a few
earlier segments so that answers make sense without their questions). The
model returns the whole updated note. Anything the draft did not keep is not
seen again.
"""

from __future__ import annotations

import json

from ..llm import LLMRequest
from ..note import NOTE_SCHEMA
from ..prompts import rolling_draft_messages
from .base import ScribeStrategy, TickInput, TickOutput, call_for_note


class S1RollingDraft(ScribeStrategy):
    name = "s1_rolling"
    live = True

    def __init__(self, max_tokens: int | None = 2048, earlier_segments: int = 4) -> None:
        self.max_tokens = max_tokens
        self.earlier_segments = earlier_segments

    def run_tick(self, tick: TickInput) -> TickOutput:
        seen_before = len(tick.log) - len(tick.new_segments)
        earlier = tick.log.segments[max(0, seen_before - self.earlier_segments) : seen_before]
        request = LLMRequest(
            purpose="note.rolling",
            messages=rolling_draft_messages(
                json.dumps(tick.draft.to_dict(), ensure_ascii=False),
                tick.log.render(earlier),
                tick.log.render(tick.new_segments),
            ),
            json_schema=NOTE_SCHEMA,
            schema_name="soap_note",
            max_tokens=self.max_tokens,
        )
        draft, record = call_for_note(tick.llm, request)
        return TickOutput(
            draft=draft,
            llm_calls=[record],
            details={"context_segments": len(earlier) + len(tick.new_segments)},
        )
