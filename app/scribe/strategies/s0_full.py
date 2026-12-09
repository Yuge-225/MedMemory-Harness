"""S0: rewrite the whole note from the full transcript at every update.

S0-post is the industry baseline: nothing happens during the visit and the
note is written once from the full transcript after the last segment.
"""

from __future__ import annotations

from ..llm import LLMRequest
from ..note import NOTE_SCHEMA
from ..prompts import full_transcript_messages
from .base import ScribeStrategy, TickInput, TickOutput, call_for_note


class S0FullRegenerate(ScribeStrategy):
    name = "s0_full"
    live = True

    def __init__(self, max_tokens: int | None = 2048) -> None:
        self.max_tokens = max_tokens

    def run_tick(self, tick: TickInput) -> TickOutput:
        request = LLMRequest(
            purpose="note.full",
            messages=full_transcript_messages(tick.log.render()),
            json_schema=NOTE_SCHEMA,
            schema_name="soap_note",
            max_tokens=self.max_tokens,
        )
        draft, record = call_for_note(tick.llm, request)
        return TickOutput(
            draft=draft,
            llm_calls=[record],
            details={"context_segments": len(tick.log)},
        )


class S0PostVisit(S0FullRegenerate):
    name = "s0_post"
    live = False
