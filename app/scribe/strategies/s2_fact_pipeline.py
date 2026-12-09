"""S2: Mem0-style fact pipeline.

Per update:
  call 1  the model reads the active facts and the new segments and returns
          memory operations (ADD / UPDATE / NEGATE / NOOP). When the new
          segments are long (a doctor dictating the exam and plan), they are
          split into chunks of whole segments and call 1 runs once per chunk,
          so one call never has to extract a whole monologue at once
  code    FactStore validates and applies them; changed facts map to sections
  call 2  only if some section changed: the model rewrites those sections
          from the active facts

If call 2 fails, the changed sections stay pending and are rewritten at the
next update, so a failure never leaves the note permanently stale.
"""

from __future__ import annotations

from ..llm import LLMCallRecord, LLMError, LLMRequest
from ..note import SECTIONS, NoteDraft, parse_sections, sections_schema
from ..facts import FactStore
from ..prompts import OPERATIONS_SCHEMA, extract_messages, section_messages
from .base import ScribeStrategy, StrategyError, TickInput, TickOutput


class S2FactPipeline(ScribeStrategy):
    name = "s2_facts"
    live = True

    def __init__(
        self,
        max_tokens: int | None = 2048,
        earlier_segments: int = 4,
        recent_segments: int = 6,
        chunk_words: int = 250,
    ) -> None:
        self.max_tokens = max_tokens
        self.earlier_segments = earlier_segments
        self.recent_segments = recent_segments
        self.chunk_words = chunk_words
        self.reset()

    def reset(self) -> None:
        self.store = FactStore()
        self.pending_sections: set[str] = set()

    def snapshot(self) -> dict:
        return self.store.snapshot()

    def run_tick(self, tick: TickInput) -> TickOutput:
        calls: list[LLMCallRecord] = []

        # Call 1: extract memory operations, one call per chunk of new segments.
        seen_before = len(tick.log) - len(tick.new_segments)
        results = []
        chunk_start = seen_before
        for chunk in self._chunks(tick.new_segments):
            earlier = tick.log.segments[max(0, chunk_start - self.earlier_segments) : chunk_start]
            chunk_start += len(chunk)
            extract = LLMRequest(
                purpose="facts.extract",
                messages=extract_messages(
                    self.store.render_active(),
                    tick.log.render(earlier),
                    tick.log.render(chunk),
                ),
                json_schema=OPERATIONS_SCHEMA,
                schema_name="memory_operations",
                max_tokens=self.max_tokens,
            )
            value = self._call_json(tick, extract, calls)
            operations = value.get("operations") if isinstance(value, dict) else None
            if not isinstance(operations, list):
                calls[-1].error = "invalid_operations_json: missing operations list"
                raise StrategyError("Model returned no operations list", calls)

            # Code: apply the operations before the next chunk reads the facts.
            for raw in operations:
                result = self.store.apply(raw if isinstance(raw, dict) else {}, tick.log,
                                          tick.tick.fire_time_s)
                results.append(result)
                if result.status == "applied" and result.section:
                    self.pending_sections.add(result.section)
        memory_ops = [result.to_dict() for result in results]

        sections = [name for name in SECTIONS if name in self.pending_sections]
        details = {
            "ops_applied": sum(r.status == "applied" for r in results),
            "ops_rejected": sum(r.status == "rejected" for r in results),
            "active_facts": len(self.store.active()),
            "extract_calls": sum(call.purpose == "facts.extract" for call in calls),
            "sections_rewritten": sections,
        }
        if not sections:
            details["note_call_skipped"] = True
            return TickOutput(tick.draft, calls, memory_ops, details)

        # Call 2: rewrite only the affected sections.
        recent = tick.log.segments[-self.recent_segments :]
        rewrite = LLMRequest(
            purpose="note.sections",
            messages=section_messages(
                self.store.render_active(sections),
                tick.log.render(recent),
                self._render_sections(tick.draft, sections),
                sections,
            ),
            json_schema=sections_schema(sections),
            schema_name="note_sections",
            max_tokens=self.max_tokens,
        )
        value = self._call_json(tick, rewrite, calls)
        try:
            updates = parse_sections(value, sections)
        except ValueError as exc:
            calls[-1].error = f"invalid_sections_json: {exc}"
            raise StrategyError(f"Model returned invalid sections: {exc}", calls) from exc
        self.pending_sections.clear()
        return TickOutput(tick.draft.with_sections(updates), calls, memory_ops, details)

    def _chunks(self, segments: list) -> list[list]:
        """Consecutive groups of whole segments of about chunk_words words each."""
        chunks: list[list] = []
        words = 0
        for segment in segments:
            size = len(segment.text.split())
            if chunks and words + size <= self.chunk_words:
                chunks[-1].append(segment)
                words += size
            else:
                chunks.append([segment])
                words = size
        return chunks or [[]]

    @staticmethod
    def _call_json(tick: TickInput, request: LLMRequest, calls: list[LLMCallRecord]):
        try:
            response = tick.llm.complete(request)
        except LLMError as exc:
            calls.append(exc.record)
            raise StrategyError(f"{request.purpose} failed: {exc}", calls) from exc
        record = response.record or LLMCallRecord(purpose=request.purpose)
        calls.append(record)
        try:
            return response.json()
        except ValueError as exc:
            record.error = f"invalid_json: {exc}"
            raise StrategyError(f"{request.purpose} returned invalid JSON", calls) from exc

    @staticmethod
    def _render_sections(draft: NoteDraft, sections: list[str]) -> str:
        lines = []
        for name in sections:
            lines.append(f"{name}:")
            sentences = draft.sections.get(name, [])
            if not sentences:
                lines.append("(empty)")
            for sentence in sentences:
                lines.append(f"- {sentence.text} [{', '.join(sentence.citations)}]")
        return "\n".join(lines)
