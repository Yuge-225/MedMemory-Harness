from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..context import ContextBudget, TokenCounter, select_context_items
from ..context.facts import FactLedger
from ..domain import ContextPackage, TranscriptSegment
from .base import MemoryStrategy, render_segment


class FullTranscriptMemory(MemoryStrategy):
    name = "full_transcript"

    def reset(self) -> None:
        self.segments: list[TranscriptSegment] = []

    def update(self, segments: list[TranscriptSegment]) -> None:
        self.segments.extend(segments)

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        selection = select_context_items(
            self.segments,
            render_segment,
            token_counter=token_counter,
            budget=budget,
        )
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=[item.segment_id for item in selection.items],
            token_accounting=selection.token_accounting,
            metadata={
                "active_segments": len(self.segments),
                "included_segments": len(selection.items),
                "dropped_segments": len(self.segments) - len(selection.items),
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {"segments": [item.to_dict() for item in self.segments]}


class RollingWindowMemory(MemoryStrategy):
    name = "rolling_window"

    def __init__(self, window_size: int = 12) -> None:
        super().__init__()
        self.window_size = window_size

    def reset(self) -> None:
        self.segments: list[TranscriptSegment] = []

    def update(self, segments: list[TranscriptSegment]) -> None:
        self.segments.extend(segments)
        self.segments = self.segments[-self.window_size :]

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        selection = select_context_items(
            self.segments,
            render_segment,
            token_counter=token_counter,
            budget=budget,
        )
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=[item.segment_id for item in selection.items],
            token_accounting=selection.token_accounting,
            metadata={
                "active_segments": len(self.segments),
                "included_segments": len(selection.items),
                "dropped_segments": len(self.segments) - len(selection.items),
                "window_size": self.window_size,
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "segments": [item.to_dict() for item in self.segments],
        }


class AppendOnlyStructuredMemory(MemoryStrategy):
    name = "append_only_structured"

    def reset(self) -> None:
        self.observations: list[dict[str, Any]] = []

    def update(self, segments: list[TranscriptSegment]) -> None:
        for segment in segments:
            self.observations.append(
                {
                    "observation_id": f"obs_{len(self.observations):04d}",
                    "text": segment.text,
                    "speaker_role": segment.speaker_role,
                    "start": segment.start,
                    "end": segment.end,
                    "status": "active",
                    "evidence_segment": segment.segment_id,
                }
            )

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        def render_observation(item: dict[str, Any]) -> str:
            return (
                f"- {item['speaker_role']}: {item['text']} "
                f"[evidence={item['evidence_segment']}]"
            )

        selection = select_context_items(
            self.observations,
            render_observation,
            token_counter=token_counter,
            budget=budget,
        )
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=[item["evidence_segment"] for item in selection.items],
            structured_facts=list(selection.items),
            token_accounting=selection.token_accounting,
            metadata={
                "active_observations": len(self.observations),
                "included_observations": len(selection.items),
                "dropped_observations": len(self.observations) - len(selection.items),
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {"observations": list(self.observations)}


class TokenSlidingWindowMemory(MemoryStrategy):
    name = "token_sliding_window"

    def reset(self) -> None:
        self.segments: list[TranscriptSegment] = []

    def update(self, segments: list[TranscriptSegment]) -> None:
        self.segments.extend(segments)

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        if budget is None or token_counter is None:
            raise ValueError("token_sliding_window requires a context budget and token counter")
        selection = select_context_items(
            self.segments,
            render_segment,
            token_counter=token_counter,
            budget=replace(budget, overflow_policy="drop_oldest"),
        )
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=[item.segment_id for item in selection.items],
            token_accounting=selection.token_accounting,
            metadata={
                "active_segments": len(self.segments),
                "included_segments": len(selection.items),
                "dropped_segments": len(self.segments) - len(selection.items),
                "selection_policy": "newest_segments_within_token_budget",
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {"segments": [item.to_dict() for item in self.segments]}


class RollingSummaryMemory(MemoryStrategy):
    """Lossy deterministic summary baseline with recent raw turns."""

    name = "rolling_summary"

    def __init__(self, recent_segments: int = 4, max_summary_entries: int = 8) -> None:
        super().__init__()
        self.recent_segments = recent_segments
        self.max_summary_entries = max_summary_entries

    def reset(self) -> None:
        self.segments: list[TranscriptSegment] = []

    def update(self, segments: list[TranscriptSegment]) -> None:
        self.segments.extend(segments)

    @staticmethod
    def _summary_text(segment: TranscriptSegment) -> str:
        words = segment.text.split()
        abbreviated = " ".join(words[:12])
        if len(words) > 12:
            abbreviated += "..."
        return f"{segment.speaker_role}: {abbreviated} [{segment.segment_id}]"

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        split = max(0, len(self.segments) - self.recent_segments)
        older = self.segments[:split]
        recent = self.segments[split:]
        summarized = older[-self.max_summary_entries :]
        items: list[dict[str, Any]] = []
        if summarized:
            items.append(
                {
                    "kind": "summary",
                    "text": "[ROLLING SUMMARY] "
                    + " | ".join(self._summary_text(item) for item in summarized),
                    "evidence": [item.segment_id for item in summarized],
                }
            )
        items.extend(
            {
                "kind": "segment",
                "text": render_segment(item),
                "evidence": [item.segment_id],
            }
            for item in recent
        )
        selection = select_context_items(
            items,
            lambda item: str(item["text"]),
            token_counter=token_counter,
            budget=budget,
        )
        evidence = [
            segment_id
            for item in selection.items
            for segment_id in item["evidence"]
        ]
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=evidence,
            token_accounting=selection.token_accounting,
            metadata={
                "summary_source_segments": len(summarized),
                "summary_dropped_older_segments": len(older) - len(summarized),
                "recent_segments": len(recent),
                "summary_method": "deterministic_extractive_abbreviation",
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "recent_segments": self.recent_segments,
            "max_summary_entries": self.max_summary_entries,
            "segments": [item.to_dict() for item in self.segments],
        }


class CorrectionAwareStructuredMemory(MemoryStrategy):
    name = "correction_aware_structured"

    def reset(self) -> None:
        self.ledger = FactLedger()

    def update(self, segments: list[TranscriptSegment]) -> None:
        for segment in segments:
            self.ledger.ingest(segment)

    @staticmethod
    def _render_fact(item: dict[str, Any]) -> str:
        conflicts = item.get("conflicting_fact_ids", [])
        conflict_text = f" conflicts={','.join(conflicts)}" if conflicts else ""
        return (
            f"FACT {item['fact_id']} key={item['key']} value={item['value']} "
            f"status=active evidence={','.join(item['source_segment_ids'])}{conflict_text}"
        )

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        active = self.ledger.active_facts()
        selection = select_context_items(
            active,
            self._render_fact,
            token_counter=token_counter,
            budget=budget,
        )
        evidence = [
            segment_id
            for item in selection.items
            for segment_id in item["source_segment_ids"]
        ]
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=evidence,
            structured_facts=list(selection.items),
            token_accounting=selection.token_accounting,
            metadata={
                "ledger_records": len(self.ledger.records),
                "active_facts": len(active),
                "included_facts": len(selection.items),
                "extractor": "heuristic_v1",
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return self.ledger.snapshot()


class StablePrefixLedgerMemory(MemoryStrategy):
    """Renders an immutable append-only fact/patch ledger for prefix reuse."""

    name = "stable_prefix_ledger"

    def reset(self) -> None:
        self.ledger = FactLedger()

    def update(self, segments: list[TranscriptSegment]) -> None:
        for segment in segments:
            self.ledger.ingest(segment)

    @staticmethod
    def _render_record(item: Any) -> str:
        target = f" target={item.target_fact_id}" if item.target_fact_id else ""
        return (
            f"{item.relation.upper()} {item.fact_id} key={item.key} value={item.value}"
            f"{target} evidence={','.join(item.source_segment_ids)}"
        )

    def compile_context(
        self,
        task: str,
        *,
        budget: ContextBudget | None = None,
        token_counter: TokenCounter | None = None,
    ) -> ContextPackage:
        selection = select_context_items(
            self.ledger.records,
            self._render_record,
            token_counter=token_counter,
            budget=budget,
        )
        evidence = [
            segment_id
            for item in selection.items
            for segment_id in item.source_segment_ids
        ]
        return ContextPackage(
            session_id=self.session_id,
            strategy=self.name,
            task=task,
            context_text=selection.text,
            evidence_segments=evidence,
            structured_facts=[item.to_dict() for item in selection.items],
            token_accounting=selection.token_accounting,
            metadata={
                "ledger_records": len(self.ledger.records),
                "included_records": len(selection.items),
                "layout": "append_only_fact_patch_log",
                "prefix_stable_if_not_truncated": not selection.token_accounting.get(
                    "truncated", False
                ),
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return self.ledger.snapshot()


MEMORY_STRATEGIES = {
    FullTranscriptMemory.name: FullTranscriptMemory,
    RollingWindowMemory.name: RollingWindowMemory,
    AppendOnlyStructuredMemory.name: AppendOnlyStructuredMemory,
    TokenSlidingWindowMemory.name: TokenSlidingWindowMemory,
    RollingSummaryMemory.name: RollingSummaryMemory,
    CorrectionAwareStructuredMemory.name: CorrectionAwareStructuredMemory,
    StablePrefixLedgerMemory.name: StablePrefixLedgerMemory,
}


def build_memory_strategy(name: str) -> MemoryStrategy:
    try:
        strategy_class = MEMORY_STRATEGIES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(MEMORY_STRATEGIES))
        raise ValueError(f"Unknown memory strategy '{name}'. Available: {choices}") from exc
    return strategy_class()
