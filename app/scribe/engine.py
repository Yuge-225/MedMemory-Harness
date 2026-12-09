"""Scribe engine: replays a visit and runs the shared tick loop.

Shared steps (identical for every strategy):
  1 observe   append new segments to the episodic log
  2 trigger   decided up front by ``plan_ticks`` from the transcript timing
  6 verify    sentence-level verification of the new draft
  7 commit    keep the draft, record diff, model calls and timing
  8 finalize  the last tick covers every segment; note-ready latency is measured

Strategy-specific steps 3-5 (memory, context, note) run inside
``strategy.run_tick``.

Replay runs in virtual time: the engine does not sleep between segments.
Each tick's wall-clock latency is compared with the virtual time until the
next tick to tell whether the strategy would have kept up in a live visit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..domain import CanonicalTranscript
from .episodic import EpisodicLog
from .llm import LLMClient
from .note import NoteDraft
from .strategies.base import ScribeStrategy, StrategyError, TickInput
from .trigger import PlannedTick, TriggerConfig, ensure_timestamps, plan_ticks
from .verify import StructuralVerifier, Verifier


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 3)


@dataclass(slots=True)
class TickRecord:
    index: int
    reason: str
    fire_time_s: float
    segment_count: int
    new_segments: int
    wall_ms: float
    status: str  # "ok" | "failed"
    error: str | None
    llm_calls: list[dict[str, Any]]
    memory_ops: list[dict[str, Any]]
    sections_changed: list[str]
    verification: dict[str, Any]
    draft_version: int
    details: dict[str, Any] = field(default_factory=dict)
    kept_up: bool | None = None  # filled after the visit

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


class ScribeEngine:
    def __init__(
        self,
        strategy: ScribeStrategy,
        llm: LLMClient,
        trigger: TriggerConfig | None = None,
        verifier: Verifier | None = None,
    ) -> None:
        self.strategy = strategy
        self.llm = llm
        self.trigger = trigger or TriggerConfig()
        self.verifier = verifier or StructuralVerifier()

    def run(self, transcript: CanonicalTranscript, case_id: str | None = None) -> dict[str, Any]:
        transcript = ensure_timestamps(transcript)
        segments = transcript.segments
        planned = plan_ticks(segments, self.trigger, live=self.strategy.live)

        self.strategy.reset()
        log = EpisodicLog()
        draft = NoteDraft.empty()
        drafts: list[dict[str, Any]] = []
        records: list[TickRecord] = []
        seen = 0

        for tick in planned:
            new = segments[seen : tick.segment_count]
            log.append(new)
            seen = tick.segment_count
            record, draft = self._run_tick(tick, log, new, draft, len(drafts))
            records.append(record)
            if record.status == "ok":
                drafts.append({"tick": tick.index, "note": draft.to_dict()})

        self._mark_kept_up(planned, records)
        summary = self._summarize(segments, planned, records, draft)
        return {
            "case_id": case_id or transcript.session_id,
            "strategy": self.strategy.name,
            "live": self.strategy.live,
            "llm": getattr(self.llm, "name", type(self.llm).__name__),
            "model": getattr(self.llm, "model", None),
            "trigger": self.trigger.to_dict(),
            "transcript": {
                "segments": len(segments),
                "duration_s": round(segments[-1].end, 3) if segments else 0.0,
                "timing": transcript.metadata.get("timing", {"source": "dataset"}),
            },
            "summary": summary,
            "ticks": [record.to_dict() for record in records],
            "draft_versions": drafts,
            "final_note": draft.to_dict(),
            "strategy_snapshot": self.strategy.snapshot(),
        }

    def _run_tick(
        self,
        tick: PlannedTick,
        log: EpisodicLog,
        new,
        draft: NoteDraft,
        version: int,
    ) -> tuple[TickRecord, NoteDraft]:
        """Run one tick. On failure the previous draft is kept."""
        started = time.perf_counter_ns()
        status, error, calls, ops, details = "ok", None, [], [], {}
        new_draft = draft
        try:
            output = self.strategy.run_tick(TickInput(tick, log, list(new), draft, self.llm))
            new_draft = output.draft
            calls = [call.to_dict() for call in output.llm_calls]
            ops = list(output.memory_ops)
            details = dict(output.details)
        except StrategyError as exc:
            status, error = "failed", str(exc)
            calls = [call.to_dict() for call in exc.llm_calls]
        except Exception as exc:  # a broken tick must not end the visit
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        verification = self.verifier.verify(new_draft, log)
        wall_ms = round((time.perf_counter_ns() - started) / 1_000_000, 3)
        record = TickRecord(
            index=tick.index,
            reason=tick.reason,
            fire_time_s=tick.fire_time_s,
            segment_count=tick.segment_count,
            new_segments=len(new),
            wall_ms=wall_ms,
            status=status,
            error=error,
            llm_calls=calls,
            memory_ops=ops,
            sections_changed=new_draft.changed_sections(draft) if status == "ok" else [],
            verification=verification.to_dict(),
            draft_version=version + 1 if status == "ok" else version,
            details=details,
        )
        return record, new_draft

    @staticmethod
    def _mark_kept_up(planned: list[PlannedTick], records: list[TickRecord]) -> None:
        for current, following in zip(records, planned[1:]):
            available_ms = (following.fire_time_s - current.fire_time_s) * 1000
            current.kept_up = current.wall_ms <= available_ms

    @staticmethod
    def _summarize(segments, planned, records, draft: NoteDraft) -> dict[str, Any]:
        calls = [call for record in records for call in record.llm_calls]

        def total(name: str) -> int | None:
            values = [call.get(name) for call in calls if call.get(name) is not None]
            return sum(values) if values else None

        # Draft lag: from the end of a segment until a successful draft that
        # includes it is ready (tick start + tick latency).
        lags: list[float] = []
        covered = 0
        for record in records:
            if record.status != "ok":
                continue
            ready_s = record.fire_time_s + record.wall_ms / 1000
            for segment in segments[covered : record.segment_count]:
                lags.append(ready_s - segment.end)
            covered = record.segment_count

        final = records[-1] if records else None
        during_visit = [record for record in records if record.reason != "final"]
        kept = [record.kept_up for record in records if record.kept_up is not None]
        agent = [record.details for record in records if "steps" in record.details]
        ended_by: dict[str, int] = {}
        for details in agent:
            ended_by[details["ended_by"]] = ended_by.get(details["ended_by"], 0) + 1
        return {
            "ticks": len(records),
            "ticks_during_visit": len(during_visit),
            "failed_ticks": sum(record.status == "failed" for record in records),
            "llm_calls": len(calls),
            "prompt_tokens": total("prompt_tokens"),
            "cached_prompt_tokens": total("cached_prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "reasoning_tokens": total("reasoning_tokens"),
            "tick_wall_ms_p50": percentile([r.wall_ms for r in records], 0.5),
            "tick_wall_ms_p95": percentile([r.wall_ms for r in records], 0.95),
            "kept_up_ratio": round(sum(kept) / len(kept), 3) if kept else None,
            # The final tick starts when the last segment ends, so its latency
            # is the wait between the end of the visit and the finished note.
            "note_ready_ms": final.wall_ms if final and final.status == "ok" else None,
            "draft_lag_s_p50": percentile(lags, 0.5),
            "draft_lag_s_p95": percentile(lags, 0.95),
            "segments_never_in_draft": len(segments) - covered,
            "final_sentences": draft.sentence_count(),
            "final_verification": final.verification if final else None,
            # Agent strategies only (S3); None for the others.
            "agent_steps_mean": (
                round(sum(d["steps"] for d in agent) / len(agent), 3) if agent else None
            ),
            "agent_tool_calls": sum(d["tool_calls"] for d in agent) if agent else None,
            "agent_tool_errors": sum(d["tool_errors"] for d in agent) if agent else None,
            "agent_ended_by": ended_by or None,
        }
