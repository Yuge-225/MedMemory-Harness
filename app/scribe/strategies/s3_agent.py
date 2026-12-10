"""S3: MemGPT/Letta-style self-editing agent.

Per update the model runs a tool loop: it decides itself which facts to add,
correct or negate, whether to search the transcript, and which note sections
to rewrite. Code only executes and validates the tool calls. The loop ends
when the model calls ``done``, answers without a tool call, or reaches the
step cap.

Two checks keep the note in step with the fact store. Both are reported back
to the model, which does the actual editing:
- after fact_update / fact_negate, the tool result lists note sentences that
  cite the superseded fact's evidence;
- ``done`` is refused once per update while such sentences are unchanged, or,
  at the final update, while a section is empty although active facts belong
  in it. Stopping without a tool call is treated the same way: the open items
  are sent back once and the loop continues.

Within one update every step resends the previous messages plus the new tool
results, so the prompt grows only at its end and stays prefix-cacheable.
"""

from __future__ import annotations

import json
from typing import Any

from ..facts import ENTITY_TYPES, POLARITIES, FactStore
from ..llm import LLMCallRecord, LLMError, LLMRequest, ToolCall
from ..note import SECTIONS, SENTENCE_SCHEMA, NoteDraft, NoteSentence
from ..prompts import agent_messages
from .base import ScribeStrategy, StrategyError, TickInput, TickOutput

_EVIDENCE = {"type": "array", "items": {"type": "string"},
             "description": "Segment IDs that state this, e.g. [\"p012\"]."}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_FACT_FIELDS = {
    "entity_type": {"type": "string", "enum": list(ENTITY_TYPES)},
    "entity": {"type": "string"},
    "attribute": {"type": "string"},
    "value": {"type": "string"},
    "polarity": {"type": "string", "enum": list(POLARITIES)},
    "evidence": _EVIDENCE,
}

TOOLS = [
    _tool("fact_add", "Record one or more new clinical facts. Put all new facts in one call.", {
        "facts": {"type": "array", "items": {
            "type": "object",
            "properties": _FACT_FIELDS,
            "required": list(_FACT_FIELDS),
            "additionalProperties": False,
        }},
    }, ["facts"]),
    _tool("fact_update", "Correct or change an active fact.", {
        "fact_id": {"type": "string"},
        "value": {"type": "string"},
        "polarity": {"type": "string", "enum": list(POLARITIES)},
        "evidence": _EVIDENCE,
    }, ["fact_id", "value", "polarity", "evidence"]),
    _tool("fact_negate", "Mark an active fact as denied or retracted.", {
        "fact_id": {"type": "string"},
        "evidence": _EVIDENCE,
    }, ["fact_id", "evidence"]),
    _tool("transcript_search", "Search earlier transcript segments by keywords.", {
        "query": {"type": "string"},
    }, ["query"]),
    _tool("note_append", "Add sentences to the end of one SOAP section. Existing sentences stay.", {
        "section": {"type": "string", "enum": list(SECTIONS)},
        "sentences": {"type": "array", "items": SENTENCE_SCHEMA},
    }, ["section", "sentences"]),
    _tool("note_rewrite_section",
          "Replace the WHOLE section. The sentences you send become the entire section: "
          "include every existing sentence that should stay. Sentences you leave out are deleted.", {
              "section": {"type": "string", "enum": list(SECTIONS)},
              "sentences": {"type": "array", "items": SENTENCE_SCHEMA},
          }, ["section", "sentences"]),
    _tool("done", "Finish this update.", {}, []),
]

_FACT_OPS = {"fact_add": "ADD", "fact_update": "UPDATE", "fact_negate": "NEGATE"}


class S3SelfEditingAgent(ScribeStrategy):
    name = "s3_agent"
    live = True

    def __init__(
        self,
        max_tokens: int | None = 2048,
        earlier_segments: int = 4,
        max_steps: int = 6,
        final_extra_steps: int = 4,
        search_limit: int = 5,
    ) -> None:
        self.max_tokens = max_tokens
        self.earlier_segments = earlier_segments
        self.max_steps = max_steps
        self.final_extra_steps = final_extra_steps
        self.search_limit = search_limit
        self.reset()

    def reset(self) -> None:
        self.store = FactStore()

    def snapshot(self) -> dict:
        return self.store.snapshot()

    def run_tick(self, tick: TickInput) -> TickOutput:
        seen_before = len(tick.log) - len(tick.new_segments)
        earlier = tick.log.segments[max(0, seen_before - self.earlier_segments) : seen_before]
        messages: list[dict[str, Any]] = agent_messages(
            self.store.render_active(),
            json.dumps(tick.draft.to_dict(), ensure_ascii=False),
            tick.log.render(earlier),
            tick.log.render(tick.new_segments),
            final=tick.is_final,
        )
        draft = tick.draft
        calls: list[LLMCallRecord] = []
        trace: list[dict[str, Any]] = []
        memory_ops: list[dict[str, Any]] = []
        stats = {"steps": 0, "tool_calls": 0, "tool_errors": 0, "searches": 0,
                 "done_refused": 0}
        # Note sentences that cite a fact superseded during this update.
        stale: list[dict[str, Any]] = []
        ended_by = "step_cap"
        max_steps = self.max_steps + (self.final_extra_steps if tick.is_final else 0)

        for step in range(max_steps):
            request = LLMRequest(
                purpose="agent.step",
                messages=list(messages),
                tools=TOOLS,
                max_tokens=self.max_tokens,
            )
            try:
                response = tick.llm.complete(request)
            except LLMError as exc:
                calls.append(exc.record)
                raise StrategyError(f"Agent step {step} failed: {exc}", calls) from exc
            calls.append(response.record or LLMCallRecord(purpose=request.purpose))
            stats["steps"] += 1
            if not response.tool_calls:
                open_items = [] if stats["done_refused"] else self._open_items(tick, draft, stale)
                if not open_items:
                    ended_by = "no_tool_call"
                    break
                stats["done_refused"] += 1
                messages.append({"role": "assistant", "content": response.content or ""})
                messages.append({"role": "user", "content": (
                    "The update is not finished. Fix these with the tools, then call done:\n"
                    + "\n".join(f"- {item}" for item in open_items))})
                continue

            messages.append({
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {"id": call.call_id, "type": "function",
                     "function": {"name": call.name, "arguments": call.arguments}}
                    for call in response.tool_calls
                ],
            })
            finished = False
            for call in response.tool_calls:
                stats["tool_calls"] += 1
                if call.name == "done":
                    open_items = [] if stats["done_refused"] else self._open_items(tick, draft, stale)
                    if open_items:
                        stats["done_refused"] += 1
                        result = {"status": "not_done", "reason": (
                            "Fix these first, then call done again."), "items": open_items}
                    else:
                        result = {"status": "ok"}
                        finished = True
                else:
                    result, draft = self._execute(call, tick, draft, memory_ops, stats, stale)
                trace.append({"step": step, "tool": call.name, "result": result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.call_id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
            if finished:
                ended_by = "done"
                break

        details = {
            **stats,
            "ended_by": ended_by,
            "active_facts": len(self.store.active()),
            "tool_trace": trace,
        }
        return TickOutput(draft, calls, memory_ops, details)

    def _open_items(self, tick: TickInput, draft: NoteDraft,
                    stale: list[dict[str, Any]]) -> list[str]:
        """What the note still owes the fact store before the update may end."""
        items = []
        for entry in stale:
            texts = [s.text for s in draft.sections.get(entry["section"], [])]
            if entry["text"] in texts:
                items.append(f"{entry['section']} still says \"{entry['text']}\", which cites "
                             f"superseded fact {entry['fact_id']}; rewrite or remove it.")
        if tick.is_final:
            for section in SECTIONS:
                owed = [f for f in self.store.active() if f.section == section]
                if owed and not draft.sections.get(section):
                    ids = ", ".join(f.fact_id for f in owed[:12])
                    items.append(f"{section} is empty but has {len(owed)} active facts "
                                 f"({ids}); write it.")
        return items

    def _citing_sentences(self, draft: NoteDraft, fact_id: str | None) -> list[dict[str, Any]]:
        old = self.store.get(fact_id) if fact_id else None
        if old is None:
            return []
        evidence = set(old.evidence)
        return [
            {"section": name, "text": sentence.text, "fact_id": old.fact_id}
            for name in SECTIONS
            for sentence in draft.sections.get(name, [])
            if evidence & set(sentence.citations)
        ]

    def _execute(
        self,
        call: ToolCall,
        tick: TickInput,
        draft: NoteDraft,
        memory_ops: list[dict[str, Any]],
        stats: dict[str, int],
        stale: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], NoteDraft]:
        def error(reason: str) -> tuple[dict[str, Any], NoteDraft]:
            stats["tool_errors"] += 1
            return {"status": "error", "reason": reason}, draft

        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return error("arguments are not valid JSON")
        if not isinstance(args, dict):
            return error("arguments must be a JSON object")

        if call.name == "fact_add":
            # The batch form is {"facts": [...]}; a single flat fact is also accepted.
            items = args["facts"] if isinstance(args.get("facts"), list) else [args]
            added, errors = [], []
            for item in items:
                result = self.store.apply({"op": "ADD", **(item if isinstance(item, dict) else {})},
                                          tick.log, tick.tick.fire_time_s)
                memory_ops.append(result.to_dict())
                if result.status == "applied":
                    added.append(result.fact_id)
                    if result.superseded:
                        stale.extend(self._citing_sentences(draft, result.superseded))
                else:
                    errors.append(result.reason)
            if errors:
                stats["tool_errors"] += 1
            if not added:
                return {"status": "error", "reason": "; ".join(errors) or "no facts given"}, draft
            reply: dict[str, Any] = {"status": "ok", "fact_ids": added}
            if errors:
                reply["rejected"] = errors
            return reply, draft

        if call.name in _FACT_OPS:
            raw = {"op": _FACT_OPS[call.name], **args}
            result = self.store.apply(raw, tick.log, tick.tick.fire_time_s)
            memory_ops.append(result.to_dict())
            if result.status != "applied":
                return error(result.reason)
            reply = {"status": "ok", "fact_id": result.fact_id}
            if result.superseded:
                reply["superseded"] = result.superseded
                citing = self._citing_sentences(draft, result.superseded)
                stale.extend(citing)
                if citing:
                    reply["note_sentences_citing_old_value"] = [
                        f"{c['section']}: {c['text']}" for c in citing]
            return reply, draft

        if call.name == "transcript_search":
            stats["searches"] += 1
            hits = tick.log.search(str(args.get("query", "")), self.search_limit)
            return {"status": "ok", "segments": [
                f"[{s.segment_id}] {s.speaker_role}: {s.text}" for s in hits
            ]}, draft

        if call.name in ("note_append", "note_rewrite_section"):
            section = args.get("section")
            if section not in SECTIONS:
                return error(f"unknown section {section!r}")
            items = args.get("sentences")
            if not isinstance(items, list):
                return error("sentences must be a list")
            try:
                sentences = [s for s in (NoteSentence.from_dict(i) for i in items) if s.text]
            except ValueError as exc:
                return error(str(exc))
            unknown = sorted({c for s in sentences for c in s.citations
                              if not tick.log.contains(c)})
            if call.name == "note_append":
                sentences = list(draft.sections.get(section, [])) + sentences
            # Report the resulting section size so the agent sees what it kept.
            reply: dict[str, Any] = {"status": "ok", "section": section,
                                     "section_sentences": len(sentences)}
            if unknown:
                # Applied anyway; the warning lets the agent fix it in a later step.
                stats["tool_errors"] += 1
                reply["warning"] = f"unknown segment IDs cited: {', '.join(unknown)}"
            return reply, draft.with_sections({section: sentences})

        return error(f"unknown tool {call.name!r}")
