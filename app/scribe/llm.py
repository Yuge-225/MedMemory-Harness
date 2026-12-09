"""Model client used by every strategy.

``OpenAICompatibleClient`` streams from a vLLM (or any OpenAI-compatible)
``/chat/completions`` endpoint and records the timing and token fields the
evaluation needs. gpt-oss emits a reasoning channel before its final answer,
so two first-token times are recorded: any token, and first answer content.

The exact vLLM field names for gpt-oss reasoning and cached tokens must be
confirmed in milestone M0; unknown fields simply stay ``None``.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class LLMRequest:
    purpose: str  # e.g. "note.full", "facts.extract"; recorded in the trace
    messages: list[dict[str, Any]]
    json_schema: dict[str, Any] | None = None
    schema_name: str = "output"
    tools: list[dict[str, Any]] | None = None
    max_tokens: int | None = None


@dataclass(slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(slots=True)
class LLMCallRecord:
    purpose: str
    prompt_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    ttft_any_ms: float | None = None
    ttft_content_ms: float | None = None
    e2e_ms: float | None = None
    finish_reason: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LLMResponse:
    content: str
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    record: LLMCallRecord | None = None

    def json(self) -> Any:
        return json.loads(strip_code_fences(self.content))


class LLMClient(Protocol):
    name: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


def strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


StreamTransport = Callable[[dict[str, Any]], Iterator[dict[str, Any]]]

# Some proxies (including the RunPod HTTP proxy) reject Python's default
# "Python-urllib" user agent with 403, so every request names the client.
USER_AGENT = "MedMemory-Scribe/1"

# gpt-oss sometimes leaks a Harmony control token such as "<|end|>" into its
# text. vLLM's Harmony encoder rejects any request whose messages contain one
# (HTTP 500), so outgoing message text is cleaned before every call.
HARMONY_TOKEN = re.compile(r"<\|[a-z_]+\|>")


def strip_harmony_tokens(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for message in messages:
        message = dict(message)
        if isinstance(message.get("content"), str):
            message["content"] = HARMONY_TOKEN.sub("", message["content"])
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                call = dict(call)
                function = dict(call.get("function", {}))
                for key in ("name", "arguments"):  # the model can leak tokens into either
                    if isinstance(function.get(key), str):
                        function[key] = HARMONY_TOKEN.sub("", function[key])
                call["function"] = function
                calls.append(call)
            message["tool_calls"] = calls
        cleaned.append(message)
    return cleaned


def _with_reasoning_line(messages: list[dict[str, Any]], effort: str) -> list[dict[str, Any]]:
    line = f"Reasoning: {effort}"
    if messages and messages[0].get("role") == "system":
        first = dict(messages[0])
        first["content"] = f"{line}\n\n{first.get('content', '')}"
        return [first, *messages[1:]]
    return [{"role": "system", "content": line}, *messages]


class OpenAICompatibleClient:
    name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        reasoning_effort: str | None = "low",
        temperature: float | None = 0.0,
        timeout_seconds: float = 120.0,
        reasoning_via: str = "param",
        structured_output: bool = True,
        transport: StreamTransport | None = None,
    ) -> None:
        """
        reasoning_via: "param" sends ``reasoning_effort`` in the request body;
            "system" prepends "Reasoning: <effort>" to the system message, which
            is how the gpt-oss model card selects the level. M0 checks which
            one the server honours.
        structured_output: False drops ``response_format`` and relies on the
            prompt plus JSON parsing, a fallback if guided decoding fails.
        """
        if reasoning_via not in ("param", "system"):
            raise ValueError("reasoning_via must be 'param' or 'system'")
        self.reasoning_via = reasoning_via
        self.structured_output = structured_output
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport or self._http_stream

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        messages = strip_harmony_tokens(request.messages)
        if self.reasoning_effort and self.reasoning_via == "system":
            messages = _with_reasoning_line(messages, self.reasoning_effort)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort and self.reasoning_via == "param":
            payload["reasoning_effort"] = self.reasoning_effort
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.json_schema is not None and self.structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name,
                    "schema": request.json_schema,
                    "strict": True,
                },
            }
        if request.tools:
            payload["tools"] = request.tools
            payload["tool_choice"] = "auto"
        return payload

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self.build_payload(request)
        record = LLMCallRecord(purpose=request.purpose)
        started = time.perf_counter_ns()
        content: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        usage: dict[str, Any] = {}

        def mark_first(kind: str) -> None:
            elapsed = round((time.perf_counter_ns() - started) / 1_000_000, 3)
            if record.ttft_any_ms is None:
                record.ttft_any_ms = elapsed
            if kind == "content" and record.ttft_content_ms is None:
                record.ttft_content_ms = elapsed

        try:
            for event in self._transport(payload):
                if event.get("usage"):
                    usage = dict(event["usage"])
                for choice in event.get("choices") or []:
                    record.finish_reason = choice.get("finish_reason") or record.finish_reason
                    delta = choice.get("delta") or {}
                    thought = delta.get("reasoning_content") or delta.get("reasoning")
                    if thought:
                        mark_first("reasoning")
                        reasoning.append(str(thought))
                    if delta.get("content"):
                        mark_first("content")
                        content.append(str(delta["content"]))
                    for tool_delta in delta.get("tool_calls") or []:
                        mark_first("content")
                        slot = calls.setdefault(
                            int(tool_delta.get("index", 0)),
                            {"id": "", "name": "", "arguments": ""},
                        )
                        slot["id"] = tool_delta.get("id") or slot["id"]
                        function = tool_delta.get("function") or {}
                        slot["name"] = function.get("name") or slot["name"]
                        slot["arguments"] += function.get("arguments") or ""
        except Exception as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise LLMError(str(exc), record) from exc
        finally:
            record.e2e_ms = round((time.perf_counter_ns() - started) / 1_000_000, 3)
            record.prompt_tokens = usage.get("prompt_tokens")
            record.completion_tokens = usage.get("completion_tokens")
            record.cached_prompt_tokens = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            )
            record.reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            )

        return LLMResponse(
            content="".join(content),
            reasoning="".join(reasoning),
            tool_calls=[
                ToolCall(call_id=slot["id"] or f"call_{index}", name=slot["name"], arguments=slot["arguments"])
                for index, slot in sorted(calls.items())
            ],
            record=record,
        )

    def _http_stream(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": USER_AGENT,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            response = urllib.request.urlopen(http_request, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            # Keep the server's explanation (vLLM returns a JSON error body).
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP Error {exc.code}: {exc.reason}: {body}") from exc
        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                if data:
                    yield json.loads(data)


class LLMError(RuntimeError):
    def __init__(self, message: str, record: LLMCallRecord) -> None:
        super().__init__(message)
        self.record = record


# ---------------------------------------------------------------------------
# Offline fake used by tests and dry runs. No network, deterministic output.
# ---------------------------------------------------------------------------

_LINE = re.compile(r"^\[(?P<id>[^\]]+)\] (?P<role>\w+): (?P<text>.+)$")


def transcript_lines(text: str) -> list[tuple[str, str, str]]:
    return [
        (match["id"], match["role"], match["text"])
        for match in (_LINE.match(line.strip()) for line in text.splitlines())
        if match
    ]


def _block(prompt: str, title: str) -> str:
    """Text under a "TITLE" header line, up to the next blank-line header."""
    match = re.search(rf"(?:^|\n){re.escape(title)}\n(.*?)(?:\n\n[A-Z][A-Z ()]+\n|\Z)", prompt, re.S)
    return match.group(1) if match else ""


def _empty_note() -> dict[str, list[dict[str, Any]]]:
    return {"subjective": [], "objective": [], "assessment": [], "plan": []}


def _sentence_for(role: str) -> str:
    return "subjective" if role == "patient" else "plan"


_FACT_LINE = re.compile(
    r"^(?P<id>f_\d+) \| (?P<type>\w+) \| (?P<entity>[^|]+) \| (?P<attr>[^|]+) \| "
    r"(?P<polarity>\w+) \| evidence: (?P<evidence>.*)$"
)


def _fake_agent_step(request: LLMRequest) -> dict[str, Any]:
    """Step 0: one fact_add with a fact per new line. Step 1: rewrite changed sections, then done."""
    first_user = next(m for m in request.messages if m.get("role") == "user")["content"]
    lines = transcript_lines(_block(first_user, "NEW SEGMENTS"))
    steps_done = sum(1 for m in request.messages if m.get("role") == "assistant")
    if not lines:
        return {"tool_calls": [{"name": "done", "arguments": {}}]}
    if steps_done == 0:
        return {"tool_calls": [{"name": "fact_add", "arguments": {"facts": [
            {"entity_type": "symptom" if role == "patient" else "plan_item",
             "entity": f"statement {segment_id}", "attribute": "presence",
             "value": text[:60], "polarity": "present", "evidence": [segment_id]}
            for segment_id, role, text in lines
        ]}}]}
    note = json.loads(_block(first_user, "CURRENT NOTE (JSON)") or "null") or _empty_note()
    changed = []
    for segment_id, role, text in lines:
        section = _sentence_for(role)
        note[section].append({"text": text, "citations": [segment_id]})
        if section not in changed:
            changed.append(section)
    calls = [{"name": "note_rewrite_section",
              "arguments": {"section": name, "sentences": note[name]}} for name in changed]
    return {"tool_calls": calls + [{"name": "done", "arguments": {}}]}


def fake_note_responder(request: LLMRequest) -> str | dict[str, Any]:
    """Deterministic stand-in for the model, keyed on the request purpose.

    note.full      patient lines -> subjective, doctor lines -> plan
    note.rolling   previous draft plus the NEW TRANSCRIPT lines
    facts.extract  one ADD per new line (patient: symptom, doctor: plan_item)
    note.sections  one sentence per active fact in the requested sections
    """
    from .facts import SECTION_FOR_TYPE  # local import keeps llm.py dependency-free

    prompt = "\n".join(str(message.get("content", "")) for message in request.messages)
    if request.purpose == "facts.extract":
        operations = [
            {
                "op": "ADD", "fact_id": "",
                "entity_type": "symptom" if role == "patient" else "plan_item",
                "entity": f"statement {segment_id}", "attribute": "presence",
                "value": text[:60], "polarity": "present", "evidence": [segment_id],
            }
            for segment_id, role, text in transcript_lines(_block(prompt, "NEW SEGMENTS"))
        ]
        return json.dumps({"operations": operations or [
            {"op": "NOOP", "fact_id": "", "entity_type": "", "entity": "", "attribute": "",
             "value": "", "polarity": "present", "evidence": []}]})
    if request.purpose == "agent.step":
        return _fake_agent_step(request)
    if request.purpose == "note.sections":
        sections = list((request.json_schema or {}).get("properties", {}))
        out: dict[str, list[dict[str, Any]]] = {name: [] for name in sections}
        for line in _block(prompt, "ACTIVE FACTS").splitlines():
            match = _FACT_LINE.match(line.strip())
            if not match or SECTION_FOR_TYPE.get(match["type"]) not in out:
                continue
            out[SECTION_FOR_TYPE[match["type"]]].append({
                "text": f"{match['entity'].strip()}: {match['attr'].strip()} ({match['polarity']}).",
                "citations": [item.strip() for item in match["evidence"].split(",") if item.strip()],
            })
        return json.dumps(out)
    if request.purpose == "note.rolling":
        note = json.loads(_block(prompt, "CURRENT DRAFT (JSON)") or "null") or _empty_note()
        for segment_id, role, text in transcript_lines(_block(prompt, "NEW TRANSCRIPT")):
            note[_sentence_for(role)].append({"text": text, "citations": [segment_id]})
        return json.dumps(note)
    note = _empty_note()
    for segment_id, role, text in transcript_lines(prompt):
        note[_sentence_for(role)].append({"text": text, "citations": [segment_id]})
    for section in note:
        note[section] = note[section][-5:]
    return json.dumps(note)


class FakeLLM:
    name = "fake"

    def __init__(
        self,
        responder: Callable[[LLMRequest], str | dict[str, Any]] = fake_note_responder,
        *,
        ms_per_prompt_token: float = 0.0,
        ms_per_output_token: float = 0.0,
    ) -> None:
        self.responder = responder
        self.ms_per_prompt_token = ms_per_prompt_token
        self.ms_per_output_token = ms_per_output_token
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        output = self.responder(request)
        tool_calls: list[ToolCall] = []
        if isinstance(output, dict):  # {"content": "...", "tool_calls": [{"name", "arguments"}]}
            tool_calls = [
                ToolCall(
                    call_id=f"call_{len(self.requests)}_{index}",
                    name=item["name"],
                    arguments=item["arguments"] if isinstance(item.get("arguments"), str)
                    else json.dumps(item.get("arguments", {})),
                )
                for index, item in enumerate(output.get("tool_calls", []))
            ]
            output = output.get("content", "") + "".join(c.arguments for c in tool_calls)
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in request.messages)
        output_tokens = len(output.split())
        ttft = round(prompt_tokens * self.ms_per_prompt_token, 3)
        record = LLMCallRecord(
            purpose=request.purpose,
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            reasoning_tokens=0,
            ttft_any_ms=ttft,
            ttft_content_ms=ttft,
            e2e_ms=round(ttft + output_tokens * self.ms_per_output_token, 3),
            finish_reason="tool_calls" if tool_calls else "stop",
        )
        content = "" if tool_calls else output
        return LLMResponse(content=content, tool_calls=tool_calls, record=record)
