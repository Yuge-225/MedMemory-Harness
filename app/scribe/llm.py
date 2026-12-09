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
        transport: StreamTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport or self._http_stream

    def build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": request.messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.json_schema is not None:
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
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(http_request, timeout=self.timeout_seconds) as response:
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


def fake_note_responder(request: LLMRequest) -> str:
    """Builds a note from transcript lines found in the prompt: patient lines go
    to subjective, doctor lines to plan, each citing its own segment ID."""
    prompt = "\n".join(str(message.get("content", "")) for message in request.messages)
    note: dict[str, list[dict[str, Any]]] = {
        "subjective": [], "objective": [], "assessment": [], "plan": [],
    }
    for segment_id, role, text in transcript_lines(prompt):
        section = "subjective" if role == "patient" else "plan"
        note[section].append({"text": text, "citations": [segment_id]})
    for section in note:
        note[section] = note[section][-5:]
    return json.dumps(note)


class FakeLLM:
    name = "fake"

    def __init__(
        self,
        responder: Callable[[LLMRequest], str] = fake_note_responder,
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
            finish_reason="stop",
        )
        return LLMResponse(content=output, record=record)
