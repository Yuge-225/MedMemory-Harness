#!/usr/bin/env python3
"""M0 smoke test: check that a vLLM server running gpt-oss supports what the
scribe strategies need, before any experiment is run.

    export MEDMEMORY_VLLM_API_KEY=...
    python3 scripts/smoke_gpt_oss.py --base-url https://<pod>-8000.proxy.runpod.net/v1

Checks
  1 models        the served model is listed
  2 stream        streaming works; which delta and usage fields the server sends
  3 reasoning     whether reasoning_effort (request field) or "Reasoning: x"
                  (system prompt) changes the amount of reasoning
  4 note_schema   S0/S1 full SOAP note with response_format (3 tries)
  5 ops_schema    S2 memory operations, including a correction (3 tries)
  6 tools         S3 tool calls are parsed with valid JSON arguments (3 tries)
  7 prefix_cache  the same long prompt twice: cached tokens or a faster first token

Writes a JSON report (default results/smoke/<time>.json) and prints a summary.
A failed check does not stop the others.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.domain import TranscriptSegment  # noqa: E402
from app.scribe.episodic import EpisodicLog  # noqa: E402
from app.scribe.llm import USER_AGENT, LLMRequest, OpenAICompatibleClient  # noqa: E402
from app.scribe.note import NOTE_SCHEMA, NoteDraft  # noqa: E402
from app.scribe.prompts import (  # noqa: E402
    OPERATIONS_SCHEMA,
    agent_messages,
    extract_messages,
    full_transcript_messages,
)
from app.scribe.strategies.s3_agent import TOOLS  # noqa: E402

VISIT = [
    TranscriptSegment("d001", 0, 3, "DOCTOR", "doctor", "What brings you in today?"),
    TranscriptSegment("p001", 3, 7, "PATIENT", "patient",
                      "I've had burning when I pee for about three days."),
    TranscriptSegment("p002", 7, 10, "PATIENT", "patient", "I'm allergic to clindamycin."),
    TranscriptSegment("d002", 10, 12, "DOCTOR", "doctor", "Any fever or back pain?"),
    TranscriptSegment("p003", 12, 17, "PATIENT", "patient",
                      "No fever. Sorry, actually the burning has been a week, not three days."),
    TranscriptSegment("d003", 17, 23, "DOCTOR", "doctor",
                      "This sounds like a urinary tract infection. I'll prescribe nitrofurantoin "
                      "for five days."),
]


class RecordingTransport:
    """Wraps the HTTP stream and remembers which fields appear in the events."""

    def __init__(self, client: OpenAICompatibleClient) -> None:
        self.inner = client._http_stream
        self.delta_keys: set[str] = set()
        self.usage_keys: set[str] = set()

    def __call__(self, payload):
        for event in self.inner(payload):
            for choice in event.get("choices") or []:
                self.delta_keys.update((choice.get("delta") or {}).keys())
            usage = event.get("usage") or {}
            for key, value in usage.items():
                self.usage_keys.add(key)
                if isinstance(value, dict):
                    self.usage_keys.update(f"{key}.{inner}" for inner in value)
            yield event


def make_client(args, transport=None, **overrides) -> OpenAICompatibleClient:
    options = dict(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get(args.api_key_env, "EMPTY"),
        reasoning_effort="low",
        timeout_seconds=args.timeout,
    )
    options.update(overrides)
    client = OpenAICompatibleClient(**options)
    if transport is not None:
        client._transport = transport(client)
    return client


def record(response) -> dict[str, Any]:
    return response.record.to_dict() if response.record else {}


def check_models(args) -> dict[str, Any]:
    request = urllib.request.Request(f"{args.base_url.rstrip('/')}/models",
                                     headers={"User-Agent": USER_AGENT})
    key = os.environ.get(args.api_key_env)
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        models = [item["id"] for item in json.load(response).get("data", [])]
    return {"passed": args.model in models, "models": models}


def check_stream(args) -> dict[str, Any]:
    holder: dict[str, RecordingTransport] = {}

    def factory(client):
        holder["t"] = RecordingTransport(client)
        return holder["t"]

    client = make_client(args, transport=factory)
    response = client.complete(LLMRequest(
        purpose="smoke.stream", max_tokens=200,
        messages=[{"role": "user", "content": "Name three symptoms of a urinary tract infection."}]))
    transport = holder["t"]
    return {
        "passed": bool(response.content.strip()),
        "content_preview": response.content[:200],
        "reasoning_chars": len(response.reasoning),
        "delta_keys": sorted(transport.delta_keys),
        "usage_keys": sorted(transport.usage_keys),
        "call": record(response),
    }


def check_reasoning(args) -> dict[str, Any]:
    question = [{"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "A patient reports dysuria for one week and no "
                 "fever. List the two most likely diagnoses."}]
    rows = {}
    for via in ("param", "system"):
        for effort in ("low", "high"):
            client = make_client(args, reasoning_effort=effort, reasoning_via=via)
            response = client.complete(LLMRequest(purpose="smoke.reasoning",
                                                  messages=question, max_tokens=1500))
            rows[f"{via}_{effort}"] = {
                "reasoning_chars": len(response.reasoning),
                "reasoning_tokens": response.record.reasoning_tokens,
                "completion_tokens": response.record.completion_tokens,
                "e2e_ms": response.record.e2e_ms,
            }
    def effect(via: str) -> bool:
        low, high = rows[f"{via}_low"]["reasoning_chars"], rows[f"{via}_high"]["reasoning_chars"]
        return high > 1.5 * max(low, 1)
    return {
        "passed": effect("param") or effect("system"),
        "param_changes_reasoning": effect("param"),
        "system_prompt_changes_reasoning": effect("system"),
        "runs": rows,
        "note": "Single samples; a large high/low gap is the signal, small gaps are noise.",
    }


def repeat(args, attempts, fn) -> dict[str, Any]:
    tries = []
    for _ in range(attempts):
        try:
            tries.append(fn())
        except Exception as exc:  # report and keep going
            tries.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    ok = sum(1 for item in tries if item.get("ok"))
    return {"passed": ok == attempts, "ok": f"{ok}/{attempts}", "tries": tries}


def check_note_schema(args, structured: bool) -> dict[str, Any]:
    log = EpisodicLog()
    log.append(VISIT)
    client = make_client(args, structured_output=structured)

    def once():
        response = client.complete(LLMRequest(
            purpose="smoke.note", messages=full_transcript_messages(log.render()),
            json_schema=NOTE_SCHEMA, schema_name="soap_note", max_tokens=args.max_tokens))
        draft = NoteDraft.from_dict(response.json())
        cited = {c for name in draft.sections for s in draft.sections[name] for c in s.citations}
        unknown = sorted(c for c in cited if not log.contains(c))
        text = json.dumps(draft.to_dict())
        return {
            "ok": draft.sentence_count() > 0 and not unknown,
            "sentences": draft.sentence_count(),
            "unknown_citations": unknown,
            "mentions_one_week": "week" in text.lower(),
            "mentions_three_days_as_duration": "three days" in text.lower()
                                                or "3 days" in text.lower(),
            "call": record(response),
            "note": draft.to_dict() if args.verbose else None,
        }

    return repeat(args, args.attempts, once)


def check_ops_schema(args) -> dict[str, Any]:
    log = EpisodicLog()
    log.append(VISIT)
    client = make_client(args)
    facts = ("f_0001 | symptom | dysuria | duration = 3 days | present | evidence: p001\n"
             "f_0002 | allergy | clindamycin | presence | present | evidence: p002")

    def once():
        response = client.complete(LLMRequest(
            purpose="smoke.ops",
            messages=extract_messages(facts, log.render(VISIT[2:4]), log.render(VISIT[4:])),
            json_schema=OPERATIONS_SCHEMA, schema_name="memory_operations",
            max_tokens=args.max_tokens))
        ops = response.json()["operations"]
        updated = any(op.get("op") == "UPDATE" and op.get("fact_id") == "f_0001" for op in ops)
        fever_denied = any(op.get("entity", "").lower() == "fever" and
                           op.get("polarity") == "denied" for op in ops)
        return {"ok": isinstance(ops, list) and len(ops) > 0,
                "updates_dysuria_duration": updated, "fever_denied": fever_denied,
                "operations": ops, "call": record(response)}

    return repeat(args, args.attempts, once)


def check_tools(args) -> dict[str, Any]:
    log = EpisodicLog()
    log.append(VISIT)
    client = make_client(args)
    names = {tool["function"]["name"] for tool in TOOLS}
    empty_note = json.dumps(NoteDraft.empty().to_dict())

    def once():
        response = client.complete(LLMRequest(
            purpose="smoke.tools",
            messages=agent_messages("(none)", empty_note, "(none)", log.render()),
            tools=TOOLS, max_tokens=args.max_tokens))
        calls = []
        for call in response.tool_calls:
            try:
                json.loads(call.arguments or "{}")
                valid = True
            except json.JSONDecodeError:
                valid = False
            calls.append({"name": call.name, "known": call.name in names, "json_ok": valid,
                          "arguments": call.arguments[:300]})
        return {"ok": bool(calls) and all(c["known"] and c["json_ok"] for c in calls),
                "tool_calls": calls, "content_preview": response.content[:200],
                "call": record(response)}

    return repeat(args, args.attempts, once)


def check_prefix_cache(args) -> dict[str, Any]:
    client = make_client(args)
    filler = "\n".join(
        f"[x{i:03d}] patient: I have had a mild headache on day {i} of the week."
        for i in range(150)
    )
    messages = full_transcript_messages(filler)
    runs = []
    for _ in range(2):
        response = client.complete(LLMRequest(purpose="smoke.cache", messages=messages,
                                              max_tokens=16))
        runs.append(record(response))
        time.sleep(0.5)
    cached = runs[1].get("cached_prompt_tokens")
    faster = (runs[0].get("ttft_any_ms") or 0) > 1.3 * (runs[1].get("ttft_any_ms") or 0)
    return {
        "passed": bool(cached) or faster,
        "cached_tokens_reported": cached is not None,
        "second_run_cached_tokens": cached,
        "second_run_faster": faster,
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="gpt-oss smoke test for the scribe engine")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--api-key-env", default="MEDMEMORY_VLLM_API_KEY")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--verbose", action="store_true", help="store generated notes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    checks = [
        ("models", lambda: check_models(args)),
        ("stream", lambda: check_stream(args)),
        ("reasoning", lambda: check_reasoning(args)),
        ("note_schema", lambda: check_note_schema(args, structured=True)),
        ("note_no_schema", lambda: check_note_schema(args, structured=False)),
        ("ops_schema", lambda: check_ops_schema(args)),
        ("tools", lambda: check_tools(args)),
        ("prefix_cache", lambda: check_prefix_cache(args)),
    ]
    report: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "checks": {},
    }
    for name, fn in checks:
        print(f"[{name}] running...", flush=True)
        try:
            result = fn()
        except Exception as exc:
            result = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        report["checks"][name] = result
        print(f"[{name}] {'PASS' if result.get('passed') else 'FAIL'}"
              + (f"  {result['ok']}" if "ok" in result else "")
              + (f"  {result['error']}" if "error" in result else ""), flush=True)

    output = args.output or ROOT / "results" / "smoke" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    passed = sum(1 for item in report["checks"].values() if item.get("passed"))
    print(f"\n{passed}/{len(checks)} checks passed. Report: {output}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
