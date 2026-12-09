import json
import unittest

from app.domain import CanonicalTranscript, TranscriptSegment
from app.scribe import ScribeEngine, TriggerConfig
from app.scribe.episodic import EpisodicLog
from app.scribe.llm import FakeLLM, LLMRequest, OpenAICompatibleClient
from app.scribe.note import NoteDraft, NoteSentence
from app.scribe.strategies import build_strategy
from app.scribe.trigger import ensure_timestamps, plan_ticks
from app.scribe.verify import StructuralVerifier


def seg(segment_id, start, end, role="patient", text="I have a cough."):
    return TranscriptSegment(segment_id, start, end, role.upper(), role, text)


def transcript(segments, session_id="case"):
    return CanonicalTranscript(session_id, "unit_test", "en", segments[-1].end, segments)


class TriggerTests(unittest.TestCase):
    def test_pause_fires_after_min_segments_and_gap(self):
        segments = [seg("s1", 0, 1), seg("s2", 1.2, 2), seg("s3", 2.2, 3), seg("s4", 6, 7)]
        ticks = plan_ticks(segments, TriggerConfig(pause_seconds=2, min_new_segments=3))
        self.assertEqual([(t.reason, t.segment_count, t.fire_time_s) for t in ticks],
                         [("pause", 3, 5.0), ("final", 4, 7.0)])

    def test_short_pause_with_few_segments_does_not_fire(self):
        segments = [seg("s1", 0, 1), seg("s2", 5, 6)]
        ticks = plan_ticks(segments, TriggerConfig(pause_seconds=2, min_new_segments=3))
        self.assertEqual([t.reason for t in ticks], ["final"])

    def test_interval_fires_without_pause(self):
        segments = [seg(f"s{i}", i * 10, i * 10 + 9.5) for i in range(5)]
        ticks = plan_ticks(
            segments, TriggerConfig(pause_seconds=2, min_new_segments=3, max_interval_seconds=30)
        )
        self.assertEqual([(t.reason, t.segment_count) for t in ticks],
                         [("interval", 4), ("final", 5)])

    def test_post_visit_has_only_final_tick(self):
        segments = [seg("s1", 0, 1), seg("s2", 1.2, 2), seg("s3", 2.2, 3), seg("s4", 6, 7)]
        ticks = plan_ticks(segments, TriggerConfig(), live=False)
        self.assertEqual([(t.reason, t.segment_count) for t in ticks], [("final", 4)])

    def test_estimated_timestamps_follow_word_count(self):
        segments = [seg("s1", 0, 0, text="one two three four five"), seg("s2", 0, 0, text="ok")]
        timed = ensure_timestamps(transcript(segments))
        self.assertEqual((timed.segments[0].start, timed.segments[0].end), (0.0, 2.0))
        self.assertEqual(timed.segments[1].start, 2.4)
        self.assertEqual(timed.metadata["timing"]["source"], "estimated")


class NoteAndVerifyTests(unittest.TestCase):
    def test_note_round_trip_and_changed_sections(self):
        note = NoteDraft.from_dict({
            "subjective": [{"text": "Cough for 3 days.", "citations": ["s1"]}],
            "objective": [], "assessment": [], "plan": [],
        })
        self.assertEqual(NoteDraft.from_dict(note.to_dict()), note)
        updated = note.with_sections({"plan": [NoteSentence("Rest.", ("s2",))]})
        self.assertEqual(updated.changed_sections(note), ["plan"])

    def test_verifier_flags_uncited_and_unknown_ids(self):
        log = EpisodicLog()
        log.append([seg("s1", 0, 1)])
        note = NoteDraft.from_dict({
            "subjective": [{"text": "Cough.", "citations": ["s1"]},
                           {"text": "Fever.", "citations": []}],
            "objective": [], "assessment": [],
            "plan": [{"text": "Antibiotics.", "citations": ["s9"]}],
        })
        result = StructuralVerifier().verify(note, log)
        self.assertFalse(result.passed)
        self.assertEqual(sorted(issue.code for issue in result.issues),
                         ["uncited", "unknown_citation"])
        self.assertEqual((result.citations, result.valid_citations), (2, 1))


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.visit = transcript([
            seg("p1", 0, 2, "patient", "Burning when I pee for three days."),
            seg("p2", 2.2, 4, "patient", "I am allergic to clindamycin."),
            seg("d1", 4.2, 6, "doctor", "Any fever?"),
            seg("p3", 10, 11, "patient", "No fever."),
            seg("d2", 11.2, 13, "doctor", "Likely a UTI, three days of antibiotics."),
        ])

    def test_s0_full_updates_during_visit_with_growing_context(self):
        llm = FakeLLM()
        result = ScribeEngine(build_strategy("s0_full"), llm, TriggerConfig()).run(self.visit)
        self.assertEqual([t["reason"] for t in result["ticks"]], ["pause", "final"])
        self.assertEqual(result["summary"]["llm_calls"], 2)
        first, last = (r.messages[1]["content"] for r in llm.requests)
        self.assertIn("[d1]", first)
        self.assertNotIn("[p3]", first)
        self.assertIn("[p3]", last)
        self.assertTrue(result["summary"]["final_verification"]["passed"])
        cited = {c for s in result["final_note"]["subjective"] for c in s["citations"]}
        self.assertEqual(cited, {"p1", "p2", "p3"})

    def test_s0_post_calls_model_once_after_visit(self):
        llm = FakeLLM()
        result = ScribeEngine(build_strategy("s0_post"), llm).run(self.visit)
        self.assertEqual(result["summary"]["ticks"], 1)
        self.assertEqual(result["summary"]["ticks_during_visit"], 0)
        self.assertEqual(len(llm.requests), 1)
        self.assertGreater(result["summary"]["draft_lag_s_p95"], 10)

    def test_failed_tick_keeps_previous_draft_and_visit_continues(self):
        calls = {"n": 0}

        def flaky(request):
            calls["n"] += 1
            if calls["n"] == 2:
                return "not json"
            return json.dumps({"subjective": [{"text": "Dysuria.", "citations": ["p1"]}],
                               "objective": [], "assessment": [], "plan": []})

        result = ScribeEngine(build_strategy("s0_full"), FakeLLM(flaky)).run(self.visit)
        statuses = [t["status"] for t in result["ticks"]]
        self.assertEqual(statuses, ["ok", "failed"])
        self.assertIn("invalid_note_json", result["ticks"][1]["llm_calls"][0]["error"])
        self.assertEqual(result["final_note"]["subjective"][0]["citations"], ["p1"])
        self.assertIsNone(result["summary"]["note_ready_ms"])
        self.assertEqual(result["summary"]["failed_ticks"], 1)


class OpenAIClientTests(unittest.TestCase):
    def test_harmony_control_tokens_are_stripped_from_messages(self):
        client = OpenAICompatibleClient(base_url="http://x/v1", model="m")
        messages = [{"role": "assistant", "content": "done<|end|>", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "done<|end|><|start|>assistant", "arguments": '{"a": "b<|call|>"}'}}]}]
        sent = client.build_payload(LLMRequest(purpose="agent.step", messages=messages))
        self.assertEqual(sent["messages"][0]["content"], "done")
        self.assertEqual(sent["messages"][0]["tool_calls"][0]["function"]["arguments"], '{"a": "b"}')
        self.assertEqual(sent["messages"][0]["tool_calls"][0]["function"]["name"], "doneassistant")
        self.assertEqual(messages[0]["content"], "done<|end|>")  # caller's list untouched

    def test_stream_parsing_records_reasoning_content_and_usage(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {"content": '{"a": '}}]},
            {"choices": [{"delta": {"content": "1}"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {
                "prompt_tokens": 100, "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 5}}},
        ]
        sent = []

        def transport(payload):
            sent.append(payload)
            yield from events

        client = OpenAICompatibleClient(base_url="http://x/v1", model="m", transport=transport)
        response = client.complete(LLMRequest(
            purpose="note.full", messages=[{"role": "user", "content": "hi"}],
            json_schema={"type": "object"}, max_tokens=10))
        self.assertEqual(response.json(), {"a": 1})
        self.assertEqual(response.reasoning, "thinking")
        record = response.record
        self.assertEqual((record.prompt_tokens, record.cached_prompt_tokens,
                          record.completion_tokens, record.reasoning_tokens), (100, 64, 20, 5))
        self.assertLessEqual(record.ttft_any_ms, record.ttft_content_ms)
        self.assertEqual(sent[0]["reasoning_effort"], "low")
        self.assertEqual(sent[0]["response_format"]["type"], "json_schema")

    def test_reasoning_via_system_and_schema_fallback(self):
        sent = []
        client = OpenAICompatibleClient(
            base_url="http://x/v1", model="m", reasoning_via="system", structured_output=False,
            transport=lambda payload: (sent.append(payload), iter([]))[1])
        client.complete(LLMRequest(purpose="p", json_schema={"type": "object"}, messages=[
            {"role": "system", "content": "Rules."}, {"role": "user", "content": "hi"}]))
        payload = sent[0]
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("response_format", payload)
        self.assertEqual(payload["messages"][0]["content"], "Reasoning: low\n\nRules.")

    def test_tool_call_deltas_are_assembled(self):
        events = [
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "fact_add", "arguments": '{"a"'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": ': 1}'}}]}, "finish_reason": "tool_calls"}]},
        ]
        client = OpenAICompatibleClient(base_url="http://x/v1", model="m",
                                        transport=lambda payload: iter(events))
        response = client.complete(LLMRequest(purpose="agent", messages=[]))
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "fact_add")
        self.assertEqual(json.loads(response.tool_calls[0].arguments), {"a": 1})


if __name__ == "__main__":
    unittest.main()
