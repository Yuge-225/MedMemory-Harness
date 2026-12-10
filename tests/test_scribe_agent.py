import unittest

from app.scribe import ScribeEngine, TriggerConfig
from app.scribe.llm import FakeLLM
from app.scribe.strategies import build_strategy
from tests.test_scribe_memory import VISIT


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def sentences(*pairs):
    return [{"text": text, "citations": list(ids)} for text, ids in pairs]


def scripted(steps):
    """Returns the scripted steps in order, one per model call."""
    queue = list(steps)

    def responder(request):
        step = queue.pop(0)
        return step if isinstance(step, dict) else {"content": step}

    return responder


def run(steps, **options):
    llm = FakeLLM(scripted(steps))
    strategy = build_strategy("s3_agent", **options)
    result = ScribeEngine(strategy, llm, TriggerConfig()).run(VISIT)
    return result, llm


class S3AgentTests(unittest.TestCase):
    def test_agent_corrects_fact_after_searching_transcript(self):
        steps = [
            # Update 1 (p1, p2, d1)
            {"tool_calls": [
                call("fact_add", entity_type="symptom", entity="dysuria", attribute="duration",
                     value="3 days", polarity="present", evidence=["p1"]),
                call("fact_add", entity_type="allergy", entity="clindamycin",
                     attribute="presence", value="", polarity="present", evidence=["p2"])]},
            {"tool_calls": [
                call("note_rewrite_section", section="subjective", sentences=sentences(
                    ("Dysuria for 3 days.", ["p1"]), ("Allergic to clindamycin.", ["p2"]))),
                call("done")]},
            # Update 2 (p3, d2)
            {"tool_calls": [call("transcript_search", query="burning pee")]},
            {"tool_calls": [
                call("fact_update", fact_id="f_0001", value="1 week", polarity="present",
                     evidence=["p3"]),
                call("fact_add", entity_type="symptom", entity="fever", attribute="presence",
                     value="", polarity="denied", evidence=["p3"])]},
            {"tool_calls": [
                call("note_rewrite_section", section="subjective", sentences=sentences(
                    ("Dysuria for 1 week.", ["p3"]), ("Allergic to clindamycin.", ["p2"]),
                    ("Denies fever.", ["p3"]))),
                call("done")]},
        ]
        result, llm = run(steps)
        first, second = (t["details"] for t in result["ticks"])
        self.assertEqual((first["steps"], first["ended_by"]), (2, "done"))
        self.assertEqual((second["steps"], second["searches"], second["tool_errors"]),
                         (3, 1, 0))
        search = second["tool_trace"][0]["result"]["segments"]
        self.assertEqual([line.split("]")[0] for line in search], ["[p1", "[p3"])
        # The search result is fed back to the model as a tool message.
        tool_messages = [m for m in llm.requests[3].messages if m["role"] == "tool"]
        self.assertIn("p1", tool_messages[-1]["content"])

        facts = result["strategy_snapshot"]["facts"]
        dysuria = [(f["value"], f["status"]) for f in facts if f["entity"] == "dysuria"]
        self.assertEqual(dysuria, [("3 days", "superseded"), ("1 week", "active")])
        texts = [s["text"] for s in result["final_note"]["subjective"]]
        self.assertEqual(texts, ["Dysuria for 1 week.", "Allergic to clindamycin.",
                                 "Denies fever."])
        self.assertTrue(result["summary"]["final_verification"]["passed"])
        self.assertEqual(result["summary"]["llm_calls"], 5)
        self.assertEqual((result["summary"]["agent_steps_mean"],
                          result["summary"]["agent_ended_by"]), (2.5, {"done": 2}))

    def test_tool_errors_are_reported_back_and_counted(self):
        steps = [
            {"tool_calls": [
                {"name": "fact_add", "arguments": "{not json"},
                call("delete_everything"),
                call("fact_update", fact_id="f_0042", value="x", polarity="present",
                     evidence=["p1"]),
                call("note_rewrite_section", section="plan",
                     sentences=sentences(("Antibiotics.", ["d9"]))),
                call("done")]},
            {"tool_calls": [call("done")]},
        ]
        result, llm = run(steps)
        first = result["ticks"][0]["details"]
        self.assertEqual(first["tool_errors"], 4)
        reasons = [t["result"].get("reason") or t["result"].get("warning")
                   for t in first["tool_trace"]]
        self.assertEqual(reasons[:3], ["arguments are not valid JSON",
                                       "unknown tool 'delete_everything'", "unknown_fact_id"])
        self.assertIn("d9", reasons[3])
        # The section with a bad citation is applied, and verification flags it.
        self.assertEqual(result["ticks"][0]["verification"]["issues"][0]["code"],
                         "unknown_citation")

    def test_step_cap_ends_the_update(self):
        # The final update gets final_extra_steps more steps than the others.
        steps = [{"tool_calls": [call("transcript_search", query="fever")]}] * 10
        result, llm = run(steps, max_steps=4, final_extra_steps=2)
        self.assertEqual([(t["details"]["steps"], t["details"]["ended_by"])
                          for t in result["ticks"]], [(4, "step_cap"), (6, "step_cap")])
        self.assertEqual(len(llm.requests), 10)

    def test_answer_without_tool_call_ends_the_update(self):
        result, llm = run(["Nothing to record.", "Nothing to record."])
        self.assertEqual([t["details"]["ended_by"] for t in result["ticks"]],
                         ["no_tool_call", "no_tool_call"])
        self.assertEqual(result["summary"]["final_sentences"], 0)

    def test_default_fake_agent_runs_end_to_end(self):
        llm = FakeLLM()
        result = ScribeEngine(build_strategy("s3_agent"), llm, TriggerConfig()).run(VISIT)
        self.assertEqual([t["status"] for t in result["ticks"]], ["ok", "ok"])
        self.assertEqual([t["details"]["ended_by"] for t in result["ticks"]], ["done", "done"])
        cited = [c for s in result["final_note"]["subjective"] for c in s["citations"]]
        self.assertEqual(cited, ["p1", "p2", "p3"])
        self.assertTrue(result["summary"]["final_verification"]["passed"])


class S3NoteToolTests(unittest.TestCase):
    def test_append_keeps_existing_sentences_and_rewrite_replaces(self):
        steps = [
            # Update 1: append twice to the same section.
            {"tool_calls": [
                call("note_append", section="subjective",
                     sentences=sentences(("Dysuria for 3 days.", ["p1"]))),
                call("note_append", section="subjective",
                     sentences=sentences(("Allergic to clindamycin.", ["p2"]))),
                call("done")]},
            # Update 2: a rewrite replaces the whole section.
            {"tool_calls": [
                call("note_rewrite_section", section="subjective",
                     sentences=sentences(("Dysuria for 1 week.", ["p3"]))),
                call("done")]},
        ]
        result, _ = run(steps)
        first, second = result["draft_versions"]
        self.assertEqual([s["text"] for s in first["note"]["subjective"]],
                         ["Dysuria for 3 days.", "Allergic to clindamycin."])
        self.assertEqual(result["ticks"][0]["details"]["tool_trace"][1]["result"]["section_sentences"], 2)
        self.assertEqual([s["text"] for s in second["note"]["subjective"]], ["Dysuria for 1 week."])


class S3NoteSyncTests(unittest.TestCase):
    def test_batch_add_and_stale_sentence_blocks_done_once(self):
        steps = [
            # Update 1: two facts in one batch call, then the note.
            {"tool_calls": [call("fact_add", facts=[
                {"entity_type": "symptom", "entity": "dysuria", "attribute": "duration",
                 "value": "3 days", "polarity": "present", "evidence": ["p1"]},
                {"entity_type": "allergy", "entity": "clindamycin", "attribute": "presence",
                 "value": "", "polarity": "present", "evidence": ["p2"]}])]},
            {"tool_calls": [
                call("note_append", section="subjective", sentences=sentences(
                    ("Dysuria for 3 days.", ["p1"]), ("Allergic to clindamycin.", ["p2"]))),
                call("done")]},
            # Update 2 (final): correct the fact but try to finish without fixing the note.
            {"tool_calls": [call("fact_update", fact_id="f_0001", value="1 week",
                                 polarity="present", evidence=["p3"]), call("done")]},
            {"tool_calls": [
                call("note_rewrite_section", section="subjective", sentences=sentences(
                    ("Dysuria for 1 week.", ["p3"]), ("Allergic to clindamycin.", ["p2"]))),
                call("done")]},
        ]
        result, _ = run(steps)
        first, second = (t["details"] for t in result["ticks"])
        self.assertEqual(first["tool_trace"][0]["result"]["fact_ids"], ["f_0001", "f_0002"])
        update = second["tool_trace"][0]["result"]
        self.assertEqual(update["note_sentences_citing_old_value"],
                         ["subjective: Dysuria for 3 days."])
        refused = second["tool_trace"][1]["result"]
        self.assertEqual(refused["status"], "not_done")
        self.assertIn("Dysuria for 3 days.", refused["items"][0])
        self.assertEqual((second["done_refused"], second["ended_by"]), (1, "done"))
        self.assertEqual([s["text"] for s in result["final_note"]["subjective"]],
                         ["Dysuria for 1 week.", "Allergic to clindamycin."])

    def test_final_update_refuses_done_while_a_section_owed_facts_is_empty(self):
        plan_fact = {"entity_type": "plan_item", "entity": "antibiotics", "attribute": "course",
                     "value": "3 days", "polarity": "present", "evidence": ["d2"]}
        steps = [
            {"tool_calls": [call("done")]},
            {"tool_calls": [call("fact_add", facts=[plan_fact]), call("done")]},
            {"tool_calls": [call("done")]},  # second done is accepted
        ]
        result, _ = run(steps)
        final = result["ticks"][1]["details"]
        refused = final["tool_trace"][1]["result"]
        self.assertEqual(refused["status"], "not_done")
        self.assertIn("plan is empty but has 1 active facts", refused["items"][0])
        self.assertEqual((final["done_refused"], final["steps"], final["ended_by"]),
                         (1, 2, "done"))
        # Only one refusal per update: the agent is never trapped.
        self.assertEqual(result["ticks"][0]["details"]["done_refused"], 0)

    def test_stopping_without_tool_call_gets_one_reminder_at_the_final_update(self):
        plan_fact = {"entity_type": "plan_item", "entity": "antibiotics", "attribute": "course",
                     "value": "3 days", "polarity": "present", "evidence": ["d2"]}
        steps = [
            {"tool_calls": [call("done")]},
            {"tool_calls": [call("fact_add", facts=[plan_fact])]},
            "All recorded.",  # stops without a tool call; plan is still empty
            {"tool_calls": [call("note_append", section="plan", sentences=sentences(
                ("Antibiotics for 3 days.", ["d2"]))), call("done")]},
        ]
        result, llm = run(steps)
        final = result["ticks"][1]["details"]
        self.assertEqual((final["done_refused"], final["steps"], final["ended_by"]), (1, 3, "done"))
        reminder = llm.requests[3].messages[-1]
        self.assertEqual(reminder["role"], "user")
        self.assertIn("plan is empty", reminder["content"])
        self.assertEqual(result["final_note"]["plan"][0]["text"], "Antibiotics for 3 days.")


if __name__ == "__main__":
    unittest.main()
