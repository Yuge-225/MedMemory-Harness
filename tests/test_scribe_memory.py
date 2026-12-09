import json
import unittest

from app.domain import CanonicalTranscript, TranscriptSegment
from app.scribe import ScribeEngine, TriggerConfig
from app.scribe.episodic import EpisodicLog
from app.scribe.facts import FactStore
from app.scribe.llm import FakeLLM, fake_note_responder
from app.scribe.strategies import build_strategy


def seg(segment_id, start, end, role, text):
    return TranscriptSegment(segment_id, start, end, role.upper(), role, text)


def op(kind, fact_id="", entity_type="", entity="", attribute="", value="",
       polarity="present", evidence=()):
    return {"op": kind, "fact_id": fact_id, "entity_type": entity_type, "entity": entity,
            "attribute": attribute, "value": value, "polarity": polarity,
            "evidence": list(evidence)}


# Two updates: after d1 (pause) and the final one.
VISIT = CanonicalTranscript("visit", "unit_test", "en", 13.0, [
    seg("p1", 0, 2, "patient", "Burning when I pee for three days."),
    seg("p2", 2.2, 4, "patient", "I am allergic to clindamycin."),
    seg("d1", 4.2, 6, "doctor", "Any fever?"),
    seg("p3", 10, 11, "patient", "Sorry, the burning is a week, not three days. No fever."),
    seg("d2", 11.2, 13, "doctor", "Likely a UTI, three days of antibiotics."),
])


def scripted(extract_rounds, sections_fail_on=()):
    """Extraction returns the scripted rounds in order; section rewrites use the
    default fake (one sentence per active fact) unless told to fail."""
    state = {"extract": 0, "sections": 0}

    def responder(request):
        if request.purpose == "facts.extract":
            ops = extract_rounds[state["extract"]]
            state["extract"] += 1
            return json.dumps({"operations": ops})
        if request.purpose == "note.sections":
            state["sections"] += 1
            if state["sections"] in sections_fail_on:
                return "{broken"
        return fake_note_responder(request)

    return responder


class FactStoreTests(unittest.TestCase):
    def setUp(self):
        self.log = EpisodicLog()
        self.log.append(VISIT.segments)
        self.store = FactStore()

    def add(self, **fields):
        return self.store.apply(op("ADD", **fields), self.log, 1.0)

    def test_update_supersedes_and_keeps_history(self):
        first = self.add(entity_type="symptom", entity="dysuria", attribute="duration",
                         value="3 days", evidence=["p1"])
        result = self.store.apply(op("UPDATE", fact_id=first.fact_id, value="1 week",
                                     evidence=["p3"]), self.log, 9.0)
        self.assertEqual((result.status, result.superseded), ("applied", first.fact_id))
        active = self.store.active()
        self.assertEqual([(f.entity, f.value, f.evidence, f.version) for f in active],
                         [("dysuria", "1 week", ("p3",), 2)])
        self.assertEqual(self.store.get(first.fact_id).status, "superseded")

    def test_different_entities_do_not_collide(self):
        self.add(entity_type="symptom", entity="dysuria", attribute="duration",
                 value="3 days", evidence=["p1"])
        self.add(entity_type="symptom", entity="back pain", attribute="duration",
                 value="3 weeks", evidence=["p2"])
        self.assertEqual(sorted(f.value for f in self.store.active()), ["3 days", "3 weeks"])

    def test_add_on_existing_key_confirms_or_supersedes(self):
        self.add(entity_type="symptom", entity="Dysuria", attribute="duration",
                 value="3 days", evidence=["p1"])
        same = self.add(entity_type="symptom", entity="dysuria", attribute="Duration",
                        value="3 Days", evidence=["p3"])
        self.assertEqual(same.reason, "confirmed_existing")
        self.assertEqual(self.store.active()[0].evidence, ("p1", "p3"))
        changed = self.add(entity_type="symptom", entity="dysuria", attribute="duration",
                           value="1 week", evidence=["p3"])
        self.assertEqual(changed.reason, "add_on_existing_key")
        self.assertEqual([f.value for f in self.store.active()], ["1 week"])

    def test_negate_target_or_record_denied_finding(self):
        fever = self.add(entity_type="symptom", entity="fever", evidence=["p1"])
        negated = self.store.apply(op("NEGATE", fact_id=fever.fact_id, evidence=["p3"]),
                                   self.log, 9.0)
        self.assertEqual(self.store.get(negated.fact_id).polarity, "denied")
        cough = self.store.apply(op("NEGATE", entity_type="symptom", entity="cough",
                                    evidence=["p3"]), self.log, 9.0)
        self.assertEqual(self.store.get(cough.fact_id).polarity, "denied")
        self.assertEqual(self.store.get(cough.fact_id).attribute, "presence")

    def test_invalid_operations_are_rejected(self):
        cases = [
            (op("UPDATE", fact_id="f_9999", value="x", evidence=["p1"]), "unknown_fact_id"),
            (op("UPDATE", value="x", evidence=["p1"]), "update_without_fact_id"),
            (op("ADD", entity_type="symptom", entity="x", evidence=["zz"]), "no_valid_evidence"),
            (op("ADD", entity_type="mood", entity="x", evidence=["p1"]), "unknown_entity_type"),
            (op("DELETE", evidence=["p1"]), "unknown_op"),
        ]
        for raw, reason in cases:
            with self.subTest(reason=reason):
                result = self.store.apply(raw, self.log, 1.0)
                self.assertEqual((result.status, result.reason), ("rejected", reason))
        self.assertEqual(self.store.active(), [])


class S2StrategyTests(unittest.TestCase):
    ROUNDS = [
        [op("ADD", entity_type="symptom", entity="dysuria", attribute="duration",
            value="3 days", evidence=["p1"]),
         op("ADD", entity_type="allergy", entity="clindamycin", evidence=["p2"])],
        [op("UPDATE", fact_id="f_0001", value="1 week", evidence=["p3"]),
         op("NEGATE", entity_type="symptom", entity="fever", evidence=["p3"]),
         op("ADD", entity_type="plan_item", entity="antibiotics", attribute="course",
            value="3 days", evidence=["d2"])],
    ]

    def run_visit(self, responder):
        llm = FakeLLM(responder)
        result = ScribeEngine(build_strategy("s2_facts"), llm, TriggerConfig()).run(VISIT)
        return result, llm

    def test_correction_replaces_value_and_citation(self):
        result, llm = self.run_visit(scripted(self.ROUNDS))
        self.assertEqual([t["status"] for t in result["ticks"]], ["ok", "ok"])
        self.assertEqual([r.purpose for r in llm.requests],
                         ["facts.extract", "note.sections"] * 2)
        facts = result["strategy_snapshot"]["facts"]
        dysuria = [f for f in facts if f["entity"] == "dysuria"]
        self.assertEqual([(f["value"], f["status"]) for f in dysuria],
                         [("3 days", "superseded"), ("1 week", "active")])
        subjective = result["final_note"]["subjective"]
        texts = " ".join(s["text"] for s in subjective)
        self.assertIn("1 week", texts)
        self.assertNotIn("3 days", texts)
        self.assertIn("(denied)", texts)
        self.assertEqual(result["final_note"]["plan"][0]["citations"], ["d2"])
        self.assertTrue(result["summary"]["final_verification"]["passed"])
        # The second rewrite only touched the sections whose facts changed.
        self.assertEqual(result["ticks"][1]["details"]["sections_rewritten"],
                         ["subjective", "plan"])

    def test_noop_skips_the_note_call(self):
        rounds = [self.ROUNDS[0], [op("NOOP")]]
        result, llm = self.run_visit(scripted(rounds))
        self.assertEqual(len(llm.requests), 3)
        self.assertTrue(result["ticks"][1]["details"]["note_call_skipped"])
        self.assertEqual(result["ticks"][1]["sections_changed"], [])

    def test_failed_rewrite_is_retried_at_next_update(self):
        rounds = [self.ROUNDS[0], [op("NOOP")]]
        result, llm = self.run_visit(scripted(rounds, sections_fail_on=(1,)))
        self.assertEqual([t["status"] for t in result["ticks"]], ["failed", "ok"])
        self.assertEqual(result["ticks"][1]["details"]["sections_rewritten"], ["subjective"])
        self.assertEqual(len(result["final_note"]["subjective"]), 2)


class S1StrategyTests(unittest.TestCase):
    def test_second_update_sees_draft_and_new_segments_only(self):
        llm = FakeLLM()
        strategy = build_strategy("s1_rolling")
        strategy.earlier_segments = 1
        result = ScribeEngine(strategy, llm, TriggerConfig()).run(VISIT)
        self.assertEqual(len(llm.requests), 2)
        prompt = llm.requests[1].messages[1]["content"]
        draft_part, rest = prompt.split("EARLIER CONTEXT", 1)
        self.assertIn("Burning when I pee", draft_part)  # only through the draft
        self.assertNotIn("[p1]", rest)
        self.assertIn("[d1]", rest)  # one earlier segment for context
        self.assertIn("[p3]", rest)
        cited = [c for s in result["final_note"]["subjective"] for c in s["citations"]]
        self.assertEqual(cited, ["p1", "p2", "p3"])


if __name__ == "__main__":
    unittest.main()


class S2ChunkTests(unittest.TestCase):
    def test_long_new_text_is_extracted_in_chunks_of_whole_segments(self):
        llm = FakeLLM()
        strategy = build_strategy("s2_facts", chunk_words=8)
        result = ScribeEngine(strategy, llm, TriggerConfig()).run(VISIT)
        extracts = [r for r in llm.requests if r.purpose == "facts.extract"]
        # Update 1 holds p1 (7 words), p2 (5), d1 (2): chunks [p1] [p2, d1].
        # Update 2 holds p3 (11) and d2 (7): one chunk each.
        self.assertEqual(result["ticks"][0]["details"]["extract_calls"], 2)
        self.assertEqual(result["ticks"][1]["details"]["extract_calls"], 2)
        self.assertEqual(len(extracts), 4)
        # The second chunk sees the facts from the first chunk and p1 as context.
        second = extracts[1].messages[-1]["content"]
        self.assertIn("statement p1", second.split("EARLIER CONTEXT")[0])
        self.assertIn("[p1]", second.split("EARLIER CONTEXT")[1].split("NEW SEGMENTS")[0])
        self.assertEqual(len(result["strategy_snapshot"]["facts"]), 5)
