import json
import tempfile
import unittest
from pathlib import Path

from app.datasets import EvalCase, load_references, save_case_set
from app.datasets.aci_bench import parse_dialogue
from app.datasets.corrections import augment, find_candidate
from app.domain import CanonicalTranscript, TranscriptSegment
from app.eval.judge import Judge, fake_judge_responder, note_sentences, render_numbered_note
from app.eval.metrics import (
    bootstrap_ci, cohen_kappa, correction_heuristic, label_rates, rouge_l, rouge_n,
)
from app.scribe.llm import FakeLLM, LLMRequest
from app.scribe.trigger import ensure_timestamps


def segment(segment_id, role, text, start=0.0, end=0.0):
    return TranscriptSegment(segment_id, start, end, role, role, text)


def visit(segments):
    return ensure_timestamps(CanonicalTranscript("v1", "test", "en", 0.0, segments))


class AciBenchTests(unittest.TestCase):
    def test_parse_dialogue_roles_and_ids(self):
        dialogue = ("[doctor] hi , how are you ?\n[patient] not great .\n"
                    "[patient_guest] she has been sick .\ncontinued line\n[doctor] okay .")
        segments = parse_dialogue(dialogue)
        self.assertEqual([s.segment_id for s in segments], ["d001", "p002", "g003", "d004"])
        self.assertEqual(segments[2].speaker_role, "guest")
        self.assertTrue(segments[2].text.endswith("continued line"))

    def test_unknown_tag_continues_previous_turn(self):
        segments = parse_dialogue("[doctor] hello\n[ inaudible 00:09:25 ] there")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "hello there")


class CorrectionTests(unittest.TestCase):
    def build(self):
        filler = [segment(f"d{i:03d}", "doctor", "tell me more about that please " * 4)
                  for i in range(3, 12)]
        return visit([
            segment("d001", "doctor", "how long has it been burning ?"),
            segment("p002", "patient", "for about three days now ."),
            *filler,
            segment("d012", "doctor", "so three days of burning , okay ."),
        ])

    def test_augment_inserts_correction_after_delay(self):
        transcript = self.build()
        augmented, spec = augment(transcript, delay_seconds=20.0)
        self.assertEqual(spec["original"], "three days")
        self.assertEqual(spec["corrected"], "six days")
        ids = [s.segment_id for s in augmented.segments]
        self.assertIn("pc1", ids)
        source_end = transcript.segments[1].end
        inserted = augmented.segments[ids.index("pc1")]
        self.assertGreaterEqual(inserted.start, source_end + 20.0)
        # Later restatement is rewritten, earlier mention kept.
        self.assertIn("six days", augmented.segments[-1].text)
        self.assertIn("three days", augmented.segments[1].text)
        self.assertEqual(spec["later_mentions_rewritten"], 1)
        starts = [s.start for s in augmented.segments]
        self.assertEqual(starts, sorted(starts))

    def test_skips_ages_frequencies_ranges_and_vague_amounts(self):
        for text in ("i am 19 years old .", "about three times a week .", "two or three days .",
                     "a few days .", "for a week ."):
            transcript = visit([segment("p001", "patient", text),
                                *[segment(f"d{i:03d}", "doctor", "word " * 30) for i in range(2, 8)]])
            self.assertIsNone(find_candidate(transcript), text)

    def test_no_candidate_returns_none(self):
        self.assertIsNone(augment(visit([segment("p001", "patient", "i feel fine .")])))


class CaseSetTests(unittest.TestCase):
    def test_save_and_load_round_trip(self):
        transcript = visit([segment("p001", "patient", "hello")])
        case = EvalCase("c1", "aci_bench", "test1", transcript, "Reference note.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_case_set(root, [case], {"set": "x"})
            references = load_references(root)
            saved = json.loads((root / "transcripts" / "c1.json").read_text())
        self.assertEqual(references["c1"]["reference_note"], "Reference note.")
        self.assertEqual(saved["session_id"], "c1")


NOTE = {
    "subjective": [{"text": "Dysuria for six days.", "citations": ["p002"]}],
    "objective": [],
    "assessment": [{"text": "Urinary tract infection.", "citations": ["d010"]}],
    "plan": [],
}


class JudgeTests(unittest.TestCase):
    def test_pipeline_with_fake_llm(self):
        judge = Judge(FakeLLM(fake_judge_responder), batch_size=1)
        facts = judge.reference_facts("Dysuria for three days.\nNo fever.")
        self.assertIsNone(facts.error)
        self.assertEqual([f["fact_id"] for f in facts.value], ["F1", "F2"])
        recall = judge.recall(NOTE, facts.value)
        self.assertEqual([row["label"] for row in recall.value], ["supported", "supported"])
        self.assertEqual([row["grounding"] for row in recall.value], ["verified", "verified"])
        # One fact per call in pass 1, then one check per call in pass 2.
        self.assertEqual(len(recall.call["calls"]), 4)
        support = judge.support(NOTE, "[p002] patient: burning for six days")
        self.assertEqual([row["sentence_id"] for row in support.value], ["S1", "S2"])

    def test_missing_and_invalid_labels_are_left_unjudged(self):
        def responder(request: LLMRequest):
            return json.dumps({"judgments": [
                {"fact_id": "F1", "label": "missing", "note_sentences": [], "reason": ""},
                {"fact_id": "F2", "label": "maybe", "note_sentences": [], "reason": ""}]})
        llm = FakeLLM(responder)
        judge = Judge(llm)
        facts = [{"fact_id": f"F{i}", "text": "x", "section": "other"} for i in (1, 2, 3)]
        rows = judge.recall(NOTE, facts).value
        self.assertEqual([row["label"] for row in rows], ["missing", None, None])
        # The skipped items F2 and F3 were asked once more, then left unjudged.
        self.assertEqual(len(llm.requests), 2)
        self.assertIn("F3: x", llm.requests[1].messages[-1]["content"])
        self.assertNotIn("F1: x", llm.requests[1].messages[-1]["content"])
        rates = label_rates(rows, ("supported", "contradicted", "missing"))
        self.assertEqual(rates["judged"], 1)
        self.assertEqual(rates["missing_rate"], 1.0)

    def test_recall_without_valid_citation_becomes_missing(self):
        def responder(request: LLMRequest):
            if request.purpose == "judge.recall":
                return json.dumps({"judgments": [
                    {"fact_id": "F1", "label": "supported", "note_sentences": ["S1"], "reason": ""},
                    {"fact_id": "F2", "label": "supported", "note_sentences": ["S9"], "reason": ""},
                    {"fact_id": "F3", "label": "supported", "note_sentences": [], "reason": ""}]})
            # Pass 2 sees only F1 with S1, and finds the sentence does not state it.
            self.assertIn("[S1] Dysuria for six days.", request.messages[-1]["content"])
            return json.dumps({"judgments": [{"check_id": "C1", "label": "missing", "reason": "no"}]})
        llm = FakeLLM(responder)
        facts = [{"fact_id": f"F{i}", "text": "x", "section": "other"} for i in (1, 2, 3)]
        rows = Judge(llm).recall(NOTE, facts).value
        self.assertEqual([(r["pass1_label"], r["label"], r["grounding"]) for r in rows], [
            ("supported", "missing", "changed_by_verify"),
            ("supported", "missing", "no_valid_citation"),
            ("supported", "missing", "no_valid_citation")])
        self.assertEqual([r["note_sentences"] for r in rows], [["S1"], [], []])
        self.assertEqual([r.purpose for r in llm.requests], ["judge.recall", "judge.recall_verify"])

    def test_numbered_note_shows_sentence_ids(self):
        self.assertEqual(render_numbered_note(NOTE), "SUBJECTIVE:\nS1: Dysuria for six days.\n"
                                                     "ASSESSMENT:\nS2: Urinary tract infection.")

    def test_judge_error_is_reported_not_raised(self):
        judge = Judge(FakeLLM(lambda request: "not json"))
        result = judge.correction(NOTE, {"segment_text": "", "original": "three days",
                                         "inserted_text": "", "corrected": "six days"})
        self.assertIsNotNone(result.error)

    def test_note_sentences_numbered_in_section_order(self):
        self.assertEqual([s["sentence_id"] for s in note_sentences(NOTE)], ["S1", "S2"])


class MetricTests(unittest.TestCase):
    def test_rouge(self):
        self.assertEqual(rouge_n("a b c", "a b c", 1), 1.0)
        self.assertEqual(rouge_n("a b c", "x y z", 2), 0.0)
        self.assertAlmostEqual(rouge_l("a b c d", "a c d"), 2 * (3 / 3 * 3 / 4) / (3 / 3 + 3 / 4))

    def test_kappa(self):
        self.assertEqual(cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertEqual(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)
        self.assertIsNone(cohen_kappa(["a"], []))

    def test_bootstrap_ci_contains_mean(self):
        low, high = bootstrap_ci([0.0, 1.0, 1.0, 0.0, 1.0])
        self.assertLessEqual(low, 0.6)
        self.assertGreaterEqual(high, 0.6)

    def test_correction_heuristic(self):
        result = correction_heuristic(NOTE, {"original": "three days", "corrected": "six days"})
        self.assertEqual(result, {"corrected_in_note": True, "original_in_note": False})


if __name__ == "__main__":
    unittest.main()
