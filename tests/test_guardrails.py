import json
import tempfile
import unittest
from pathlib import Path

from app.domain import CanonicalTranscript, ClinicalNote, ContextPackage, TranscriptSegment
from app.evaluation import EvidenceAuditor, GuardrailConfig
from app.generation import DeterministicNoteGenerator
from app.harness.benchmark import BenchmarkConfig, BenchmarkRunner
from app.storage import SessionStore


def transcript() -> CanonicalTranscript:
    return CanonicalTranscript(
        session_id="session_audit",
        source="unit_test",
        language="en",
        duration_seconds=2.0,
        segments=[
            TranscriptSegment(
                segment_id="seg_0000",
                start=0.0,
                end=1.0,
                speaker_id="PATIENT",
                speaker_role="patient",
                text="I take aspirin 325 milligrams.",
            ),
            TranscriptSegment(
                segment_id="seg_0001",
                start=1.0,
                end=2.0,
                speaker_id="PATIENT",
                speaker_role="patient",
                text="Actually, it is the 81 milligram tablet.",
            ),
        ],
    )


class EvidenceAuditorTests(unittest.TestCase):
    def test_valid_claim_and_context_evidence_pass(self):
        context = ContextPackage(
            session_id="session_audit",
            strategy="test",
            task="generate_soap_note",
            context_text="Patient takes aspirin.",
            evidence_segments=["seg_0001"],
        )
        note = ClinicalNote(
            subjective="Patient takes aspirin 81 mg.",
            objective="",
            assessment="",
            plan="",
            evidence_map=[
                {"claim": "Patient takes aspirin 81 mg.", "segment_ids": ["seg_0001"]}
            ],
        )

        result = EvidenceAuditor().audit(transcript(), context, note)

        self.assertTrue(result.passed)
        self.assertEqual(result.metrics["evidence_precision"], 1.0)
        self.assertEqual(result.metrics["claim_coverage"], 1.0)

    def test_unknown_and_out_of_context_ids_fail(self):
        context = ContextPackage(
            session_id="session_audit",
            strategy="test",
            task="generate_soap_note",
            context_text="Only the correction is included.",
            evidence_segments=["seg_0001"],
        )
        note = ClinicalNote(
            subjective="Aspirin information.",
            objective="",
            assessment="",
            plan="",
            evidence_map=[
                {
                    "claim": "Aspirin information.",
                    "segment_ids": ["seg_0000", "seg_missing"],
                }
            ],
        )

        result = EvidenceAuditor().audit(transcript(), context, note)
        codes = {issue.code for issue in result.issues}

        self.assertFalse(result.passed)
        self.assertIn("evidence_outside_context", codes)
        self.assertIn("unknown_evidence_id", codes)
        self.assertEqual(result.metrics["evidence_precision"], 0.0)

    def test_superseded_value_in_note_fails(self):
        context = ContextPackage(
            session_id="session_audit",
            strategy="stable_prefix_ledger",
            task="generate_soap_note",
            context_text="ledger",
            evidence_segments=["seg_0000", "seg_0001"],
        )
        note = ClinicalNote(
            subjective="Patient takes aspirin 325 mg.",
            objective="",
            assessment="",
            plan="",
            evidence_map=[
                {"claim": "Patient takes aspirin 325 mg.", "segment_ids": ["seg_0000"]}
            ],
        )
        snapshot = {
            "records": [
                {
                    "fact_id": "fact_0000",
                    "value": "325 mg",
                    "relation": "asserts",
                    "target_fact_id": None,
                },
                {
                    "fact_id": "fact_0001",
                    "value": "81 mg",
                    "relation": "supersedes",
                    "target_fact_id": "fact_0000",
                },
            ]
        }

        result = EvidenceAuditor().audit(transcript(), context, note, snapshot)

        self.assertFalse(result.passed)
        self.assertIn("superseded_value_present", {issue.code for issue in result.issues})


class StrictQualityGateTests(unittest.TestCase):
    def test_strict_benchmark_marks_rejected_run_without_losing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_path = root / "transcript.json"
            value = transcript().to_dict()
            value.pop("session_id")
            transcript_path.write_text(json.dumps(value), encoding="utf-8")
            config = BenchmarkConfig.from_dict(
                {
                    "name": "strict quality",
                    "dataset": {
                        "name": "unit",
                        "version": "1",
                        "cases": [{"id": "correction", "transcript": "transcript.json"}],
                    },
                    "strategies": ["stable_prefix_ledger"],
                    "tokenizer": {"kind": "regex"},
                    "context_budget": {
                        "max_input_tokens": 256,
                        "max_output_tokens": 64,
                        "overflow_policy": "error",
                    },
                    "quality_guardrails": {
                        "enabled": True,
                        "fail_on_error": True,
                    },
                    "output_dir": "results",
                },
                base_dir=root,
            )
            manifest = BenchmarkRunner(
                SessionStore(root / "data"),
                DeterministicNoteGenerator(),
            ).run(config)

            self.assertEqual(manifest["status"], "completed_with_quality_rejections")
            self.assertEqual(manifest["completed_runs"], 0)
            self.assertEqual(manifest["quality_rejected_runs"], 1)
            summary = json.loads(Path(manifest["runs_file"]).read_text().strip())
            self.assertEqual(summary["status"], "quality_rejected")
            self.assertFalse(summary["audit"]["passed"])
            self.assertTrue(Path(summary["trace_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
