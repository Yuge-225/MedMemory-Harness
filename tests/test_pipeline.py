import tempfile
import unittest
from pathlib import Path

from app.domain import CanonicalTranscript, TranscriptSegment
from app.generation import DeterministicNoteGenerator
from app.pipeline import PipelineRunner
from app.storage import SessionStore


class PipelineTests(unittest.TestCase):
    def test_pipeline_writes_reproducible_run_record(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SessionStore(Path(directory))
            runner = PipelineRunner(store, DeterministicNoteGenerator())
            transcript = CanonicalTranscript(
                session_id="session_test",
                source="unit_test",
                language="en",
                duration_seconds=2.0,
                segments=[
                    TranscriptSegment(
                        segment_id="seg_0000",
                        start=0.0,
                        end=2.0,
                        speaker_id="PATIENT",
                        speaker_role="patient",
                        text="I take aspirin daily.",
                    )
                ],
            )
            result = runner.run(transcript, "full_transcript")
            stored = store.read_run("session_test", result["run_id"])
            self.assertEqual(stored["strategy"], "full_transcript")
            self.assertIn("aspirin", stored["clinical_note"]["subjective"])

    def test_pipeline_promotes_backend_system_metrics(self):
        class InstrumentedGenerator(DeterministicNoteGenerator):
            def run_metadata(self):
                return {
                    "client_timing": {
                        "ttft_ms": 12.5,
                        "e2e_ms": 40.0,
                        "estimated_time_per_output_token_ms": 2.5,
                    },
                    "server_metrics": {
                        "scope": "server_wide_between_snapshots",
                        "prefill_seconds_sum": 0.01,
                        "decode_seconds_sum": 0.02,
                        "queue_seconds_sum": 0.003,
                        "kv_cache_usage_after": 0.4,
                        "prefix_cache_hit_rate": 0.75,
                    },
                    "gpu": {"peak_used_bytes": 1024},
                }

        with tempfile.TemporaryDirectory() as directory:
            runner = PipelineRunner(
                SessionStore(Path(directory)),
                InstrumentedGenerator(),
            )
            transcript = CanonicalTranscript(
                session_id="session_metrics",
                source="unit_test",
                language="en",
                duration_seconds=1.0,
                segments=[
                    TranscriptSegment(
                        segment_id="seg_0000",
                        start=0.0,
                        end=1.0,
                        speaker_id="PATIENT",
                        speaker_role="patient",
                        text="Cough.",
                    )
                ],
            )

            result = runner.run(transcript, "full_transcript")

            self.assertEqual(result["metrics"]["ttft_ms"], 12.5)
            self.assertEqual(result["metrics"]["kv_cache_usage_after"], 0.4)
            self.assertEqual(result["metrics"]["prefix_cache_hit_rate"], 0.75)
            self.assertEqual(result["metrics"]["gpu_peak_used_bytes"], 1024)


if __name__ == "__main__":
    unittest.main()
