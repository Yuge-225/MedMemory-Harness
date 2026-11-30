import json
import tempfile
import unittest
from pathlib import Path

from app.generation import DeterministicNoteGenerator, StructuredOutputError
from app.harness import TraceRecorder
from app.harness.benchmark import BenchmarkConfig, BenchmarkRunner
from app.harness.replay import ReplayConfig, TranscriptReplayer
from app.domain import CanonicalTranscript
from app.storage import SessionStore


TRANSCRIPT = {
    "source": "unit_test",
    "language": "en",
    "duration_seconds": 2.0,
    "segments": [
        {
            "segment_id": "seg_0000",
            "start": 0.0,
            "end": 2.0,
            "speaker_id": "PATIENT",
            "speaker_role": "patient",
            "text": "I take aspirin daily."
        }
    ]
}


class TraceRecorderTests(unittest.TestCase):
    def test_records_nested_spans_and_parent_relationship(self):
        trace = TraceRecorder(trace_id="trace_test")
        with trace.span("outer"):
            with trace.span("inner", item_count=1):
                pass

        value = trace.to_dict()
        spans = {item["name"]: item for item in value["spans"]}
        self.assertEqual(spans["inner"]["parent_span_id"], spans["outer"]["span_id"])
        self.assertEqual(spans["inner"]["attributes"]["item_count"], 1)
        self.assertEqual(spans["outer"]["status"], "ok")


class BenchmarkRunnerTests(unittest.TestCase):
    def test_failed_generation_preserves_measured_metadata(self):
        class FailingGenerator(DeterministicNoteGenerator):
            def generate(self, context):
                self.metadata = {
                    "finish_reason": "length",
                    "usage": {"completion_tokens": 32},
                    "client_timing": {"ttft_ms": 11.0, "e2e_ms": 41.0},
                    "gpu": {"peak_used_bytes": 2048, "samples": 3},
                    "structured_output": {
                        "output_characters": 120,
                        "json_valid": False,
                        "failure_class": "output_truncated",
                    },
                }
                raise StructuredOutputError(
                    "truncated",
                    failure_class="output_truncated",
                    generation_metadata=self.metadata,
                )

            def run_metadata(self):
                return dict(getattr(self, "metadata", {}))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "transcript.json").write_text(
                json.dumps(TRANSCRIPT), encoding="utf-8"
            )
            config = BenchmarkConfig.from_dict(
                {
                    "name": "failing benchmark",
                    "dataset": {
                        "cases": [
                            {"id": "case-1", "transcript": "transcript.json"}
                        ]
                    },
                    "strategies": ["full_transcript"],
                    "tokenizer": {"kind": "regex"},
                    "context_budget": {
                        "max_input_tokens": 128,
                        "max_output_tokens": 32,
                        "reserved_instruction_tokens": 16,
                        "overflow_policy": "drop_oldest",
                    },
                    "output_dir": "results",
                },
                base_dir=root,
            )

            manifest = BenchmarkRunner(
                SessionStore(root / "data"), FailingGenerator()
            ).run(config)
            row = json.loads(
                Path(manifest["runs_file"]).read_text(encoding="utf-8").strip()
            )

            self.assertEqual(manifest["failed_runs"], 1)
            self.assertEqual(row["error"]["failure_class"], "output_truncated")
            self.assertEqual(row["metrics"]["ttft_ms"], 11.0)
            self.assertEqual(row["metrics"]["gpu_peak_used_bytes"], 2048)
            self.assertEqual(row["metrics"]["completion_tokens"], 32)

    def test_batch_runner_writes_manifest_summaries_and_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_path = root / "transcript.json"
            transcript_path.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
            config = BenchmarkConfig.from_dict(
                {
                    "name": "unit benchmark",
                    "dataset": {
                        "name": "unit",
                        "version": "1",
                        "cases": [{"id": "case-1", "transcript": "transcript.json"}],
                    },
                    "strategies": ["full_transcript", "rolling_window"],
                    "tokenizer": {"kind": "regex"},
                    "context_budget": {
                        "max_input_tokens": 128,
                        "max_output_tokens": 32,
                        "reserved_instruction_tokens": 16,
                        "overflow_policy": "drop_oldest",
                    },
                    "repetitions": 1,
                    "output_dir": "results",
                },
                base_dir=root,
            )
            runner = BenchmarkRunner(
                SessionStore(root / "data"),
                DeterministicNoteGenerator(),
            )

            manifest = runner.run(config)

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["expected_runs"], 2)
            self.assertEqual(manifest["completed_runs"], 2)
            self.assertEqual(manifest["failed_runs"], 0)
            experiment_dir = Path(manifest["runs_file"]).parent
            stored_manifest = json.loads((experiment_dir / "manifest.json").read_text())
            self.assertEqual(stored_manifest["config_hash"], manifest["config_hash"])
            summaries = [
                json.loads(line)
                for line in (experiment_dir / "runs.jsonl").read_text().splitlines()
            ]
            self.assertEqual({item["strategy"] for item in summaries}, {"full_transcript", "rolling_window"})
            self.assertTrue(all(item["metrics"]["context_tokens"] is not None for item in summaries))
            self.assertTrue(
                all(
                    item["metrics"]["context_tokens"]
                    <= item["metrics"]["context_token_budget"]
                    for item in summaries
                )
            )
            self.assertTrue(all("context_stability" in item for item in summaries))
            trace = json.loads(Path(summaries[0]["trace_path"]).read_text())
            span_names = {item["name"] for item in trace["spans"]}
            self.assertIn("replay.emit_batch", span_names)
            self.assertIn("memory.compile_context", span_names)
            self.assertIn("note.generate", span_names)
            self.assertIn("storage.write_run", span_names)

    def test_invalid_config_rejects_empty_strategy_list(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_path = root / "transcript.json"
            transcript_path.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one strategy"):
                BenchmarkConfig.from_dict(
                    {
                        "name": "invalid",
                        "dataset": {
                            "cases": [{"id": "case", "transcript": "transcript.json"}]
                        },
                        "strategies": [],
                    },
                    base_dir=root,
                )


class TranscriptReplayerTests(unittest.TestCase):
    def transcript(self) -> CanonicalTranscript:
        return CanonicalTranscript.from_dict({"session_id": "session_replay", **TRANSCRIPT})

    def test_segment_batches_preserve_order(self):
        value = self.transcript().to_dict()
        value["segments"] = [
            {
                **value["segments"][0],
                "segment_id": f"seg_{index:04d}",
                "start": float(index),
                "end": float(index + 1),
                "text": f"statement {index}",
            }
            for index in range(5)
        ]
        transcript = CanonicalTranscript.from_dict(value)
        replayed, batches = TranscriptReplayer(
            ReplayConfig(mode="segment_batches", batch_size=2)
        ).materialize(transcript)

        self.assertEqual([len(batch.segments) for batch in batches], [2, 2, 1])
        self.assertEqual(
            [segment.segment_id for segment in replayed.segments],
            [f"seg_{index:04d}" for index in range(5)],
        )
        self.assertEqual(replayed.metadata["replay"]["batch_count"], 3)

    def test_time_windows_skip_empty_windows_deterministically(self):
        value = self.transcript().to_dict()
        value["segments"] = [
            {**value["segments"][0], "segment_id": "seg_0", "start": 1.0, "end": 2.0},
            {**value["segments"][0], "segment_id": "seg_1", "start": 12.0, "end": 13.0},
        ]
        transcript = CanonicalTranscript.from_dict(value)
        batches = list(
            TranscriptReplayer(
                ReplayConfig(mode="time_windows", window_seconds=5.0)
            ).iter_batches(transcript)
        )

        self.assertEqual([batch.batch_index for batch in batches], [0, 1])
        self.assertEqual([batch.virtual_end_seconds for batch in batches], [5.0, 15.0])


if __name__ == "__main__":
    unittest.main()
