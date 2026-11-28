import json
import unittest
from pathlib import Path

from app.harness.benchmark import BenchmarkConfig
from scripts.generate_stress_transcript import build_transcript


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SyntheticSuiteTests(unittest.TestCase):
    def test_suite_has_length_and_correction_factorial(self):
        manifest = json.loads(
            (PROJECT_ROOT / "examples/synthetic_suite/manifest.json").read_text()
        )
        cases = manifest["cases"]
        self.assertEqual(len(cases), 6)
        self.assertEqual(
            {(item["length_class"], item["correction_frequency"]) for item in cases},
            {
                ("short", "low"),
                ("short", "high"),
                ("medium", "low"),
                ("medium", "high"),
                ("long", "low"),
                ("long", "high"),
            },
        )
        for item in cases:
            payload = json.loads(
                (PROJECT_ROOT / "examples/synthetic_suite" / item["file"]).read_text()
            )
            self.assertEqual(len(payload["segments"]), item["segments"])
            ids = [segment["segment_id"] for segment in payload["segments"]]
            self.assertEqual(len(ids), len(set(ids)))

    def test_generation_is_deterministic(self):
        expected = json.loads(
            (
                PROJECT_ROOT
                / "examples/synthetic_suite/short_high_corrections.json"
            ).read_text()
        )
        actual = build_transcript(
            segments_count=24,
            words_per_segment=25,
            correction_interval=4,
            case_id="short_high_corrections",
            length_class="short",
            correction_frequency="high",
        )
        self.assertEqual(actual, expected)

    def test_formal_benchmark_references_all_suite_cases(self):
        config = BenchmarkConfig.from_file(
            PROJECT_ROOT / "configs/benchmark.vllm.stress.json"
        )
        self.assertEqual(len(config.cases), 6)
        self.assertEqual(len({case.case_id for case in config.cases}), 6)


if __name__ == "__main__":
    unittest.main()
