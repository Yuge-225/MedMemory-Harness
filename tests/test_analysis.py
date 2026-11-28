import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.analysis import ResultAnalyzer, percentile


class ResultAnalyzerTests(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(percentile([], 0.5), None)

    def test_rejects_invalid_analysis_parameters(self):
        with self.assertRaises(ValueError):
            ResultAnalyzer(bootstrap_samples=0)
        with self.assertRaises(ValueError):
            ResultAnalyzer(confidence=1.0)

    def test_writes_summary_report_and_svg_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = root / "experiment"
            experiment.mkdir()
            runs_path = experiment / "runs.jsonl"
            rows = []
            for repetition, ttft in enumerate((100, 200, 300)):
                rows.append(
                    {
                        "status": "completed",
                        "case_id": "case",
                        "strategy": "stable_prefix_ledger",
                        "repetition": repetition,
                        "metrics": {
                            "audit_passed": True,
                            "ttft_ms": ttft,
                            "inference_e2e_ms": ttft * 4,
                            "context_tokens": 200,
                            "gpu_mean_utilization_percent": 70 + repetition,
                            "gpu_peak_used_bytes": 20 * 1024**3,
                        },
                    }
                )
            runs_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            (experiment / "manifest.json").write_text(
                json.dumps(
                    {
                        "experiment_id": "e1",
                        "runs_file": str(runs_path),
                        "config": {
                            "systems_condition": {
                                "id": "cache_on",
                                "label": "Cache on",
                                "phase": "measured",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            output = root / "analysis"
            manifest = ResultAnalyzer(bootstrap_samples=50).write(root, output)

            self.assertEqual(manifest["rows"], 3)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary[0]["ttft_ms_p50"], 200)
            self.assertEqual(summary[0]["quality_pass_rate"], 1.0)
            self.assertIn("<svg", (output / "latency.svg").read_text())
            self.assertIn("Quality–latency", (output / "quality_latency.svg").read_text())
            with (output / "summary.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_quality_rejection_counts_as_execution_but_not_quality_pass(self):
        analyzer = ResultAnalyzer(bootstrap_samples=10)
        summary = analyzer.summarize(
            [
                {
                    "condition_id": "condition",
                    "condition_label": "Condition",
                    "strategy": "policy",
                    "status": "quality_rejected",
                    "audit_passed": False,
                    "ttft_ms": 125.0,
                },
                {
                    "condition_id": "condition",
                    "condition_label": "Condition",
                    "strategy": "policy",
                    "status": "failed",
                    "audit_passed": None,
                },
            ]
        )[0]

        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["quality_pass_rate"], 0.0)
        self.assertEqual(summary["ttft_ms_p50"], 125.0)


if __name__ == "__main__":
    unittest.main()
