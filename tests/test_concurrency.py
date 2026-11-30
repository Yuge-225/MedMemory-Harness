import json
import tempfile
import time
import unittest
from pathlib import Path

from app.analysis import ConcurrencyAnalyzer
from app.experiments import ConcurrentLoadRunner, ConcurrencyPlan


class ConcurrencyExperimentTests(unittest.TestCase):
    def test_failed_request_preserves_attached_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self._plan(root)

            def execute(request):
                error = RuntimeError("invalid structured output")
                error.metrics = {
                    "ttft_ms": 12.0,
                    "generation_failure_class": "output_truncated",
                }
                error.generation_metadata = {"finish_reason": "length"}
                raise error

            manifest = ConcurrentLoadRunner(plan, execute).run()
            rows = [
                json.loads(line)
                for line in Path(manifest["requests_file"]).read_text().splitlines()
            ]

            self.assertTrue(all(row["status"] == "failed" for row in rows))
            self.assertTrue(all(row["metrics"]["ttft_ms"] == 12.0 for row in rows))
            self.assertTrue(
                all(
                    row["generation_metadata"]["finish_reason"] == "length"
                    for row in rows
                )
            )

    def _plan(self, root: Path) -> ConcurrencyPlan:
        base = root / "base.json"
        base.write_text("{}", encoding="utf-8")
        plan_path = root / "plan.json"
        plan_path.write_text(
            json.dumps(
                {
                    "name": "offline-load",
                    "base_benchmark_config": "base.json",
                    "output_dir": "results",
                    "warmup_rounds": 1,
                    "measured_rounds": 2,
                    "randomize_condition_order": False,
                    "conditions": [
                        {
                            "id": "c2",
                            "label": "Concurrency two",
                            "strategy": "stable_prefix_ledger",
                            "concurrency": 2,
                            "max_input_tokens": 2048,
                            "deployment": {"mode": "offline"},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return ConcurrencyPlan.from_file(plan_path)

    def test_runner_separates_warmups_and_measured_waves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self._plan(root)

            def execute(request):
                time.sleep(0.002)
                return {
                    "metrics": {
                        "ttft_ms": 10 + request.worker_index,
                        "inference_e2e_ms": 20 + request.worker_index,
                        "audit_passed": True,
                    }
                }

            class Sampler:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, traceback):
                    return None

                def result(self):
                    return {"available": True, "mean_gpu_utilization_percent": 50}

            manifest = ConcurrentLoadRunner(
                plan, execute, wave_sampler_factory=Sampler
            ).run()
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["request_count"], 6)
            requests = [
                json.loads(line)
                for line in Path(manifest["requests_file"]).read_text().splitlines()
            ]
            self.assertEqual(sum(row["phase"] == "warmup" for row in requests), 2)
            waves = [
                json.loads(line)
                for line in Path(manifest["waves_file"]).read_text().splitlines()
            ]
            self.assertEqual(waves[0]["gpu"]["mean_gpu_utilization_percent"], 50)
            output = root / "analysis"
            analysis = ConcurrencyAnalyzer().write(plan.output_dir, output)
            self.assertEqual(analysis["request_rows"], 4)
            summary = json.loads((output / "concurrency_summary.json").read_text())
            self.assertEqual(summary[0]["requests"], 4)
            self.assertEqual(summary[0]["quality_pass_rate"], 1.0)

    def test_plan_rejects_invalid_concurrency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "base.json").write_text("{}")
            (root / "plan.json").write_text(
                json.dumps(
                    {
                        "base_benchmark_config": "base.json",
                        "conditions": [
                            {
                                "id": "bad",
                                "strategy": "full_transcript",
                                "concurrency": 0,
                                "max_input_tokens": 1024,
                            }
                        ],
                    }
                )
            )
            with self.assertRaises(ValueError):
                ConcurrencyPlan.from_file(root / "plan.json")


if __name__ == "__main__":
    unittest.main()
