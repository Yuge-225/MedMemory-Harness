import json
import tempfile
import unittest
from pathlib import Path

from app.experiments import SystemsExperimentPlan, deep_merge


class SystemsExperimentPlanTests(unittest.TestCase):
    def test_deep_merge_preserves_unmodified_nested_values(self):
        base = {"inference": {"model": "m", "timeout": 10}, "repetitions": 1}
        merged = deep_merge(base, {"inference": {"timeout": 20}})

        self.assertEqual(merged["inference"], {"model": "m", "timeout": 20})
        self.assertEqual(base["inference"]["timeout"], 10)

    def test_plan_materializes_warmup_and_measured_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript = root / "transcript.json"
            transcript.write_text(
                json.dumps(
                    {
                        "session_id": "s",
                        "segments": [
                            {
                                "segment_id": "seg_0000",
                                "speaker_id": "patient",
                                "speaker_role": "patient",
                                "start": 0,
                                "end": 1,
                                "text": "Cough.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            base = root / "base.json"
            base.write_text(
                json.dumps(
                    {
                        "name": "base",
                        "dataset": {
                            "cases": [{"id": "case", "transcript": "transcript.json"}]
                        },
                        "strategies": ["full_transcript"],
                        "inference": {"note_provider": "deterministic"},
                        "context_budget": {
                            "max_input_tokens": 1024,
                            "max_output_tokens": 128,
                            "reserved_instruction_tokens": 64,
                            "overflow_policy": "error",
                        },
                        "tokenizer": {"kind": "regex"},
                    }
                ),
                encoding="utf-8",
            )
            plan_path = root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "name": "controlled",
                        "base_benchmark_config": "base.json",
                        "warmup_repetitions": 1,
                        "measured_repetitions": 3,
                        "randomize_condition_order": False,
                        "conditions": [
                            {
                                "id": "short",
                                "overrides": {
                                    "context_budget": {"max_input_tokens": 512}
                                },
                                "deployment": {"prefix_caching": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            plan = SystemsExperimentPlan.from_file(plan_path)
            runs = plan.materialize(root / "suite")

            self.assertEqual([item.phase for item in runs], ["warmup", "measured"])
            self.assertEqual(runs[0].config.repetitions, 1)
            self.assertEqual(runs[1].config.repetitions, 3)
            self.assertEqual(runs[1].config.context_budget.max_input_tokens, 512)
            self.assertEqual(runs[1].config.context_budget.max_output_tokens, 128)
            condition = runs[1].config.raw_config["systems_condition"]
            self.assertTrue(condition["deployment"]["prefix_caching"])


if __name__ == "__main__":
    unittest.main()
