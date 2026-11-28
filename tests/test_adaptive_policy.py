import tempfile
import unittest
from pathlib import Path

from app.experiments import AdaptiveReplayEvaluator
from app.policies import AdaptivePolicyConfig, LatencyAwarePolicy, SystemSignals


class AdaptivePolicyTests(unittest.TestCase):
    def test_transitions_pressure_hysteresis_and_recovery(self):
        policy = LatencyAwarePolicy()
        pressure = policy.decide(
            SystemSignals(context_tokens=6000, kv_cache_usage=0.80)
        )
        held = policy.decide(
            SystemSignals(context_tokens=6000, kv_cache_usage=0.65)
        )
        recovered = policy.decide(
            SystemSignals(
                context_tokens=6000,
                queue_ms=20,
                kv_cache_usage=0.20,
                gpu_utilization_percent=30,
                prefix_reuse_ratio=0.8,
            )
        )

        self.assertEqual(pressure.state, "pressure")
        self.assertEqual(pressure.max_input_tokens, 4096)
        self.assertIn("hysteresis_hold", held.reasons)
        self.assertEqual(recovered.state, "normal")
        self.assertEqual(recovered.strategy, "stable_prefix_ledger")

    def test_critical_pressure_and_quality_recovery(self):
        policy = LatencyAwarePolicy()
        critical = policy.decide(
            SystemSignals(context_tokens=7000, queue_ms=1200, kv_cache_usage=0.92)
        )
        policy = LatencyAwarePolicy()
        quality = policy.decide(
            SystemSignals(context_tokens=2000, previous_quality_passed=False)
        )

        self.assertEqual(critical.state, "critical")
        self.assertEqual(critical.max_input_tokens, 2048)
        self.assertEqual(quality.strategy, "full_transcript")
        self.assertIn("quality_recovery", quality.reasons)

    def test_invalid_budget_order_is_rejected(self):
        with self.assertRaises(ValueError):
            AdaptivePolicyConfig(normal_budget=1024, pressure_budget=2048)

    def test_replay_writes_decisions_and_limitation(self):
        rows = [
            {
                "request_id": "r1",
                "metrics": {"context_tokens": 1000, "audit_passed": False},
            },
            {
                "request_id": "r2",
                "metrics": {
                    "context_tokens": 6000,
                    "prefix_reuse_ratio": 0.9,
                },
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            evaluator = AdaptiveReplayEvaluator(LatencyAwarePolicy())
            decisions, _ = evaluator.evaluate(rows)
            self.assertEqual(decisions[1]["decision"]["reasons"], ["quality_recovery"])
            summary = AdaptiveReplayEvaluator(LatencyAwarePolicy()).write(rows, output)
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(summary["strategy_switches"], 0)
            self.assertIn("does not estimate", summary["limitation"])
            self.assertTrue((output / "adaptive_decisions.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
